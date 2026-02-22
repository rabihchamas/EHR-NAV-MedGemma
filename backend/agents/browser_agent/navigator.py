"""
Low-level Navigator Agent for browser interaction.

This agent handles the actual DOM interaction - deciding which specific
element to click, what text to type, etc. It receives a high-level goal
from the StrategyPlanner and translates it into atomic browser actions.

Separation of concerns:
- StrategyPlanner: "Fill the chief complaint field"
- Navigator: "Click element [5] and type the complaint text"
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import ollama
import json
import logging
from typing import Dict, List, Any, Optional

from .page_detector import (
    is_login_page,
    get_login_field_indices,
    should_use_deterministic_login
)
from .llm_provider import create_llm, BaseLLM

logger = logging.getLogger(__name__)

# Thread pool for running synchronous Ollama calls
_executor = ThreadPoolExecutor(max_workers=2)

# Configuration
OLLAMA_TIMEOUT_SECONDS = 30
OLLAMA_MAX_RETRIES = 3

# Stuck detection thresholds
MAX_SAME_ELEMENT_CLICKS = 2  # After this, force different element
MAX_UNCHANGED_PAGES = 3      # After this, report goal_blocked

NAVIGATOR_SYSTEM_PROMPT = """You are a browser navigator for EHR systems. Your job is to execute a SPECIFIC goal by deciding the exact browser action.

Given:
1. A specific GOAL to achieve (from the strategy planner)
2. A list of interactive ELEMENTS on the page (with indices)
3. Clinical DATA to use (if typing is needed)

Decide the SINGLE NEXT ACTION to take.

IMPORTANT: You do NOT know the specific layout of this EHR system. Explore the page by examining the actual elements present. Do NOT assume specific menus, tabs, or field names exist - work with what you can see.

AVAILABLE ACTIONS:

1. {"action": "click", "index": N, "reason": "why clicking this"}
   - Click the element at index N

2. {"action": "type", "index": N, "text": "text to type", "reason": "what field"}
   - Type text into element at index N
   - Use data from clinical note for the text

3. {"action": "select", "index": N, "value": "option text", "reason": "why"}
   - Select dropdown option at index N

4. {"action": "scroll", "direction": "down" or "up", "reason": "why"}
   - Scroll to reveal more elements

5. {"action": "wait", "seconds": N, "reason": "what waiting for"}
   - Wait for page to update (max 5 seconds)

6. {"action": "ask_user", "question": "...", "field": "field_name"}
   - Ask user for information that is REQUIRED but not available

7. {"action": "goal_complete", "reason": "why goal is done"}
   - Signal that the current goal has been achieved

8. {"action": "goal_blocked", "reason": "why stuck", "suggestion": "what to try"}
   - Signal that goal cannot be achieved with current page state

CRITICAL RULES:
1. Return ONLY valid JSON - no explanation, no markdown
2. ONE action at a time
3. EXPLORE the actual elements on the page - don't assume what should exist
4. For login: find username field first, then password, then submit button
5. For forms: look at the actual labels/names of input fields present
6. If the target element isn't visible, scroll to find it
7. After typing, you typically need to move to the next field or submit
8. If you can't find expected elements, report goal_blocked with suggestion to explore

EXPLORATION APPROACH:
- Look at what's ACTUALLY on the page, not what you expect
- Click menus/links to discover what options exist
- Examine form labels to understand what fields are available
- Report what you find so the planner can adjust strategy
- Don't get stuck looking for elements that might not exist

ELEMENT MATCHING TIPS:
- Clinical notes might be under various labels - look for textareas/inputs
- Login fields: look for "username", "user", "email" and "password", "pass"
- Submit buttons: "Login", "Sign In", "Submit", "Save", "OK"
- Menus: look for nav elements, links, buttons that might reveal more options

EXAMPLE ELEMENT LIST:
[ 0] textbox     : "Username"
[ 1] textbox     : "Password"
[ 2] button      : "Login"

For goal "Login to the system" with credentials:
{"action": "type", "index": 0, "text": "admin", "reason": "Enter username"}
"""


class Navigator:
    """
    Low-level navigator for browser DOM interaction.

    Translates high-level goals into specific browser actions by
    analyzing the current interactive elements on the page.

    Supports multiple LLM backends:
    - Ollama (local): "ollama:qwen2.5:3b", "ollama:llama3:8b"
    - Gemini (API): "gemini:gemini-2.0-flash-exp"
    """

    def __init__(self, model: str = "qwen2.5:3b", llm_provider: str = "ollama"):
        """
        Initialize navigator.

        Args:
            model: Model name for action planning
            llm_provider: LLM provider ("ollama" or "gemini")
        """
        self.model = model
        self.llm_provider = llm_provider
        self._llm: Optional[BaseLLM] = None
        self.action_history: List[Dict[str, Any]] = []
        # Track login progress for deterministic login
        self._login_state = {
            "username_filled": False,
            "password_filled": False,
            "submitted": False
        }
        # Stuck loop detection
        self._unchanged_count = 0  # Consecutive unchanged pages
        self._element_click_counts: Dict[int, int] = {}  # index -> click count
        # Blocked elements (hard enforcement)
        self._blocked_elements: set = set()  # Elements we refuse to click again

    def _get_llm(self) -> BaseLLM:
        """Get or create the LLM provider."""
        if self._llm is None:
            self._llm = create_llm(self.llm_provider, self.model)
            logger.info(f"Navigator using LLM: {self._llm.get_name()}")
        return self._llm

    def set_llm(self, provider: str, model: str):
        """
        Change the LLM provider at runtime.

        Args:
            provider: "ollama" or "gemini"
            model: Model name
        """
        self.llm_provider = provider
        self.model = model
        self._llm = None  # Will be recreated on next use
        logger.info(f"Navigator LLM changed to: {provider}:{model}")

    def reset(self):
        """Reset navigator state."""
        self.action_history = []
        self._login_state = {
            "username_filled": False,
            "password_filled": False,
            "submitted": False
        }
        self._unchanged_count = 0
        self._element_click_counts = {}
        self._blocked_elements = set()

    def record_action(self, action: Dict[str, Any], result: Dict[str, Any], page_changed: bool = True):
        """
        Record an action and its result for context.

        Args:
            action: The action that was executed
            result: Result dict with 'status' key
            page_changed: Whether the page state changed after the action
        """
        # Track element clicks for repetition detection
        if action.get("action") == "click":
            idx = action.get("index")
            if idx is not None:
                self._element_click_counts[idx] = self._element_click_counts.get(idx, 0) + 1

                # ENFORCE: Block element after too many clicks without page change
                if not page_changed and self._element_click_counts[idx] >= MAX_SAME_ELEMENT_CLICKS:
                    self._blocked_elements.add(idx)
                    logger.warning(f"BLOCKING element [{idx}] - clicked {self._element_click_counts[idx]}x without effect")

        # Track page change
        if not page_changed:
            self._unchanged_count += 1
        else:
            self._unchanged_count = 0
            self._element_click_counts.clear()  # Reset on page change
            self._blocked_elements.clear()  # Unblock all on page change

        self.action_history.append({
            "action": action,
            "result": result.get("status", "unknown"),
            "page_changed": page_changed
        })
        # Keep only recent history to limit context
        if len(self.action_history) > 10:
            self.action_history = self.action_history[-10:]

    def get_stuck_info(self) -> Optional[Dict[str, Any]]:
        """
        Return stuck info if agent appears stuck, else None.

        Detects two types of stuck states:
        1. Page unchanged after multiple actions
        2. Same element clicked repeatedly without progress

        Returns:
            Dict with stuck info or None if not stuck
        """
        if self._unchanged_count >= 2:
            return {"type": "page_unchanged", "count": self._unchanged_count}
        for idx, count in self._element_click_counts.items():
            if count >= 3:
                return {"type": "element_repetition", "element": idx, "count": count}
        return None

    async def get_action(
        self,
        goal: str,
        elements_text: str,
        clinical_data: Dict[str, Any],
        credentials: Optional[Dict[str, str]] = None,
        user_responses: Dict[str, str] = None,
        elements: Optional[List[Dict[str, Any]]] = None,
        page_url: str = "",
        page_title: str = ""
    ) -> Dict[str, Any]:
        """
        Determine the next browser action to achieve a goal.

        Args:
            goal: The high-level goal to achieve
            elements_text: Formatted list of interactive elements on page
            clinical_data: Clinical note data (for text to type)
            credentials: Login credentials if available
            user_responses: User-provided values for missing fields
            elements: Raw list of interactive elements (for deterministic handling)
            page_url: Current page URL
            page_title: Current page title

        Returns:
            Action dict with action type and parameters
        """
        # HARD STOP: If too many unchanged pages, give up on this goal
        if self._unchanged_count >= MAX_UNCHANGED_PAGES:
            logger.error(f"HARD STOP: {self._unchanged_count} consecutive unchanged pages - goal blocked")
            return {
                "action": "goal_blocked",
                "reason": f"Page unchanged after {self._unchanged_count} actions - element may not be interactive",
                "suggestion": "Try a different navigation path or scroll to find more elements"
            }

        # DETERMINISTIC LOGIN HANDLING
        # When on a login page with credentials, bypass LLM to avoid confusion
        if elements and credentials:
            deterministic_action = self._try_deterministic_login(
                goal, elements, credentials, page_url, page_title
            )
            if deterministic_action:
                logger.info(f"Using deterministic login action: {deterministic_action.get('action')}")
                return deterministic_action

        # Check if we're on a login page - hide clinical data to prevent LLM confusion
        on_login_page = elements and is_login_page(page_url, page_title, elements)

        # Build context with blocked elements info
        context = self._build_context(
            goal, elements_text, clinical_data, credentials, user_responses,
            hide_clinical_data=on_login_page
        )

        # Call LLM using provider abstraction
        try:
            llm = self._get_llm()
            raw = await llm.chat(NAVIGATOR_SYSTEM_PROMPT, context, temperature=0.1)
            logger.debug(f"Navigator raw response: {raw[:200]}...")

            action = self._parse_action(raw)

            # ENFORCE: If LLM chose a blocked element, reject and try again
            if action.get("action") == "click" and action.get("index") in self._blocked_elements:
                blocked_idx = action.get("index")
                logger.warning(f"LLM chose blocked element [{blocked_idx}] - forcing different choice")

                # Add explicit instruction to avoid blocked elements
                blocked_list = ", ".join(f"[{i}]" for i in self._blocked_elements)
                retry_context = context + f"\n\nCRITICAL: DO NOT click these blocked elements: {blocked_list}. They do not work. Choose a DIFFERENT element."

                raw = await llm.chat(NAVIGATOR_SYSTEM_PROMPT, retry_context, temperature=0.3)
                action = self._parse_action(raw)

                # If STILL blocked, scroll instead
                if action.get("action") == "click" and action.get("index") in self._blocked_elements:
                    logger.warning("LLM still chose blocked element - forcing scroll")
                    return {
                        "action": "scroll",
                        "direction": "down",
                        "reason": f"Elements {blocked_list} are unresponsive, scrolling to find alternatives"
                    }

            return action

        except Exception as e:
            last_error = str(e)
            logger.error(f"Navigator LLM error: {e}")

        # Fallback: wait action
        return {
            "action": "wait",
            "seconds": 2,
            "reason": f"Navigation failed: {last_error}"
        }

    def _try_deterministic_login(
        self,
        goal: str,
        elements: List[Dict[str, Any]],
        credentials: Dict[str, str],
        page_url: str,
        page_title: str
    ) -> Optional[Dict[str, Any]]:
        """
        Try to handle login deterministically without LLM.

        Returns action dict if deterministic handling is appropriate, None otherwise.
        """
        goal_lower = goal.lower()

        # Only apply for login-related goals
        if "login" not in goal_lower and "sign in" not in goal_lower:
            return None

        # Check if we're actually on a login page
        if not is_login_page(page_url, page_title, elements):
            return None

        # Get login field indices
        login_fields = get_login_field_indices(elements)
        if not login_fields:
            return None

        username = credentials.get("username", "")
        password = credentials.get("password", "")

        # Step 1: Fill username (if not filled yet)
        if not self._login_state["username_filled"] and login_fields.username_idx is not None:
            if username:
                self._login_state["username_filled"] = True
                return {
                    "action": "type",
                    "index": login_fields.username_idx,
                    "text": username,
                    "reason": "Enter username (deterministic)"
                }

        # Step 2: Fill password (if username done and password not filled)
        if self._login_state["username_filled"] and not self._login_state["password_filled"]:
            if login_fields.password_idx is not None and password:
                self._login_state["password_filled"] = True
                return {
                    "action": "type",
                    "index": login_fields.password_idx,
                    "text": password,
                    "reason": "Enter password (deterministic)"
                }

        # Step 3: Click submit (if both fields filled and not submitted)
        if (self._login_state["username_filled"] and
            self._login_state["password_filled"] and
            not self._login_state["submitted"]):
            if login_fields.submit_idx is not None:
                self._login_state["submitted"] = True
                return {
                    "action": "click",
                    "index": login_fields.submit_idx,
                    "reason": "Click login button (deterministic)"
                }

        # All login steps complete
        if self._login_state["submitted"]:
            return {
                "action": "goal_complete",
                "reason": "Login form submitted successfully"
            }

        # Couldn't determine next action deterministically
        return None

    def _build_context(
        self,
        goal: str,
        elements_text: str,
        clinical_data: Dict[str, Any],
        credentials: Optional[Dict[str, str]],
        user_responses: Dict[str, str],
        hide_clinical_data: bool = False
    ) -> str:
        """Build context string for the navigator."""
        parts = []

        # Add stuck warning and blocked elements at start of context
        stuck = self.get_stuck_info()
        if stuck or self._blocked_elements:
            parts.append("*** STUCK WARNING ***")
            if stuck:
                if stuck["type"] == "page_unchanged":
                    parts.append(f"Last {stuck['count']} actions did NOT change the page!")
                elif stuck["type"] == "element_repetition":
                    parts.append(f"Element [{stuck['element']}] clicked {stuck['count']}x without progress!")
            if self._blocked_elements:
                blocked_list = ", ".join(f"[{i}]" for i in sorted(self._blocked_elements))
                parts.append(f"BLOCKED ELEMENTS (do NOT click): {blocked_list}")
            parts.append("You MUST choose a DIFFERENT element. Do NOT repeat failed actions.")
            parts.append("")

        # Current goal
        parts.append(f"CURRENT GOAL: {goal}")
        parts.append("")

        # Interactive elements
        parts.append(elements_text)
        parts.append("")

        # Data available for this goal
        parts.append("DATA AVAILABLE:")
        data_for_goal = self._extract_relevant_data(
            goal, clinical_data, credentials, user_responses,
            hide_clinical_data=hide_clinical_data
        )
        if data_for_goal:
            for key, value in data_for_goal.items():
                # Truncate long values
                display_val = str(value)[:100]
                if len(str(value)) > 100:
                    display_val += "..."
                parts.append(f"  {key}: {display_val}")
        else:
            parts.append("  (No specific data for this goal)")

        # Recent action history
        if self.action_history:
            parts.append("\nRECENT ACTIONS:")
            for h in self.action_history[-5:]:
                action = h["action"]
                result = h["result"]
                parts.append(f"  - {action.get('action')}: {result} ({action.get('reason', '')})")

        parts.append("\nWhat SINGLE action should be taken? Return ONLY valid JSON.")

        return "\n".join(parts)

    def _extract_relevant_data(
        self,
        goal: str,
        clinical_data: Dict[str, Any],
        credentials: Optional[Dict[str, str]],
        user_responses: Dict[str, str],
        hide_clinical_data: bool = False
    ) -> Dict[str, Any]:
        """
        Extract data relevant to the current goal.

        Args:
            goal: Current goal description
            clinical_data: Clinical note data
            credentials: Login credentials
            user_responses: User-provided values
            hide_clinical_data: If True, only return credentials (for login pages)

        Returns:
            Dict of relevant data for the current goal
        """
        goal_lower = goal.lower()
        data = {}

        # Login-related goals - ONLY return credentials
        if "login" in goal_lower:
            if credentials:
                data["username"] = credentials.get("username", "")
                data["password"] = credentials.get("password", "")
            # On login page, don't show ANY clinical data to prevent LLM confusion
            return data

        # If explicitly hiding clinical data (e.g., on login page), stop here
        if hide_clinical_data:
            if credentials:
                data["username"] = credentials.get("username", "")
                data["password"] = credentials.get("password", "")
            return data

        # Patient info goals
        if "patient" in goal_lower or "search" in goal_lower:
            pi = clinical_data.get("patient_info", {})
            if pi.get("name"):
                data["patient_name"] = pi["name"]
            if pi.get("mrn"):
                data["mrn"] = pi["mrn"]

        # Chief complaint
        if "chief complaint" in goal_lower or "cc" in goal_lower:
            pi = clinical_data.get("patient_info", {})
            if pi.get("chief_complaint"):
                data["chief_complaint"] = pi["chief_complaint"]
            subj = clinical_data.get("subjective", {})
            if subj.get("symptoms"):
                data["symptoms"] = ", ".join(subj["symptoms"][:5])

        # HPI
        if "hpi" in goal_lower or "history" in goal_lower:
            pi = clinical_data.get("patient_info", {})
            if pi.get("history_present_illness"):
                data["hpi"] = pi["history_present_illness"]

        # Vitals
        if "vital" in goal_lower:
            obj = clinical_data.get("objective", {})
            vitals = obj.get("vitals", {})
            for key, value in vitals.items():
                data[key] = value

        # Assessment
        if "assessment" in goal_lower or "diagnosis" in goal_lower:
            assess = clinical_data.get("assessment", {})
            if assess.get("primary_diagnosis"):
                data["diagnosis"] = assess["primary_diagnosis"]
            if assess.get("differential"):
                data["differential"] = ", ".join(assess["differential"][:3])

        # Plan
        if "plan" in goal_lower or "treatment" in goal_lower:
            plan = clinical_data.get("plan", {})
            if plan.get("medications"):
                data["medications"] = ", ".join(plan["medications"][:3])
            if plan.get("follow_up"):
                data["follow_up"] = plan["follow_up"]
            if plan.get("patient_education"):
                data["patient_education"] = plan["patient_education"]

        # Add any user-provided responses
        if user_responses:
            data.update(user_responses)

        return data

    def _parse_action(self, raw: str) -> Dict[str, Any]:
        """Parse JSON action from navigator response."""
        # Try direct parse
        try:
            result = json.loads(raw.strip())
            if isinstance(result, dict) and "action" in result:
                return result
        except json.JSONDecodeError:
            pass

        # Try extracting from markdown
        for marker in ["```json", "```"]:
            if marker in raw:
                try:
                    parts = raw.split(marker)
                    if len(parts) >= 2:
                        json_part = parts[1].split("```")[0] if "```" in parts[1] else parts[1]
                        result = json.loads(json_part.strip())
                        if isinstance(result, dict) and "action" in result:
                            return result
                except (IndexError, json.JSONDecodeError):
                    continue

        # Try finding JSON object
        try:
            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start >= 0 and end > start:
                result = json.loads(raw[start:end])
                if isinstance(result, dict) and "action" in result:
                    return result
        except json.JSONDecodeError:
            pass

        # Fallback
        logger.warning(f"Failed to parse navigator action: {raw[:100]}...")
        return {
            "action": "wait",
            "seconds": 1,
            "reason": "Could not parse navigation response"
        }

    def get_action_count(self) -> int:
        """Get total actions taken."""
        return len(self.action_history)
