"""
High-level Strategy Planner Agent.

This agent handles task decomposition and goal management for the browser agent.
It decides WHAT to do (high-level goals) while the Navigator decides HOW to do it.

Separation of concerns:
- StrategyPlanner: "We need to fill the chief complaint field"
- Navigator: "Click on element [5] which is the chief complaint input"
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import ollama
import json
import logging
from typing import Dict, List, Any, Optional

from .page_detector import is_login_page, get_login_field_indices

logger = logging.getLogger(__name__)

# Thread pool for running synchronous Ollama calls
_executor = ThreadPoolExecutor(max_workers=2)

# Configuration
OLLAMA_TIMEOUT_SECONDS = 30
OLLAMA_MAX_RETRIES = 3

STRATEGY_SYSTEM_PROMPT = """You are a high-level workflow planner for medical EHR (Electronic Health Record) automation.

Your job is to decide the NEXT STRATEGIC GOAL based on:
1. The clinical note data that needs to be entered
2. The current page state (URL, title, summary of what's visible)
3. Goals already completed
4. Any errors encountered

DO NOT decide specific UI actions (clicks, typing). Just decide the strategic goal.

IMPORTANT: You do NOT know the specific layout or structure of the EHR system. Generate EXPLORATION-FOCUSED goals that let the agent discover what's available on the current page. Do NOT assume specific menu names, tabs, or sections exist.

EXAMPLE GOALS (these are what you output):
- "Login to the system"
- "Find and use the patient search functionality"
- "Search for the patient using available search fields"
- "Explore the patient record to find where clinical notes can be entered"
- "Look for a way to create or access clinical documentation"
- "Find input fields for entering the presenting complaint"
- "Find input fields for entering the clinical history"
- "Find input fields for entering examination findings"
- "Find input fields for entering diagnosis information"
- "Find input fields for entering the treatment plan"
- "Find and click the save/submit button"
- "Explore the current page to understand available options"

BAD GOALS (do NOT generate these - they assume knowledge of specific UI):
- "Navigate to SOAP notes section" (assumes SOAP tab exists)
- "Click the Clinical menu" (assumes specific menu name)
- "Fill the Chief Complaint field" (assumes specific field exists)
- "Open the Encounters tab" (assumes specific tab structure)

OUTPUT FORMAT - Return ONLY valid JSON:
{
    "goal": "Description of the next strategic goal",
    "priority": "high" | "medium" | "low",
    "requires_data": ["field1", "field2"],  // Clinical data fields needed for this goal
    "reason": "Why this is the next logical step"
}

OR if the workflow is complete:
{
    "goal": null,
    "complete": true,
    "reason": "All clinical data has been entered and saved"
}

CRITICAL RULES:
1. Return ONLY valid JSON - no explanation text, no markdown
2. Goals should be EXPLORATION-FOCUSED - find where to do X, not "go to specific place X"
3. Consider dependencies - login before navigation, navigation before data entry
4. If stuck, suggest diagnostic goals like "Scroll to find more options" or "Explore the current page"
5. Track what's been done to avoid repetition
6. NEVER assume specific EHR layouts, menus, or field names - let the navigator discover them
"""


class StrategyPlanner:
    """
    High-level strategy planner for EHR automation workflow.

    Maintains context about:
    - Overall workflow progress
    - Completed goals
    - Clinical data fields that have been entered
    - Current blockers or errors
    """

    def __init__(self, model: str = "qwen2.5:3b"):
        """
        Initialize strategy planner.

        Args:
            model: Ollama model name for planning
        """
        self.model = model
        self.completed_goals: List[str] = []
        self.failed_goals: List[Dict[str, str]] = []
        self.entered_fields: List[str] = []
        self.current_goal: Optional[str] = None

    def reset(self):
        """Reset planner state for a new workflow."""
        self.completed_goals = []
        self.failed_goals = []
        self.entered_fields = []
        self.current_goal = None

    def mark_goal_complete(self, goal: str, fields_entered: List[str] = None):
        """Mark a goal as successfully completed."""
        self.completed_goals.append(goal)
        if fields_entered:
            self.entered_fields.extend(fields_entered)
        self.current_goal = None
        logger.info(f"Strategy: Goal completed - {goal}")

    def mark_goal_failed(self, goal: str, reason: str):
        """Mark a goal as failed with reason."""
        self.failed_goals.append({"goal": goal, "reason": reason})
        self.current_goal = None
        logger.warning(f"Strategy: Goal failed - {goal}: {reason}")

    async def get_next_goal(
        self,
        clinical_note: Dict[str, Any],
        page_summary: Dict[str, str],
        credentials: Optional[Dict[str, str]] = None,
        elements: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Determine the next strategic goal.

        Args:
            clinical_note: Clinical note data to be entered
            page_summary: Current page state {url, title, visible_summary}
            credentials: Login credentials if needed
            elements: Interactive elements on the page (for deterministic detection)

        Returns:
            Goal dict with goal description, priority, and required data
        """
        url = page_summary.get("url", "")
        title = page_summary.get("title", "")

        # DETERMINISTIC LOGIN DETECTION
        # If we're on a login page, credentials are provided, and login not completed,
        # force the login goal without asking the LLM
        if elements and credentials:
            login_not_done = "login" not in [g.lower() for g in self.completed_goals if "login" in g.lower()]

            if login_not_done and is_login_page(url, title, elements):
                login_fields = get_login_field_indices(elements)
                if login_fields:
                    logger.info("Deterministic detection: Login page detected, forcing login goal")
                    self.current_goal = "Login to the system"
                    return {
                        "goal": "Login to the system",
                        "priority": "high",
                        "requires_data": ["username", "password"],
                        "reason": "Detected login page with credentials available (deterministic)",
                        "_login_fields": {
                            "username_idx": login_fields.username_idx,
                            "password_idx": login_fields.password_idx,
                            "submit_idx": login_fields.submit_idx
                        }
                    }

        # Check if we're on a login page - if so, hide clinical data from context
        on_login_page = elements and is_login_page(url, title, elements)

        # Build context for the planner
        context = self._build_context(
            clinical_note, page_summary, credentials,
            hide_clinical_data=on_login_page
        )

        def _call_ollama():
            return ollama.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": STRATEGY_SYSTEM_PROMPT},
                    {"role": "user", "content": context}
                ],
                options={
                    "temperature": 0.2,
                    "num_predict": 256
                }
            )

        # Retry loop with timeout
        last_error = None
        for attempt in range(OLLAMA_MAX_RETRIES):
            try:
                loop = asyncio.get_event_loop()
                response = await asyncio.wait_for(
                    loop.run_in_executor(_executor, _call_ollama),
                    timeout=OLLAMA_TIMEOUT_SECONDS
                )

                raw = response["message"]["content"]
                logger.debug(f"Strategy planner raw response: {raw[:200]}...")

                result = self._parse_response(raw)
                if result.get("goal"):
                    self.current_goal = result["goal"]
                return result

            except asyncio.TimeoutError:
                last_error = f"Timeout after {OLLAMA_TIMEOUT_SECONDS}s"
                logger.warning(f"Strategy attempt {attempt + 1}: {last_error}")
                if attempt < OLLAMA_MAX_RETRIES - 1:
                    await asyncio.sleep(1)
                    continue

            except Exception as e:
                last_error = str(e)
                logger.error(f"Strategy planning error (attempt {attempt + 1}): {e}")
                if attempt < OLLAMA_MAX_RETRIES - 1:
                    await asyncio.sleep(1)
                    continue

        # Fallback: return a wait goal
        return {
            "goal": "Wait for page to stabilize",
            "priority": "low",
            "requires_data": [],
            "reason": f"Planning failed: {last_error}"
        }

    async def is_goal_complete(
        self,
        goal: str,
        page_summary: Dict[str, str],
        action_results: List[Dict[str, Any]]
    ) -> bool:
        """
        Check if a goal has been achieved.

        Args:
            goal: The goal description
            page_summary: Current page state
            action_results: Recent action results from navigator

        Returns:
            True if goal appears complete
        """
        # Simple heuristics first
        goal_lower = goal.lower()

        # Login goal complete if URL changed from login page
        if "login" in goal_lower:
            if "login" not in page_summary.get("url", "").lower():
                return True
            # Check if we got past login
            for result in action_results[-3:]:
                if result.get("status") == "ok" and "login" in str(result).lower():
                    return True

        # Navigation goals - check URL change
        if "navigate" in goal_lower:
            # If we have successful clicks recently, probably navigated
            recent_ok = sum(1 for r in action_results[-3:] if r.get("status") == "ok")
            if recent_ok >= 1:
                return True

        # Fill goals - check if we had a successful type action
        if "fill" in goal_lower or "enter" in goal_lower:
            for result in action_results[-5:]:
                if result.get("status") == "ok" and result.get("typed"):
                    return True

        # Save goal
        if "save" in goal_lower:
            for result in action_results[-3:]:
                if result.get("status") == "ok" and "save" in str(result).lower():
                    return True

        # Default: not complete yet (will iterate more)
        return False

    def _build_context(
        self,
        clinical_note: Dict[str, Any],
        page_summary: Dict[str, str],
        credentials: Optional[Dict[str, str]],
        hide_clinical_data: bool = False
    ) -> str:
        """
        Build context string for the strategy planner.

        Args:
            clinical_note: Clinical note data
            page_summary: Current page state
            credentials: Login credentials if available
            hide_clinical_data: If True, don't include clinical data (e.g., on login page)

        Returns:
            Context string for LLM
        """
        parts = []

        # Current page state
        parts.append("CURRENT PAGE STATE:")
        parts.append(f"  URL: {page_summary.get('url', 'unknown')}")
        parts.append(f"  Title: {page_summary.get('title', 'unknown')}")
        if page_summary.get("visible_summary"):
            parts.append(f"  Visible: {page_summary['visible_summary']}")

        # Clinical data to enter (hide if on login page to prevent confusion)
        if hide_clinical_data:
            parts.append("\nCLINICAL DATA TO ENTER:")
            parts.append("  (Clinical data will be available after login)")
        else:
            parts.append("\nCLINICAL DATA TO ENTER:")
            parts.append(self._summarize_clinical_note(clinical_note))

        # Already entered fields
        if self.entered_fields:
            parts.append(f"\nFIELDS ALREADY ENTERED: {', '.join(self.entered_fields)}")

        # Completed goals
        if self.completed_goals:
            parts.append(f"\nCOMPLETED GOALS:")
            for g in self.completed_goals[-5:]:  # Last 5
                parts.append(f"  - {g}")

        # Failed goals (for learning)
        if self.failed_goals:
            parts.append(f"\nFAILED GOALS (avoid repeating):")
            for f in self.failed_goals[-3:]:
                parts.append(f"  - {f['goal']}: {f['reason']}")

        # Credentials available?
        if credentials:
            parts.append(f"\nLOGIN CREDENTIALS AVAILABLE: Yes (username: {credentials.get('username', 'provided')})")
        else:
            parts.append("\nLOGIN CREDENTIALS: Not provided (may need to ask user)")

        parts.append("\nWhat is the NEXT STRATEGIC GOAL? Return ONLY valid JSON.")

        return "\n".join(parts)

    def _summarize_clinical_note(self, note: Dict[str, Any]) -> str:
        """Create a brief summary of clinical note fields."""
        fields = []

        pi = note.get("patient_info", {})
        if pi.get("chief_complaint"):
            fields.append(f"  - Chief Complaint: '{pi['chief_complaint'][:50]}...'")
        if pi.get("history_present_illness"):
            fields.append(f"  - HPI: '{pi['history_present_illness'][:50]}...'")

        subj = note.get("subjective", {})
        if subj.get("symptoms"):
            fields.append(f"  - Symptoms: {len(subj['symptoms'])} listed")

        obj = note.get("objective", {})
        if obj.get("vitals"):
            fields.append(f"  - Vitals: {', '.join(obj['vitals'].keys())}")
        if obj.get("physical_exam"):
            fields.append("  - Physical Exam: present")

        assess = note.get("assessment", {})
        if assess.get("primary_diagnosis"):
            fields.append(f"  - Assessment: '{assess['primary_diagnosis'][:40]}...'")

        plan = note.get("plan", {})
        if plan.get("medications") or plan.get("follow_up"):
            fields.append("  - Plan: present")

        return "\n".join(fields) if fields else "  (No clinical data provided)"

    def _parse_response(self, raw: str) -> Dict[str, Any]:
        """Parse JSON response from strategy planner."""
        # Try direct parse
        try:
            result = json.loads(raw.strip())
            if isinstance(result, dict) and ("goal" in result or "complete" in result):
                return result
        except json.JSONDecodeError:
            pass

        # Try extracting JSON from markdown blocks
        for marker in ["```json", "```"]:
            if marker in raw:
                try:
                    parts = raw.split(marker)
                    if len(parts) >= 2:
                        json_part = parts[1].split("```")[0] if "```" in parts[1] else parts[1]
                        result = json.loads(json_part.strip())
                        if isinstance(result, dict):
                            return result
                except (IndexError, json.JSONDecodeError):
                    continue

        # Try finding JSON object
        try:
            start = raw.find("{")
            end = raw.rfind("}") + 1
            if start >= 0 and end > start:
                result = json.loads(raw[start:end])
                if isinstance(result, dict):
                    return result
        except json.JSONDecodeError:
            pass

        # Fallback
        logger.warning(f"Failed to parse strategy response: {raw[:100]}...")
        return {
            "goal": "Examine current page and determine next action",
            "priority": "medium",
            "requires_data": [],
            "reason": "Could not parse planner response"
        }

    def get_workflow_progress(self) -> Dict[str, Any]:
        """Get current workflow progress summary."""
        return {
            "completed_goals": len(self.completed_goals),
            "failed_goals": len(self.failed_goals),
            "entered_fields": len(self.entered_fields),
            "current_goal": self.current_goal,
            "goals_list": self.completed_goals[-5:]
        }
