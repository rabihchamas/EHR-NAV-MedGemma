"""
LLM-based action planner for browser navigation.
Uses a SMALL local model for planning - no GPU needed if using Ollama CPU mode.

The planner decides the next action based on:
- Current page state (URL, title, interactive elements)
- Clinical note data to be entered
- Previous actions taken
- Current goal in the workflow
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import ollama
import json
import logging
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)

# Thread pool for running synchronous Ollama calls
_executor = ThreadPoolExecutor(max_workers=2)

# Configuration
OLLAMA_TIMEOUT_SECONDS = 30
OLLAMA_MAX_RETRIES = 3

PLANNER_SYSTEM_PROMPT = """You are a browser automation planner for medical EHR (Electronic Health Record) systems.

Your job: Given the current page state and a goal, decide the NEXT SINGLE ACTION to take.

AVAILABLE ACTIONS:
1. {"action": "click", "index": N, "reason": "why clicking this element"}
   - Click element at index N from the elements list

2. {"action": "type", "index": N, "text": "text to type", "reason": "what field this is"}
   - Type text into input element at index N
   - Always clear field first by typing new content

3. {"action": "select", "index": N, "value": "option text", "reason": "what option"}
   - Select option from dropdown at index N
   - Use the visible option text, not internal value

4. {"action": "scroll", "direction": "down" or "up", "reason": "why scrolling"}
   - Scroll page to reveal more elements

5. {"action": "wait", "seconds": N, "reason": "what we're waiting for"}
   - Wait for page to load or update (max 5 seconds)

6. {"action": "ask_user", "question": "question to ask", "field": "field_name"}
   - Ask user for information that is REQUIRED but not in the clinical note
   - Only use when the field is required and data is missing

7. {"action": "complete", "status": "success" or "partial" or "error", "message": "..."}
   - Current goal is complete (success/partial) or cannot continue (error)

CRITICAL RULES:
1. Return ONLY valid JSON - no explanation text, no markdown
2. ONE action at a time - do not return multiple actions
3. Include "reason" field to explain your choice (for debugging)
4. If a required field needs data you don't have, use "ask_user"
5. Match form fields semantically - "Chief Complaint" might be labeled "Reason for Visit", "CC", or "Presenting Problem"
6. After filling a form, look for save/submit buttons
7. If stuck, scroll to find more elements
8. Watch for navigation changes - if URL changes, you may need to re-orient

OPENEMR SPECIFIC PATTERNS:
- Login: Look for username/password fields, then "Login" or "Sign In" button
- Navigation: Look for menu items like "Patient/Client", "New Encounter", "Clinical"
- Patient search: Search boxes often labeled "Search" or have magnifying glass
- Forms: May have multiple tabs - look for tab navigation
- Save buttons: Often labeled "Save", "Submit", "Update", or have floppy disk icon
- Required fields: May have asterisk (*) or red border

FORM FIELD MATCHING:
When looking for where to enter clinical data, try these mappings:
- Chief Complaint -> "Reason for Visit", "CC", "Presenting Complaint", "Chief Complaint"
- HPI -> "History of Present Illness", "HPI", "Present Illness"
- Assessment -> "Impression", "Diagnosis", "Assessment", "Dx"
- Plan -> "Plan", "Treatment Plan", "Recommendations", "Treatment"
- Vitals -> Individual fields for BP, HR, Temp, etc.
"""


async def plan_next_action(
    page_url: str,
    page_title: str,
    elements_text: str,
    clinical_note: Dict[str, Any],
    goal: str,
    history: List[Dict[str, Any]],
    user_responses: Dict[str, str] = None,
    model: str = "qwen2.5:3b"
) -> Dict[str, Any]:
    """
    Plan the next browser action based on current state.

    Args:
        page_url: Current page URL
        page_title: Current page title
        elements_text: Formatted interactive elements from DOM distiller
        clinical_note: The clinical note data to be entered
        goal: Current goal description (e.g., "fill patient chief complaint")
        history: List of previous actions taken
        user_responses: Dict of user-provided values for missing fields
        model: Ollama model name for planning (small model, can run on CPU)

    Returns:
        Action dict with action type and parameters
    """
    logger.debug(f"Planning next action for goal: {goal}")

    # Format recent history (last 5 actions to keep context small)
    history_text = "No actions taken yet."
    if history:
        history_lines = []
        for h in history[-5:]:
            action = h.get('action', 'unknown')
            result = h.get('result', 'done')
            details = h.get('details', {})
            reason = details.get('reason', '')

            line = f"- {action}: {result}"
            if reason:
                line += f" ({reason})"
            history_lines.append(line)

        history_text = "\n".join(history_lines)

    # Format clinical note for context (truncate if huge)
    clinical_context = _format_clinical_context(clinical_note, user_responses)

    user_prompt = f"""CURRENT PAGE STATE:
URL: {page_url}
Title: {page_title}

{elements_text}

CLINICAL NOTE DATA TO ENTER:
{clinical_context}

RECENT ACTIONS:
{history_text}

CURRENT GOAL: {goal}

What is the NEXT SINGLE ACTION to take? Return ONLY valid JSON."""

    def _call_ollama():
        """Synchronous Ollama call to run in executor."""
        return ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            options={
                "temperature": 0.1,  # Low temp for deterministic actions
                "num_predict": 256   # Actions are short
            }
        )

    # Retry loop with timeout
    last_error = None
    for attempt in range(OLLAMA_MAX_RETRIES):
        try:
            # Run synchronous Ollama call in thread pool with timeout
            loop = asyncio.get_event_loop()
            response = await asyncio.wait_for(
                loop.run_in_executor(_executor, _call_ollama),
                timeout=OLLAMA_TIMEOUT_SECONDS
            )

            raw = response["message"]["content"]
            logger.debug(f"Planner raw response: {raw[:200]}...")

            return _parse_action_response(raw)

        except asyncio.TimeoutError:
            last_error = f"Ollama timed out after {OLLAMA_TIMEOUT_SECONDS}s"
            logger.warning(f"Attempt {attempt + 1}/{OLLAMA_MAX_RETRIES}: {last_error}")
            if attempt < OLLAMA_MAX_RETRIES - 1:
                await asyncio.sleep(1)  # Brief pause before retry
                continue
            # On final timeout, return a wait action to let the page stabilize
            logger.error(f"All {OLLAMA_MAX_RETRIES} attempts timed out")
            return {
                "action": "wait",
                "seconds": 2,
                "reason": "Planning model timed out, waiting for page to stabilize"
            }

        except ollama.ResponseError as e:
            last_error = str(e)
            logger.error(f"Ollama API error (attempt {attempt + 1}): {e}")
            if attempt < OLLAMA_MAX_RETRIES - 1:
                await asyncio.sleep(1)
                continue
            return {
                "action": "error",
                "message": f"Planning model error: {str(e)}",
                "reason": "API call failed after retries"
            }

        except Exception as e:
            last_error = str(e)
            logger.error(f"Unexpected planning error (attempt {attempt + 1}): {e}")
            if attempt < OLLAMA_MAX_RETRIES - 1:
                await asyncio.sleep(1)
                continue
            return {
                "action": "error",
                "message": f"Planning failed: {str(e)}",
                "reason": "Unexpected error after retries"
            }

    # Should not reach here, but just in case
    return {
        "action": "error",
        "message": f"Planning failed: {last_error}",
        "reason": "All retries exhausted"
    }


def _format_clinical_context(note: Dict[str, Any], user_responses: Dict[str, str] = None) -> str:
    """Format clinical note for planner context, keeping it concise."""
    parts = []

    # Patient info
    pi = note.get("patient_info", {})
    if pi.get("chief_complaint"):
        parts.append(f"Chief Complaint: {pi['chief_complaint']}")
    if pi.get("history_present_illness"):
        hpi = pi['history_present_illness']
        if len(hpi) > 200:
            hpi = hpi[:200] + "..."
        parts.append(f"HPI: {hpi}")

    # Subjective
    subj = note.get("subjective", {})
    if subj.get("symptoms"):
        parts.append(f"Symptoms: {', '.join(subj['symptoms'][:5])}")
    if subj.get("duration"):
        parts.append(f"Duration: {subj['duration']}")

    # Objective
    obj = note.get("objective", {})
    vitals = obj.get("vitals", {})
    vital_parts = []
    for key in ["bp", "hr", "temp", "rr", "spo2"]:
        if vitals.get(key):
            vital_parts.append(f"{key.upper()}: {vitals[key]}")
    if vital_parts:
        parts.append(f"Vitals: {', '.join(vital_parts)}")

    if obj.get("physical_exam"):
        exam = obj['physical_exam']
        if len(exam) > 150:
            exam = exam[:150] + "..."
        parts.append(f"Exam: {exam}")

    # Assessment
    assess = note.get("assessment", {})
    if assess.get("primary_diagnosis"):
        parts.append(f"Assessment: {assess['primary_diagnosis']}")
    if assess.get("differential"):
        parts.append(f"Differential: {', '.join(assess['differential'][:3])}")

    # Plan
    plan = note.get("plan", {})
    if plan.get("medications"):
        parts.append(f"Medications: {', '.join(plan['medications'][:3])}")
    if plan.get("follow_up"):
        parts.append(f"Follow-up: {plan['follow_up']}")

    # User-provided responses
    if user_responses:
        parts.append("\nUSER-PROVIDED INFORMATION:")
        for field, value in user_responses.items():
            parts.append(f"  {field}: {value}")

    # Flags
    if note.get("flags"):
        parts.append(f"\nFLAGS: {'; '.join(note['flags'][:3])}")

    return "\n".join(parts) if parts else "No clinical data available"


def _parse_action_response(raw: str) -> Dict[str, Any]:
    """Parse JSON action from model response."""

    # Try direct parse first
    try:
        result = json.loads(raw.strip())
        if isinstance(result, dict) and "action" in result:
            return result
    except json.JSONDecodeError:
        pass

    # Try extracting from markdown code blocks
    cleaned = raw
    for marker in ["```json", "```"]:
        if marker in cleaned:
            try:
                parts = cleaned.split(marker)
                if len(parts) >= 2:
                    json_part = parts[1].split("```")[0] if "```" in parts[1] else parts[1]
                    result = json.loads(json_part.strip())
                    if isinstance(result, dict) and "action" in result:
                        return result
            except (IndexError, json.JSONDecodeError):
                continue

    # Try finding JSON object in response
    try:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start >= 0 and end > start:
            result = json.loads(raw[start:end])
            if isinstance(result, dict) and "action" in result:
                return result
    except json.JSONDecodeError:
        pass

    # Failed to parse
    logger.error(f"Failed to parse action from: {raw[:200]}...")
    return {
        "action": "error",
        "message": f"Could not parse action from model response",
        "raw_response": raw[:200],
        "reason": "JSON parse error"
    }


def create_workflow_goals(
    clinical_note: Dict[str, Any],
    patient_id: Optional[str] = None,
    needs_login: bool = True,
    needs_new_encounter: bool = True
) -> List[str]:
    """
    Create list of workflow goals based on what needs to be done.

    Args:
        clinical_note: The clinical note to inject
        patient_id: Patient ID/MRN if known
        needs_login: Whether login is required
        needs_new_encounter: Whether to create new encounter

    Returns:
        Ordered list of goal descriptions
    """
    goals = []

    if needs_login:
        goals.append("Login to OpenEMR with provided credentials")

    if patient_id:
        goals.append(f"Search for and select patient with ID: {patient_id}")
    else:
        goals.append("Navigate to patient selection or search")

    if needs_new_encounter:
        goals.append("Create a new encounter for today's visit")

    goals.append("Navigate to clinical notes or SOAP note section")
    goals.append("Fill in the chief complaint from clinical note")
    goals.append("Fill in the HPI (history of present illness)")
    goals.append("Enter objective findings and vitals if available")
    goals.append("Enter assessment/diagnosis information")
    goals.append("Enter the treatment plan")
    goals.append("Save the clinical documentation")

    return goals


def estimate_goal_complexity(goal: str) -> int:
    """
    Estimate how many actions a goal might take.
    Used for progress estimation and iteration limits.
    """
    complexity_keywords = {
        "login": 3,      # username, password, submit
        "search": 3,     # click search, type, select result
        "select": 2,     # click, confirm
        "fill": 5,       # find field, click, type, potentially repeat
        "enter": 4,
        "create": 5,
        "save": 2,
        "navigate": 3,
    }

    goal_lower = goal.lower()
    for keyword, complexity in complexity_keywords.items():
        if keyword in goal_lower:
            return complexity

    return 5  # Default
