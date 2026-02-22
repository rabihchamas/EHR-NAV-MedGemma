"""
DeterministicPlanner: Instant sub-goal generation for known OpenEMR pages.

Implements ``BasePlanner``. For known page types (login, dashboard, patient
search, etc.) returns an immediate ``SubGoal`` with zero LLM latency.
Falls back to the existing ``StrategyPlanner`` only for UNKNOWN pages.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .interfaces import BasePlanner
from .state import PageState, SubGoal
from ..workflow_state import WorkflowState

logger = logging.getLogger(__name__)

# Mapping from observer page type strings (lowercase) to WorkflowState
_PAGE_TYPE_TO_WORKFLOW: Dict[str, WorkflowState] = {
    "login": WorkflowState.LOGIN,
    "dashboard": WorkflowState.DASHBOARD,
    "patient_search": WorkflowState.PATIENT_SEARCH,
    "search_results_empty": WorkflowState.PATIENT_CREATE,
    "create_patient": WorkflowState.PATIENT_CREATE,
    "duplicate_check": WorkflowState.DUPLICATE_CHECK,
    "patient_summary": WorkflowState.PATIENT_SUMMARY,
    "encounter": WorkflowState.ENCOUNTER,
    "soap_editor": WorkflowState.SOAP_ENTRY,
}

# Deterministic goals per workflow state — no LLM needed
_DETERMINISTIC_GOALS: Dict[WorkflowState, SubGoal] = {
    WorkflowState.LOGIN: SubGoal(
        description="Log in to OpenEMR",
        priority="high",
        reason="On login page — fill credentials and submit",
    ),
    WorkflowState.DASHBOARD: SubGoal(
        description="Navigate to Patient/Client search",
        priority="high",
        reason="On dashboard — open patient menu",
    ),
    WorkflowState.PATIENT_SEARCH: SubGoal(
        description="Search for patient or select from results",
        priority="high",
        reason="On patient search — fill name and search or click result",
    ),
    WorkflowState.PATIENT_CREATE: SubGoal(
        description="Create new patient with demographics",
        priority="high",
        reason="No matching patient — fill required demographics",
    ),
    WorkflowState.PATIENT_SUMMARY: SubGoal(
        description="Open encounter section for this patient",
        priority="high",
        reason="Patient selected — navigate to encounter/SOAP",
    ),
    WorkflowState.ENCOUNTER: SubGoal(
        description="Open SOAP note editor",
        priority="high",
        reason="In encounter — open clinical note form",
    ),
    WorkflowState.SOAP_ENTRY: SubGoal(
        description="Fill and save SOAP note fields",
        priority="high",
        reason="SOAP editor open — enter clinical data",
    ),
    WorkflowState.DUPLICATE_CHECK: SubGoal(
        description="Confirm patient creation in duplicate check popup",
        priority="high",
        reason="Duplicate check popup — confirm create new patient",
    ),
}


class DeterministicPlanner(BasePlanner):
    """Returns instant sub-goals for known pages; LLM fallback for unknown.

    Parameters
    ----------
    llm_fallback : optional
        An existing ``StrategyPlanner`` instance used when the page type
        is UNKNOWN.  If *None*, returns a generic exploration goal.
    task_context : dict
        Task context dict (clinical_note, credentials, etc.) passed to the
        LLM fallback when needed.
    """

    def __init__(
        self,
        llm_fallback: Optional[Any] = None,
        task_context: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._llm_fallback = llm_fallback
        self._task_context = task_context or {}
        self._completed_states: List[WorkflowState] = []

    def set_task_context(self, ctx: Dict[str, Any]) -> None:
        self._task_context = ctx

    # ------------------------------------------------------------------
    # BasePlanner implementation
    # ------------------------------------------------------------------

    async def plan(
        self, task: str, state: PageState, history: List[Dict[str, Any]]
    ) -> SubGoal:
        page_type = state.detected_page_type.lower()

        # Completion signal from mock EHR success page
        if page_type == "success":
            return SubGoal(
                description="Workflow complete",
                complete=True,
                reason="EHR shows success — all data entered",
            )

        workflow_state = _PAGE_TYPE_TO_WORKFLOW.get(page_type)

        # --- Known page: deterministic goal (instant) ---
        if workflow_state is not None and workflow_state in _DETERMINISTIC_GOALS:
            goal = _DETERMINISTIC_GOALS[workflow_state]
            logger.info(
                "DeterministicPlanner: %s -> '%s' (0 ms, no LLM)",
                workflow_state.name,
                goal.description,
            )
            return goal

        # --- SOAP_ENTRY completed: signal task done ---
        if WorkflowState.SOAP_ENTRY in self._completed_states:
            return SubGoal(
                description="Workflow complete",
                complete=True,
                reason="SOAP note saved — all clinical data entered",
            )

        # --- Unknown page: LLM fallback ---
        if self._llm_fallback is not None:
            logger.info("DeterministicPlanner: UNKNOWN page, delegating to LLM")
            try:
                clinical_note = self._task_context.get("clinical_note", {})
                credentials = self._task_context.get("credentials")
                page_summary = {
                    "url": state.url,
                    "title": state.title,
                    "visible_summary": state.elements_text()[:200],
                    "page_state": page_type.upper(),
                }
                result = await self._llm_fallback.get_next_goal(
                    clinical_note=clinical_note,
                    page_summary=page_summary,
                    credentials=credentials,
                )
                if result.get("complete"):
                    return SubGoal(
                        description="Workflow complete",
                        complete=True,
                        reason=result.get("reason", "LLM signaled completion"),
                    )
                return SubGoal(
                    description=result.get("goal", "Explore current page"),
                    priority=result.get("priority", "medium"),
                    reason=result.get("reason", "LLM fallback"),
                )
            except Exception as exc:
                logger.error("LLM fallback failed: %s", exc)

        # --- No fallback available ---
        return SubGoal(
            description="Explore current page",
            priority="low",
            reason="Unknown page type; no LLM available",
        )

    def mark_state_completed(self, workflow_state: WorkflowState) -> None:
        """Record that a state's goal has been achieved."""
        if workflow_state not in self._completed_states:
            self._completed_states.append(workflow_state)
