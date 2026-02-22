"""
DeterministicNavigator: Resolves sub-goals to Actions for known OpenEMR pages.

Implements ``BaseNavigator``. For known page types, uses ``WorkflowEngine``
decisions and semantic selectors to produce concrete ``Action`` objects with
zero LLM latency. Falls back to the existing ``Navigator`` for unknown pages.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from .interfaces import BaseNavigator
from .state import Action, PageState, SubGoal
from ..workflow_engine import WorkflowEngine, ActionType, EngineDecision
from ..workflow_state import WorkflowState

logger = logging.getLogger(__name__)

# Mapping from observer page type strings to WorkflowState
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


def _decision_to_action(decision: EngineDecision) -> Action:
    """Convert a WorkflowEngine ``EngineDecision`` to a core ``Action``."""
    if decision.action_type == ActionType.CLICK:
        return Action(
            type="semantic_click",
            selector=decision.selector_path or "",
            reason=decision.reason,
        )
    elif decision.action_type == ActionType.TYPE:
        return Action(
            type="semantic_type",
            selector=decision.selector_path or "",
            text=decision.text or "",
            reason=decision.reason,
        )
    elif decision.action_type == ActionType.SELECT:
        return Action(
            type="semantic_select",
            selector=decision.selector_path or "",
            text=decision.text or "",
            reason=decision.reason,
        )
    elif decision.action_type == ActionType.WAIT:
        return Action(type="wait", reason=decision.reason)
    elif decision.action_type == ActionType.TRANSITION:
        # Transition without a concrete selector — navigate or wait
        return Action(type="wait", reason=f"State transition: {decision.reason}")
    else:
        return Action(type="wait", reason=f"Unhandled decision: {decision.reason}")


class DeterministicNavigator(BaseNavigator):
    """Resolves sub-goals to Actions using WorkflowEngine for known pages.

    Parameters
    ----------
    engine : WorkflowEngine
        Pre-configured workflow engine with task context set.
    llm_fallback : optional
        An existing ``Navigator`` instance for unknown pages.
    task_context : dict
        Task context (clinical_note, credentials) for building LLM context.
    """

    def __init__(
        self,
        engine: WorkflowEngine,
        llm_fallback: Optional[Any] = None,
        task_context: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._engine = engine
        self._llm_fallback = llm_fallback
        self._task_context = task_context or {}

    def set_task_context(self, ctx: Dict[str, Any]) -> None:
        self._task_context = ctx

    # ------------------------------------------------------------------
    # BaseNavigator implementation
    # ------------------------------------------------------------------

    async def navigate(self, sub_goal: SubGoal, state: PageState) -> Action:
        page_type = state.detected_page_type.lower()
        workflow_state = _PAGE_TYPE_TO_WORKFLOW.get(page_type)

        if workflow_state is not None:
            return await self._deterministic_navigate(workflow_state, sub_goal, state)

        # Unknown page — LLM fallback
        return await self._llm_navigate(sub_goal, state)

    # ------------------------------------------------------------------
    # Deterministic path
    # ------------------------------------------------------------------

    async def _deterministic_navigate(
        self, workflow_state: WorkflowState, sub_goal: SubGoal, state: PageState
    ) -> Action:
        """Use WorkflowEngine to get the next action for a known page."""
        # Sync engine state with detected page
        if self._engine.current_state != workflow_state:
            try:
                self._engine.transition_to(workflow_state)
            except Exception:
                logger.warning("Forced state sync: %s -> %s",
                               self._engine.current_state.name, workflow_state.name)
                self._engine._previous_state = self._engine._current_state
                self._engine._state_history.append(self._engine._current_state)
                self._engine._current_state = workflow_state

        try:
            decision = await self._engine.decide_action()
            logger.info(
                "DeterministicNavigator: %s -> %s (0 ms, no LLM)",
                workflow_state.name,
                decision,
            )

            # Handle TRANSITION decisions — re-detect on next cycle.
            # IMPORTANT: Never directly click buttons on TRANSITION. The
            # fill-then-submit gate in _handle_patient_search/_handle_patient_create
            # must run first to ensure required fields are filled.
            if decision.action_type == ActionType.TRANSITION:
                if decision.target_state == WorkflowState.SOAP_ENTRY:
                    return Action(
                        type="semantic_click",
                        selector="clinical.encounter_link",
                        reason="Navigate to SOAP editor",
                    )
                # For all other transitions (including PATIENT_CREATE):
                # wait and let the next observe cycle re-detect the page,
                # which routes through the proper handler with fill gates.
                return Action(type="wait", reason=f"Transition to {decision.target_state.name}")

            # Handle REQUEST_INPUT — propagate as a request_input action so
            # the agent loop can pause and ask the user for missing data.
            if decision.action_type == ActionType.REQUEST_INPUT:
                metadata = decision.metadata or {}
                missing_field = metadata.get("missing_field", "unknown")
                label = metadata.get("label", "required information")
                logger.warning(
                    "REQUEST_INPUT: field=%s reason=%s — asking user",
                    missing_field, decision.reason,
                )
                return Action(
                    type="request_input",
                    text=missing_field,
                    reason=decision.reason,
                    selector=label,  # repurpose selector to carry the human-readable label
                )

            return _decision_to_action(decision)

        except Exception as exc:
            logger.error("WorkflowEngine decision failed: %s", exc)
            return await self._llm_navigate(sub_goal, state)

    # ------------------------------------------------------------------
    # LLM fallback
    # ------------------------------------------------------------------

    async def _llm_navigate(self, sub_goal: SubGoal, state: PageState) -> Action:
        """Fall back to LLM-based Navigator for unknown pages."""
        if self._llm_fallback is None:
            return Action(
                type="scroll",
                direction="down",
                reason="Unknown page, no LLM fallback — scrolling to discover elements",
            )

        try:
            clinical_note = self._task_context.get("clinical_note", {})
            credentials = self._task_context.get("credentials")
            user_responses = self._task_context.get("user_responses", {})

            result = await self._llm_fallback.get_action(
                goal=sub_goal.description,
                elements_text=state.elements_text(),
                clinical_data=clinical_note,
                credentials=credentials,
                user_responses=user_responses,
                page_url=state.url,
                page_title=state.title,
            )

            action_type = result.get("action", "wait")

            # Map legacy navigator results to core Action
            if action_type in ("goal_complete", "goal_blocked"):
                return Action(type="wait", reason=result.get("reason", action_type))

            return Action(
                type=action_type,
                element_index=result.get("index"),
                text=result.get("text", ""),
                direction=result.get("direction", ""),
                selector=result.get("selector_path", ""),
                reason=result.get("reason", "LLM navigator"),
            )
        except Exception as exc:
            logger.error("LLM navigator fallback failed: %s", exc)
            return Action(type="wait", reason=f"Navigation failed: {exc}")
