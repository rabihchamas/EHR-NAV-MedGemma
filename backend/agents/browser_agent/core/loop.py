"""
Core Agent Loop: Observe -> Plan -> Navigate -> Act -> Verify -> Repeat

Event-driven orchestrator that accepts abstract component implementations
and runs the Plan-Action-State Verification cycle.

Event Types
-----------
| Type      | When                        | Key Fields                    |
|-----------|-----------------------------|-------------------------------|
| observe   | After state capture         | state (common dict)           |
| plan      | After planner returns goal  | sub_goal                      |
| navigate  | After navigator returns act | action                        |
| execute   | After action executed       | result, action_type           |
| verify    | After state verification    | verification                  |
| milestone | On verified state change    | sub_goal, changes             |
| complete  | Planner signals task done   | reason                        |
| paused    | Loop is paused              | state                         |
| stopped   | Loop stopped by user        | reason                        |
| error     | Any component failure       | phase, message                |

All events include ``iteration: int`` for ordering.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

from .interfaces import (
    BaseActionExecutor,
    BaseNavigator,
    BasePlanner,
    BaseStateObserver,
    BaseVerifier,
)
from .state import Action, PageState, StateHistory, SubGoal, VerificationResult

logger = logging.getLogger(__name__)


class AgentLoop:
    """Event-driven ReAct loop orchestrator.

    Accepts any implementation of BasePlanner, BaseNavigator, BaseVerifier,
    BaseActionExecutor, and BaseStateObserver via dependency injection.

    The loop yields events as an async generator, enabling real-time
    WebSocket updates and user pause/resume control.
    """

    def __init__(
        self,
        planner: BasePlanner,
        navigator: BaseNavigator,
        verifier: BaseVerifier,
        executor: BaseActionExecutor,
        observer: BaseStateObserver,
        max_iterations: int = 50,
        max_consecutive_failures: int = 3,
        history_size: int = 5,
        action_delay: float = 0.5,
    ) -> None:
        self.planner = planner
        self.navigator = navigator
        self.verifier = verifier
        self.executor = executor
        self.observer = observer
        self.max_iterations = max_iterations
        self.max_consecutive_failures = max_consecutive_failures
        self.action_delay = action_delay

        self._running = False
        self._paused = False
        self._history = StateHistory(maxlen=history_size)

        # Same-action repeat detection (defense-in-depth)
        self._recent_actions: List[Tuple[str, str]] = []
        self._same_action_threshold = 4

    # ------------------------------------------------------------------
    # Control methods (called from outside the generator)
    # ------------------------------------------------------------------

    def pause(self) -> None:
        """Request loop pause. Takes effect at next iteration."""
        self._paused = True

    def resume(self) -> None:
        """Resume paused loop."""
        self._paused = False

    def stop(self) -> None:
        """Request loop stop. Takes effect at next iteration."""
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def history(self) -> StateHistory:
        """Access the state history (read-only view)."""
        return self._history

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def run(
        self, task: str, page: Any
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Run the observe-plan-navigate-act-verify cycle.

        Yields event dicts for WebSocket/frontend consumption.

        Args:
            task: High-level task description.
            page: Playwright Page object (passed to observer and executor).
        """
        self._running = True
        self._paused = False
        consecutive_failures = 0
        current_state: Optional[PageState] = None

        for iteration in range(self.max_iterations):
            # --- Control flow checks ---
            stop_event = self._check_control_flow(iteration)
            if stop_event:
                yield stop_event
                return

            # --- Handle pause ---
            if self._paused:
                async for pause_event in self._handle_pause(
                    iteration, current_state
                ):
                    yield pause_event
                if not self._running:
                    yield {
                        "type": "stopped",
                        "iteration": iteration,
                        "reason": "Stopped while paused",
                    }
                    return

            # --- OBSERVE ---
            current_state, obs_error = await self._handle_observe(
                page, iteration
            )
            if obs_error:
                yield obs_error
                consecutive_failures += 1
                if consecutive_failures >= self.max_consecutive_failures:
                    yield {
                        "type": "error",
                        "phase": "observe",
                        "message": (
                            f"Hard stop: {consecutive_failures} "
                            "consecutive failures"
                        ),
                        "iteration": iteration,
                    }
                    return
                continue
            self._history.add(current_state)
            yield {
                "type": "observe",
                "iteration": iteration,
                "state": current_state.to_common_dict(),
            }

            # --- PLAN ---
            sub_goal, plan_error = await self._handle_plan(
                task, current_state, iteration
            )
            if plan_error:
                yield plan_error
                consecutive_failures += 1
                if consecutive_failures >= self.max_consecutive_failures:
                    yield {
                        "type": "error",
                        "phase": "plan",
                        "message": (
                            f"Hard stop: {consecutive_failures} "
                            "consecutive planning failures"
                        ),
                        "iteration": iteration,
                    }
                    return
                continue
            yield {
                "type": "plan",
                "iteration": iteration,
                "sub_goal": sub_goal.model_dump(),
            }
            if sub_goal.complete:
                yield {
                    "type": "complete",
                    "iteration": iteration,
                    "reason": sub_goal.reason,
                    "sub_goal": sub_goal.description,
                }
                return

            # --- NAVIGATE ---
            action, nav_error = await self._handle_navigate(
                sub_goal, current_state, iteration
            )
            if nav_error:
                yield nav_error
                consecutive_failures += 1
                if consecutive_failures >= self.max_consecutive_failures:
                    yield {
                        "type": "error",
                        "phase": "navigate",
                        "message": (
                            f"Hard stop: {consecutive_failures} "
                            "consecutive navigation failures"
                        ),
                        "iteration": iteration,
                    }
                    return
                continue
            yield {
                "type": "navigate",
                "iteration": iteration,
                "action": action.model_dump(),
            }

            # --- Same-action repeat detection (defense-in-depth) ---
            action_sig = (action.type, action.selector)
            self._recent_actions.append(action_sig)
            if len(self._recent_actions) > self._same_action_threshold:
                self._recent_actions = self._recent_actions[
                    -self._same_action_threshold :
                ]
            if (
                len(self._recent_actions) >= self._same_action_threshold
                and len(set(self._recent_actions)) == 1
            ):
                logger.error(
                    "Same action repeated %d times: %s",
                    self._same_action_threshold,
                    action_sig,
                )
                yield {
                    "type": "error",
                    "phase": "stuck",
                    "message": (
                        f"Agent stuck: same action {action_sig} repeated "
                        f"{self._same_action_threshold} times"
                    ),
                    "iteration": iteration,
                    "last_action": action.model_dump(),
                }
                return

            # --- REQUEST_INPUT: pause and ask user ---
            if action.type == "request_input":
                yield {
                    "type": "question",
                    "iteration": iteration,
                    "field": action.text,          # e.g. "patient_name"
                    "question": action.reason,     # human-readable question
                    "label": action.selector,      # human-readable field label
                }
                # Skip execute/verify. Next iteration will re-observe.
                # The outer generator (agent.py) updates task context
                # with the user response before pulling the next event.
                consecutive_failures = 0  # user interaction is not a failure
                continue

            # --- EXECUTE + POST-OBSERVE + VERIFY ---
            after_state, verification, exec_events, executor_ok = (
                await self._handle_execute(
                    action, page, current_state, iteration,
                    sub_goal=sub_goal,
                )
            )
            for ev in exec_events:
                yield ev

            yield {
                "type": "verify",
                "iteration": iteration,
                "verification": verification.model_dump(),
            }

            # --- Stuck detection ---
            # An action counts as progress if EITHER:
            #   1. Verifier detected a state change, OR
            #   2. Executor succeeded on a data-entry action (type/select)
            # Clicks do NOT count as inherent progress — they must produce
            # a verifier-confirmed state change. This prevents infinite
            # loops where clicks succeed but nothing changes (e.g. menu).
            data_entry_actions = {
                "type", "select",
                "semantic_type", "semantic_select",
            }
            is_progress = verification.success or (
                executor_ok and action.type in data_entry_actions
            )

            if not is_progress:
                consecutive_failures += 1
                if consecutive_failures >= self.max_consecutive_failures:
                    yield {
                        "type": "error",
                        "phase": "stuck",
                        "message": (
                            f"Agent stuck: {consecutive_failures} "
                            "consecutive actions with no state change"
                        ),
                        "iteration": iteration,
                        "last_action": action.model_dump(),
                        "last_state": after_state.to_common_dict(),
                    }
                    return
            else:
                consecutive_failures = 0
                yield {
                    "type": "milestone",
                    "iteration": iteration,
                    "sub_goal": sub_goal.description,
                    "changes": verification.changed_fields,
                }

            self._history.add(after_state, action)
            current_state = after_state

        # Max iterations exhausted
        yield {
            "type": "error",
            "phase": "limit",
            "message": (
                f"Max iterations ({self.max_iterations}) "
                "reached without completion"
            ),
            "iteration": self.max_iterations,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_control_flow(self, iteration: int) -> Optional[Dict]:
        """Check stop signal. Returns stop event dict or None."""
        if not self._running:
            return {
                "type": "stopped",
                "iteration": iteration,
                "reason": "Stop requested",
            }
        return None

    async def _handle_observe(
        self, page: Any, iteration: int
    ) -> Tuple[Optional[PageState], Optional[Dict]]:
        """Observe current page state.

        Returns (state, None) on success or (None, error_event) on failure.
        """
        try:
            state = await self.observer.observe(page)
            return state, None
        except Exception as exc:
            logger.error("Observe failed at iteration %d: %s", iteration, exc)
            return None, {
                "type": "error",
                "phase": "observe",
                "message": str(exc),
                "iteration": iteration,
            }

    async def _handle_plan(
        self, task: str, state: PageState, iteration: int
    ) -> Tuple[Optional[SubGoal], Optional[Dict]]:
        """Plan next sub-goal.

        Returns (sub_goal, None) on success or (None, error_event) on failure.
        """
        try:
            sub_goal = await self.planner.plan(
                task, state, self._history.get_context_for_planner()
            )
            return sub_goal, None
        except Exception as exc:
            logger.error("Plan failed at iteration %d: %s", iteration, exc)
            return None, {
                "type": "error",
                "phase": "plan",
                "message": str(exc),
                "iteration": iteration,
            }

    async def _handle_navigate(
        self, sub_goal: SubGoal, state: PageState, iteration: int
    ) -> Tuple[Optional[Action], Optional[Dict]]:
        """Navigate sub-goal to action.

        Returns (action, None) on success or (None, error_event) on failure.
        """
        try:
            action = await self.navigator.navigate(sub_goal, state)
            return action, None
        except Exception as exc:
            logger.error(
                "Navigate failed at iteration %d: %s", iteration, exc
            )
            return None, {
                "type": "error",
                "phase": "navigate",
                "message": str(exc),
                "iteration": iteration,
            }

    async def _handle_execute(
        self,
        action: Action,
        page: Any,
        before_state: PageState,
        iteration: int,
        sub_goal: Optional[SubGoal] = None,
    ) -> Tuple[PageState, VerificationResult, List[Dict], bool]:
        """Execute action, re-observe, and verify.

        Returns (after_state, verification_result, events_list, executor_succeeded).
        """
        events: List[Dict] = []
        executor_succeeded = False

        # Execute the action
        try:
            result = await self.executor.execute(action)
            executor_succeeded = (
                isinstance(result, dict) and result.get("status") == "ok"
            )
            events.append(
                {
                    "type": "execute",
                    "iteration": iteration,
                    "action_type": action.type,
                    "result": result,
                }
            )
        except Exception as exc:
            logger.error("Execute failed at iteration %d: %s", iteration, exc)
            events.append(
                {
                    "type": "error",
                    "phase": "execute",
                    "message": str(exc),
                    "iteration": iteration,
                }
            )
            return (
                before_state,
                VerificationResult(
                    success=False,
                    summary=f"Execution failed: {exc}",
                ),
                events,
                False,
            )

        # Wait for page to settle
        await asyncio.sleep(self.action_delay)

        # Post-action observation
        try:
            after_state = await self.observer.observe(page)
        except Exception as exc:
            logger.error(
                "Post-observe failed at iteration %d: %s", iteration, exc
            )
            events.append(
                {
                    "type": "error",
                    "phase": "post_observe",
                    "message": str(exc),
                    "iteration": iteration,
                }
            )
            after_state = before_state

        # Verify state change
        expected = sub_goal if sub_goal is not None else SubGoal(description="", reason="")
        try:
            verification = await self.verifier.verify(
                before_state, after_state, expected
            )
        except Exception as exc:
            logger.error("Verify failed at iteration %d: %s", iteration, exc)
            events.append(
                {
                    "type": "error",
                    "phase": "verify",
                    "message": str(exc),
                    "iteration": iteration,
                }
            )
            verification = VerificationResult(
                success=False,
                summary=f"Verification failed: {exc}",
            )

        return after_state, verification, events, executor_succeeded

    async def _handle_pause(
        self, iteration: int, current_state: Optional[PageState]
    ) -> AsyncGenerator[Dict, None]:
        """Handle pause loop, yielding paused events until resume or stop."""
        while self._paused and self._running:
            yield {
                "type": "paused",
                "iteration": iteration,
                "state": (
                    current_state.to_common_dict() if current_state else None
                ),
            }
            await asyncio.sleep(0.5)
