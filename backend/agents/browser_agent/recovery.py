"""
Recovery Manager for OpenEMR Browser Agent.

Detects stuck states and breaks loops by monitoring:
1. Repeated failed actions (same selector 3x)
2. State timeout (e.g., PATIENT_SEARCH for 60s)

When detected, triggers graduated recovery or hard stop.
"""

import time
import asyncio
import logging
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from playwright.async_api import Page

from .workflow_state import WorkflowState

logger = logging.getLogger(__name__)


class RecoveryAction(Enum):
    """Actions the recovery manager can take."""
    CONTINUE = "continue"      # No issue detected
    RETRY = "retry"            # Retry the action
    BACK = "back"              # Navigate back
    REFRESH = "refresh"        # Refresh page
    RE_LOGIN = "re_login"      # Start over from login
    HARD_STOP = "hard_stop"    # Unrecoverable - stop agent


@dataclass
class ActionRecord:
    """Record of an action attempt."""
    selector: str
    state: WorkflowState
    timestamp: float
    success: bool
    error: Optional[str] = None


@dataclass
class StateRecord:
    """Record of state entry."""
    state: WorkflowState
    entered_at: float
    action_count: int = 0


class StuckStateError(Exception):
    """
    Raised when agent is stuck in unrecoverable state.

    Contains diagnostic information for clean error reporting.
    """

    def __init__(
        self,
        message: str,
        state: WorkflowState,
        screenshot_path: Optional[str] = None,
        action_history: Optional[List[Dict]] = None,
        duration_seconds: float = 0.0
    ):
        self.state = state
        self.screenshot_path = screenshot_path
        self.action_history = action_history or []
        self.duration_seconds = duration_seconds
        super().__init__(message)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "error": str(self),
            "state": self.state.value,
            "screenshot": self.screenshot_path,
            "action_history": self.action_history,
            "duration_seconds": self.duration_seconds,
        }


class RecoveryManager:
    """
    Manages loop detection and recovery for browser agent.

    Usage:
        recovery = RecoveryManager(page, screenshot_dir="/tmp/screenshots")

        # In action loop:
        action = recovery.check_before_action(current_state, selector)
        if action == RecoveryAction.HARD_STOP:
            raise recovery.create_stuck_error()

        # After action:
        recovery.record_action(selector, state, success=True)
    """

    # Configuration
    MAX_SAME_SELECTOR_FAILURES = 3
    MAX_STATE_DURATION_SECONDS = 60.0  # Default for PATIENT_SEARCH
    MAX_TOTAL_ACTIONS = 100  # Absolute limit

    # State-specific timeouts (in seconds)
    STATE_TIMEOUTS = {
        WorkflowState.PATIENT_SEARCH: 60.0,
        WorkflowState.PATIENT_CREATE: 120.0,  # Form filling takes longer
        WorkflowState.SOAP_ENTRY: 120.0,
        WorkflowState.LOGIN: 30.0,
        WorkflowState.UNKNOWN: 30.0,
    }

    def __init__(
        self,
        page: Page,
        screenshot_dir: Optional[str] = None,
        max_selector_failures: int = 3,
        default_timeout: float = 60.0
    ):
        """
        Initialize recovery manager.

        Args:
            page: Playwright Page for screenshots
            screenshot_dir: Directory for error screenshots
            max_selector_failures: Max failures on same selector before stop
            default_timeout: Default state timeout in seconds
        """
        self._page = page
        self._screenshot_dir = Path(screenshot_dir) if screenshot_dir else Path("/tmp/openemr_recovery")
        self._max_failures = max_selector_failures
        self._default_timeout = default_timeout

        # Action tracking
        self._action_history: List[ActionRecord] = []
        self._selector_failures: Dict[str, int] = {}

        # State tracking
        self._current_state_record: Optional[StateRecord] = None
        self._state_history: List[StateRecord] = []

        # Recovery attempts
        self._recovery_level = 0  # 0=none, 1=back, 2=refresh, 3=re-login, 4=stop

        # Page stagnation tracking (unchanged page detection)
        self._unchanged_action_count = 0

        # Ensure screenshot directory exists
        self._screenshot_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "RecoveryManager initialized: max_failures=%d, default_timeout=%.1fs",
            self._max_failures, self._default_timeout
        )

    def enter_state(self, state: WorkflowState) -> None:
        """
        Record entering a new state.

        Args:
            state: The state being entered
        """
        now = time.time()

        # Save previous state to history
        if self._current_state_record:
            self._state_history.append(self._current_state_record)

        # Start tracking new state
        self._current_state_record = StateRecord(
            state=state,
            entered_at=now,
            action_count=0
        )

        # Reset recovery level on successful state change
        if self._recovery_level > 0:
            logger.info("State changed to %s - resetting recovery level", state.value)
            self._recovery_level = 0

        logger.debug("Entered state: %s", state.value)

    def record_action(
        self,
        selector: str,
        state: WorkflowState,
        success: bool,
        error: Optional[str] = None
    ) -> None:
        """
        Record an action attempt.

        Args:
            selector: The selector used
            state: Current workflow state
            success: Whether action succeeded
            error: Error message if failed
        """
        record = ActionRecord(
            selector=selector,
            state=state,
            timestamp=time.time(),
            success=success,
            error=error
        )

        self._action_history.append(record)

        # Track failures per selector
        if not success:
            self._selector_failures[selector] = self._selector_failures.get(selector, 0) + 1
            logger.warning(
                "Action failed on '%s': %d/%d failures",
                selector[:50], self._selector_failures[selector], self._max_failures
            )
        else:
            # Reset failure count on success
            self._selector_failures[selector] = 0

        # Update state action count
        if self._current_state_record and self._current_state_record.state == state:
            self._current_state_record.action_count += 1

    def check_before_action(
        self,
        current_state: WorkflowState,
        selector: str
    ) -> RecoveryAction:
        """
        Check if action should proceed or recovery is needed.

        Call this BEFORE each action attempt.

        Args:
            current_state: Current workflow state
            selector: Selector about to be used

        Returns:
            RecoveryAction indicating what to do
        """
        # Check 1: Selector failure limit
        failures = self._selector_failures.get(selector, 0)
        if failures >= self._max_failures:
            logger.error(
                "Selector '%s' failed %d times - triggering hard stop",
                selector[:50], failures
            )
            return RecoveryAction.HARD_STOP

        # Check 2: State timeout
        if self._current_state_record:
            duration = time.time() - self._current_state_record.entered_at
            timeout = self.STATE_TIMEOUTS.get(current_state, self._default_timeout)

            if duration > timeout:
                logger.error(
                    "State %s exceeded timeout: %.1fs > %.1fs",
                    current_state.value, duration, timeout
                )
                return self._determine_recovery_action()

        # Check 3: Total action limit
        if len(self._action_history) >= self.MAX_TOTAL_ACTIONS:
            logger.error("Total action limit reached: %d", len(self._action_history))
            return RecoveryAction.HARD_STOP

        return RecoveryAction.CONTINUE

    def _determine_recovery_action(self) -> RecoveryAction:
        """Determine graduated recovery action based on current level."""
        self._recovery_level += 1

        if self._recovery_level == 1:
            logger.info("Recovery level 1: Attempting BACK")
            return RecoveryAction.BACK
        elif self._recovery_level == 2:
            logger.info("Recovery level 2: Attempting REFRESH")
            return RecoveryAction.REFRESH
        elif self._recovery_level == 3:
            logger.info("Recovery level 3: Attempting RE_LOGIN")
            return RecoveryAction.RE_LOGIN
        else:
            logger.error("Recovery level 4: HARD_STOP")
            return RecoveryAction.HARD_STOP

    async def take_screenshot(self, prefix: str = "stuck") -> str:
        """
        Capture screenshot for error reporting.

        Args:
            prefix: Filename prefix

        Returns:
            Path to screenshot file
        """
        timestamp = int(time.time())
        filename = f"{prefix}_{timestamp}.png"
        path = self._screenshot_dir / filename

        try:
            await self._page.screenshot(path=str(path), full_page=True)
            logger.info("Screenshot saved: %s", path)
            return str(path)
        except Exception as e:
            logger.error("Failed to capture screenshot: %s", e)
            return ""

    async def create_stuck_error(self) -> StuckStateError:
        """
        Create StuckStateError with full diagnostic info.

        Call this when hard stop is triggered.

        Returns:
            StuckStateError with screenshot and history
        """
        # Capture screenshot
        screenshot_path = await self.take_screenshot("stuck_state")

        # Build action history summary
        recent_actions = self._action_history[-10:]  # Last 10 actions
        action_summary = [
            {
                "selector": a.selector[:50],
                "state": a.state.value,
                "success": a.success,
                "error": a.error,
            }
            for a in recent_actions
        ]

        # Calculate duration
        duration = 0.0
        if self._current_state_record:
            duration = time.time() - self._current_state_record.entered_at

        state = (
            self._current_state_record.state
            if self._current_state_record
            else WorkflowState.UNKNOWN
        )

        return StuckStateError(
            message=f"Agent stuck in state {state.value} for {duration:.1f}s",
            state=state,
            screenshot_path=screenshot_path,
            action_history=action_summary,
            duration_seconds=duration,
        )

    def get_state_duration(self) -> float:
        """Get duration in current state in seconds."""
        if self._current_state_record:
            return time.time() - self._current_state_record.entered_at
        return 0.0

    def get_action_count(self) -> int:
        """Get total action count."""
        return len(self._action_history)

    def get_failure_count(self, selector: str) -> int:
        """Get failure count for a specific selector."""
        return self._selector_failures.get(selector, 0)

    def reset(self) -> None:
        """Reset all tracking state."""
        self._action_history.clear()
        self._selector_failures.clear()
        self._current_state_record = None
        self._state_history.clear()
        self._recovery_level = 0
        self._unchanged_action_count = 0
        logger.info("RecoveryManager reset")

    def record_page_change(self, changed: bool) -> None:
        """
        Record whether the page changed after an action.

        Used for stagnation detection - consecutive unchanged actions
        may indicate the agent is stuck.

        Args:
            changed: True if page state changed, False otherwise
        """
        if changed:
            self._unchanged_action_count = 0
        else:
            self._unchanged_action_count += 1
            if self._unchanged_action_count >= 3:
                logger.warning(
                    "Page stagnation detected: %d consecutive unchanged actions",
                    self._unchanged_action_count
                )

    def get_unchanged_count(self) -> int:
        """Get count of consecutive unchanged actions."""
        return self._unchanged_action_count

    def get_summary(self) -> Dict[str, Any]:
        """Get summary of recovery state for logging."""
        return {
            "total_actions": len(self._action_history),
            "current_state": (
                self._current_state_record.state.value
                if self._current_state_record else None
            ),
            "state_duration": self.get_state_duration(),
            "recovery_level": self._recovery_level,
            "failed_selectors": {
                k: v for k, v in self._selector_failures.items() if v > 0
            },
        }


# Convenience functions for integration

async def check_and_recover(
    recovery_manager: RecoveryManager,
    state: WorkflowState,
    selector: str,
    page: Page
) -> bool:
    """
    Check if recovery is needed and attempt it.

    Args:
        recovery_manager: RecoveryManager instance
        state: Current state
        selector: Selector about to use
        page: Playwright page for recovery actions

    Returns:
        True if should continue, False if hard stop needed

    Raises:
        StuckStateError: If unrecoverable
    """
    action = recovery_manager.check_before_action(state, selector)

    if action == RecoveryAction.CONTINUE:
        return True

    if action == RecoveryAction.BACK:
        try:
            await page.go_back(timeout=5000)
            await page.wait_for_load_state("domcontentloaded", timeout=5000)
            return True
        except Exception as e:
            logger.warning("Back navigation failed: %s", e)
            # Continue to next recovery level on next check
            return True

    if action == RecoveryAction.REFRESH:
        try:
            await page.reload(timeout=10000)
            await page.wait_for_load_state("domcontentloaded", timeout=5000)
            return True
        except Exception as e:
            logger.warning("Refresh failed: %s", e)
            return True

    if action == RecoveryAction.RE_LOGIN:
        # Caller should handle re-login
        logger.warning("Re-login required - caller should handle")
        return True

    if action == RecoveryAction.HARD_STOP:
        raise await recovery_manager.create_stuck_error()

    return True


# Export for package
__all__ = [
    "RecoveryManager",
    "RecoveryAction",
    "StuckStateError",
    "ActionRecord",
    "StateRecord",
    "check_and_recover",
]
