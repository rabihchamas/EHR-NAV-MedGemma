"""
Abstract base classes for the v2.0 Plan-Action-State Verification loop.

These interfaces define the contract that both Online (Gemini) and Local (Ollama)
implementations must fulfill. Each component is independently swappable.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List

from .state import Action, PageState, SubGoal, VerificationResult


class BaseStateObserver(ABC):
    """Captures current page state into a unified PageState."""

    @abstractmethod
    async def observe(self, page: Any, frame_context: str = "main") -> PageState:
        """Capture current page state. Returns unified PageState."""
        pass


class BasePlanner(ABC):
    """Generates the next sub-goal from the task description and current state."""

    @abstractmethod
    async def plan(
        self, task: str, state: PageState, history: List[Dict[str, Any]]
    ) -> SubGoal:
        """Generate next sub-goal from task and current state."""
        pass


class BaseNavigator(ABC):
    """Resolves a sub-goal into a specific executable browser action."""

    @abstractmethod
    async def navigate(self, sub_goal: SubGoal, state: PageState) -> Action:
        """Resolve sub-goal to specific executable action."""
        pass


class BaseVerifier(ABC):
    """Verifies that the page state changed as expected after an action."""

    @abstractmethod
    async def verify(
        self,
        before_state: PageState,
        after_state: PageState,
        expected: SubGoal,
    ) -> VerificationResult:
        """Verify state changed as expected after action."""
        pass


class BaseActionExecutor(ABC):
    """Executes a browser action and returns execution metadata."""

    @abstractmethod
    async def execute(self, action: Action) -> Dict[str, Any]:
        """Execute a browser action."""
        pass
