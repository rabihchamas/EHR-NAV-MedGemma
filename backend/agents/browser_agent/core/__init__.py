"""
Core Architecture Package (v2.0)

Plan-Action-State Verification loop for autonomous browser navigation.

This package provides:
- Data models: Unified state representation, sub-goal/action schemas
- Abstract interfaces: Mode-agnostic contracts for Planner, Navigator, Verifier, Observer, Executor
- Concrete implementations: PlaywrightStateObserver (state capture), StateVerifier (change detection)
- AgentLoop: Event-driven orchestrator running observe-plan-navigate-act-verify cycle

Usage:
    from backend.agents.browser_agent.core import create_agent, AgentLoop

    # With custom implementations (Phase 2/3)
    loop = create_agent(
        mode="online",
        planner=GeminiPlanner(),
        navigator=GeminiNavigator(),
        executor=PlaywrightExecutor(page),
    )

    async for event in loop.run("Login to OpenEMR", page):
        print(event["type"], event.get("sub_goal", ""))
"""

from typing import Optional

from .interfaces import (
    BaseActionExecutor,
    BaseNavigator,
    BasePlanner,
    BaseStateObserver,
    BaseVerifier,
)
from .deterministic_navigator import DeterministicNavigator
from .deterministic_planner import DeterministicPlanner
from .loop import AgentLoop
from .observer import PlaywrightStateObserver
from .playwright_executor import PlaywrightActionExecutor
from .state import (
    Action,
    ElementSummary,
    PageState,
    StateHistory,
    SubGoal,
    VerificationResult,
)
from .verifier import StateVerifier


def create_agent(
    mode: str = "local",
    planner: Optional[BasePlanner] = None,
    navigator: Optional[BaseNavigator] = None,
    verifier: Optional[BaseVerifier] = None,
    executor: Optional[BaseActionExecutor] = None,
    observer: Optional[BaseStateObserver] = None,
    **loop_kwargs,
) -> AgentLoop:
    """Factory function to create an AgentLoop with appropriate implementations.

    In Phase 1, only observer and verifier have concrete implementations.
    Planner, Navigator, and Executor require mode-specific implementations
    from Phase 2 (Online/Gemini) or Phase 3 (Local/Ollama).

    Args:
        mode: "online" (Gemini) or "local" (Ollama). Currently used for
              future automatic implementation selection.
        planner: BasePlanner implementation (required until Phase 2/3).
        navigator: BaseNavigator implementation (required until Phase 2/3).
        verifier: BaseVerifier implementation (defaults to StateVerifier).
        executor: BaseActionExecutor implementation (required).
        observer: BaseStateObserver implementation (defaults to PlaywrightStateObserver).
        **loop_kwargs: Passed to AgentLoop (max_iterations, etc.).

    Returns:
        Configured AgentLoop instance.

    Raises:
        ValueError: If required components not provided and no default available.
    """
    if observer is None:
        observer = PlaywrightStateObserver()
    if verifier is None:
        verifier = StateVerifier()

    if planner is None:
        raise ValueError(
            "planner is required. Provide a BasePlanner implementation. "
            "Concrete implementations will be available after "
            "Phase 2 (Gemini) or Phase 3 (Ollama)."
        )
    if navigator is None:
        raise ValueError(
            "navigator is required. Provide a BaseNavigator implementation. "
            "Concrete implementations will be available after "
            "Phase 2 (Gemini) or Phase 3 (Ollama)."
        )
    if executor is None:
        raise ValueError(
            "executor is required. Provide a BaseActionExecutor implementation. "
            "The existing ActionExecutor will be adapted in a future plan."
        )

    return AgentLoop(
        planner=planner,
        navigator=navigator,
        verifier=verifier,
        executor=executor,
        observer=observer,
        **loop_kwargs,
    )


__all__ = [
    # Data models
    "ElementSummary",
    "PageState",
    "StateHistory",
    "SubGoal",
    "Action",
    "VerificationResult",
    # Abstract interfaces
    "BaseStateObserver",
    "BasePlanner",
    "BaseNavigator",
    "BaseVerifier",
    "BaseActionExecutor",
    # Concrete implementations
    "PlaywrightStateObserver",
    "StateVerifier",
    "DeterministicPlanner",
    "DeterministicNavigator",
    "PlaywrightActionExecutor",
    # Orchestrator
    "AgentLoop",
    # Factory
    "create_agent",
]
