"""
PlaywrightActionExecutor: Adapter from core.Action to ActionExecutor.

Thin adapter implementing ``BaseActionExecutor`` that converts ``Action``
pydantic models into the dict format expected by ``ActionExecutor.execute()``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from .interfaces import BaseActionExecutor
from .state import Action

logger = logging.getLogger(__name__)


class PlaywrightActionExecutor(BaseActionExecutor):
    """Converts core ``Action`` models to legacy executor dict calls.

    Parameters
    ----------
    executor : ActionExecutor
        The existing action executor instance (from ``agent.py``).
    """

    def __init__(self, executor: Any) -> None:
        self._executor = executor

    async def execute(self, action: Action) -> Dict[str, Any]:
        """Execute a browser action by delegating to the legacy executor.

        Maps ``Action`` pydantic model fields to the dict format that
        ``ActionExecutor.execute()`` expects, supporting ``semantic_click``,
        ``semantic_type``, ``click``, ``type``, ``scroll``, ``wait``, etc.
        """
        action_dict: Dict[str, Any] = {"action": action.type, "reason": action.reason}

        if action.type in ("semantic_click", "semantic_type", "semantic_select"):
            action_dict["selector_path"] = action.selector
            if action.text:
                action_dict["text"] = action.text
                if action.type == "semantic_select":
                    action_dict["value"] = action.text
        elif action.type in ("click", "type", "select"):
            if action.element_index is not None:
                action_dict["index"] = action.element_index
            if action.text:
                action_dict["text"] = action.text
            if action.type == "select":
                action_dict["value"] = action.text
        elif action.type == "scroll":
            action_dict["direction"] = action.direction or "down"
        elif action.type == "wait":
            action_dict["seconds"] = 1
        elif action.type == "navigate":
            action_dict["url"] = action.url

        result = await self._executor.execute(action_dict)
        return result
