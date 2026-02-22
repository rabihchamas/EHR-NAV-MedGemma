"""
StateVerifier: Compares before/after page states to determine action effectiveness.

Concrete implementation of BaseVerifier that performs structural comparison of
two PageState snapshots. No LLM inference required -- purely deterministic.
Shared across both Online (Gemini) and Local (Ollama) modes.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from .interfaces import BaseVerifier
from .state import PageState, SubGoal, VerificationResult

logger = logging.getLogger(__name__)


class StateVerifier(BaseVerifier):
    """Verifies that a browser action produced an observable state change.

    Compares before and after PageState snapshots, detecting changes in URL,
    title, elements, page type, and frame context. Success is determined by
    whether *any* observable change occurred (unless the sub-goal signals
    completion).

    Parameters
    ----------
    strict : bool
        Reserved for future use. When True, could enforce stricter matching
        against sub-goal expectations.
    """

    def __init__(self, strict: bool = False) -> None:
        self.strict = strict

    # ------------------------------------------------------------------
    # BaseVerifier implementation
    # ------------------------------------------------------------------

    async def verify(
        self,
        before_state: PageState,
        after_state: PageState,
        expected: SubGoal,
    ) -> VerificationResult:
        """Compare before/after states and determine whether the action succeeded.

        Parameters
        ----------
        before_state : PageState
            Page state captured immediately before the action.
        after_state : PageState
            Page state captured immediately after the action.
        expected : SubGoal
            The sub-goal the action was meant to achieve.

        Returns
        -------
        VerificationResult
            Contains success flag, list of changed fields, any unexpected
            changes, detailed diffs, and a human-readable summary.
        """
        changed_fields: List[str] = []
        unexpected_changes: List[str] = []
        details: Dict[str, Any] = {}

        # 1. Detect URL change
        if before_state.url != after_state.url:
            changed_fields.append("url")
            details["url"] = {
                "before": before_state.url,
                "after": after_state.url,
            }

        # 2. Detect title change
        if before_state.title != after_state.title:
            changed_fields.append("title")
            details["title"] = {
                "before": before_state.title,
                "after": after_state.title,
            }

        # 3. Detect element count change
        before_count = len(before_state.elements)
        after_count = len(after_state.elements)
        if before_count != after_count:
            changed_fields.append("elements")
            details["element_count"] = {
                "before": before_count,
                "after": after_count,
                "delta": after_count - before_count,
            }

        # 4. Detect element label changes (more granular than count)
        before_labels = {
            f"{e.role}:{e.label}" for e in before_state.elements
        }
        after_labels = {
            f"{e.role}:{e.label}" for e in after_state.elements
        }
        new_elements = after_labels - before_labels
        removed_elements = before_labels - after_labels
        if new_elements or removed_elements:
            if "elements" not in changed_fields:
                changed_fields.append("elements")
            details["element_changes"] = {
                "added": list(new_elements)[:10],
                "removed": list(removed_elements)[:10],
            }

        # 4b. Detect input value changes (critical for type actions)
        before_values = {
            f"{e.name or e.element_id or e.label}": e.value
            for e in before_state.elements if e.value
        }
        after_values = {
            f"{e.name or e.element_id or e.label}": e.value
            for e in after_state.elements if e.value
        }
        if before_values != after_values:
            changed_fields.append("input_values")
            # Find which fields changed
            all_keys = set(before_values) | set(after_values)
            value_changes = {}
            for key in all_keys:
                bv = before_values.get(key, "")
                av = after_values.get(key, "")
                if bv != av:
                    value_changes[key] = {"before": bv[:50], "after": av[:50]}
            details["input_values"] = value_changes

        # 5. Detect page type change
        if before_state.detected_page_type != after_state.detected_page_type:
            changed_fields.append("page_type")
            details["page_type"] = {
                "before": before_state.detected_page_type,
                "after": after_state.detected_page_type,
            }

        # 6. Detect frame context change
        if before_state.frame_context != after_state.frame_context:
            changed_fields.append("frame_context")

        # 7. Check for unexpected error-like elements in after_state
        error_keywords = {"error", "alert", "warning"}
        for element in after_state.elements:
            label_lower = element.label.lower()
            if any(kw in label_lower for kw in error_keywords):
                unexpected_changes.append(
                    f"Potential issue element: {element.role}:'{element.label}'"
                )

        # 8. Determine success
        if expected.complete:
            # Planner is signaling the overall goal is done
            success = True
        else:
            # Any observable state change means the action had an effect
            success = len(changed_fields) > 0

        # 9. Build human-readable summary
        summary = self._build_summary(
            success, changed_fields, unexpected_changes, expected
        )

        return VerificationResult(
            success=success,
            changed_fields=changed_fields,
            unexpected_changes=unexpected_changes,
            details=details,
            summary=summary,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_summary(
        self,
        success: bool,
        changed_fields: List[str],
        unexpected_changes: List[str],
        expected: SubGoal,
    ) -> str:
        """Build a concise human-readable verification summary."""
        parts: List[str] = []

        if success:
            parts.append(f"Action succeeded for sub-goal: '{expected.description}'.")
        else:
            parts.append(
                f"No observable change for sub-goal: '{expected.description}'."
            )

        if changed_fields:
            parts.append(f"Changed: {', '.join(changed_fields)}.")

        if unexpected_changes:
            parts.append(
                f"Warnings: {'; '.join(unexpected_changes[:3])}."
            )

        return " ".join(parts)
