"""
PlaywrightStateObserver: Captures browser page state into unified PageState.

Concrete implementation of BaseStateObserver that uses Playwright's Page API
and the existing dom_distiller extraction to build a complete PageState snapshot.
Shared across both Online (Gemini) and Local (Ollama) modes.

Frame-aware: OpenEMR loads content in KnockoutJS tab iframes. After login, the
main page URL stays at ``main_screen.php`` while the actual content (patient
search, demographics, SOAP editor) lives inside unnamed iframes. This observer
detects the active content frame and extracts elements + page type from it.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

from .interfaces import BaseStateObserver
from .state import ElementSummary, PageState
from ..page_state import detect_page_state

logger = logging.getLogger(__name__)

# URLs that are NOT meaningful content frames (should be skipped)
_SKIP_FRAME_PATTERNS = (
    "about:blank",
    "main_screen.php",
    "tabs/main.php",
    "help_files/",
    "message_center_help",
    "logoutinnerframe",
)


class PlaywrightStateObserver(BaseStateObserver):
    """Captures current browser page state into a unified PageState.

    Uses Playwright's Page API for URL/title and delegates interactive-element
    extraction to the existing ``dom_distiller.extract_interactive_elements``.

    Frame-aware: detects OpenEMR content iframes and extracts from them.

    Parameters
    ----------
    max_elements : int
        Maximum number of interactive elements to include in the snapshot.
        Limits context size for downstream LLM consumers.
    """

    def __init__(self, max_elements: int = 50) -> None:
        self.max_elements = max_elements
        self._last_content_frame = None  # cache for action executor

    @property
    def last_content_frame(self):
        """The most recently detected content frame (or None)."""
        return self._last_content_frame

    # ------------------------------------------------------------------
    # BaseStateObserver implementation
    # ------------------------------------------------------------------

    async def observe(
        self, page: Any, frame_context: str = "main"
    ) -> PageState:
        """Capture current page state into a PageState snapshot.

        Parameters
        ----------
        page : playwright.async_api.Page
            The Playwright page instance.
        frame_context : str
            Identifier for the current frame context (default ``"main"``).

        Returns
        -------
        PageState
            A complete snapshot of the page, including URL, title,
            interactive elements, and detected page type.
        """
        try:
            # 1. Wait for basic page stability (non-fatal timeout)
            try:
                await page.wait_for_load_state(
                    "domcontentloaded", timeout=3000
                )
            except Exception:
                logger.debug("Timed out waiting for domcontentloaded; continuing anyway")

            # 2. Find active content frame (OpenEMR loads content in iframes)
            content_frame = await self._find_content_frame(page)
            self._last_content_frame = content_frame

            # 3. Determine effective context for element extraction
            if content_frame:
                effective_url = content_frame.url
                effective_context = content_frame
                frame_context = f"iframe:{content_frame.name or 'unnamed'}"
                logger.debug(
                    "Observer: using content frame url=%s", effective_url[:80]
                )
            else:
                effective_url = page.url
                effective_context = page
                frame_context = "main"

            url: str = effective_url
            title: str = await page.title()

            # 4. Extract interactive elements from the effective context
            from ..dom_distiller import extract_interactive_elements

            raw_elements: List[dict] = await extract_interactive_elements(
                effective_context
            )

            # Also grab main-page elements (menu) if we're in a content frame
            if content_frame:
                try:
                    main_elements = await extract_interactive_elements(page)
                    # Prepend main page elements (menu items) but mark them
                    for el in main_elements:
                        el["_frame"] = "main"
                    for el in raw_elements:
                        el["_frame"] = "content"
                    raw_elements = main_elements + raw_elements
                except Exception:
                    pass  # Non-critical

            # Convert raw dicts to ElementSummary models
            elements: List[ElementSummary] = []
            for el in raw_elements[: self.max_elements]:
                elements.append(
                    ElementSummary(
                        role=el.get("role", el.get("tag", "unknown")),
                        label=el.get("name", "") or el.get("aria-label", ""),
                        placeholder=el.get("placeholder", ""),
                        element_id=el.get("id", "") or "",
                        name=el.get("name", ""),
                        value=el.get("value", "") or "",
                        index=el.get("index", -1),
                        selector=el.get("selector", "") or el.get("xpath", ""),
                        attributes={
                            k: str(v)
                            for k, v in el.items()
                            if k
                            not in (
                                "index",
                                "role",
                                "name",
                                "tag",
                                "id",
                                "placeholder",
                                "selector",
                                "value",
                                "_frame",
                            )
                        },
                    )
                )

            # 5. Classify the page type using content frame for detection
            detected_type = await self._classify_page(
                page, url, title, content_frame
            )

            # 6. Build and return PageState
            return PageState(
                url=url,
                title=title,
                elements=elements,
                frame_context=frame_context,
                detected_page_type=detected_type,
            )

        except Exception as exc:
            logger.error("Observer.observe() failed: %s", exc, exc_info=True)
            error_url = ""
            try:
                error_url = page.url
            except Exception:
                pass
            return PageState(
                url=error_url,
                title="",
                elements=[],
                detected_page_type="error",
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _find_content_frame(self, page: Any) -> Optional[Any]:
        """Find the active OpenEMR content frame.

        OpenEMR uses KnockoutJS tabs that load content in unnamed iframes.
        The content frame has a URL like ``/interface/new/new.php`` or
        ``/interface/patient_file/...`` while the main page stays at
        ``main_screen.php``.

        Returns the most relevant content frame, or None if we're on a
        simple page (login) with no iframes.
        """
        frames = page.frames
        if len(frames) <= 1:
            return None  # No iframes, just the main page

        # Look for content frames with meaningful URLs
        candidates = []
        for frame in frames:
            url = frame.url
            if not url or any(skip in url for skip in _SKIP_FRAME_PATTERNS):
                continue
            # Skip frames that are the main frame itself
            if frame == page.main_frame:
                continue
            candidates.append(frame)

        if not candidates:
            return None

        # Priority 1: Popup/modal frames (transient, should take precedence)
        popup_paths = ("new_search_popup", "duplicate", "popup")
        for frame in candidates:
            if any(path in frame.url for path in popup_paths):
                logger.debug(
                    "Found popup frame (priority): %s", frame.url[:80]
                )
                return frame

        # Priority 2: Regular OpenEMR content frames
        content_paths = (
            "/new/new.php",          # patient search/create
            "/patient_file/",        # patient demographics/summary
            "/forms/",               # SOAP/encounter forms
            "/encounter/",           # encounter
            "/demographics",         # demographics
        )
        for frame in candidates:
            if any(path in frame.url for path in content_paths):
                logger.debug(
                    "Found OpenEMR content frame: %s", frame.url[:80]
                )
                return frame

        # Fall back to the last iframe (most recently loaded tab)
        if candidates:
            logger.debug(
                "Using last content frame candidate: %s",
                candidates[-1].url[:80],
            )
            return candidates[-1]

        return None

    async def _classify_page(
        self, page: Any, url: str, title: str,
        content_frame: Optional[Any] = None,
    ) -> str:
        """Classify page using multi-signal detection.

        When a content frame is present, uses it for DOM-based detection
        and its URL for URL-based detection instead of the main page
        (which stays at ``main_screen.php``).
        """
        try:
            # Use content frame for detection if available
            target = content_frame if content_frame else page
            detected = await detect_page_state(page, frame=target)
            return detected.lower()
        except Exception as exc:
            logger.warning("detect_page_state failed, falling back: %s", exc)
            # URL-based fallback using the effective URL
            url_lower = url.lower()
            if "login" in url_lower:
                return "login"
            if "new/new.php" in url_lower or "add_patient" in url_lower:
                return "patient_search"
            if "demographics" in url_lower or "patient_file" in url_lower:
                return "patient_summary"
            if "encounter" in url_lower or "forms" in url_lower:
                return "encounter"
            if "dashboard" in url_lower or "main_screen" in url_lower:
                return "dashboard"
            return "unknown"
