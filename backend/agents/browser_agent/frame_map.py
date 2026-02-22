"""
Frame Map for OpenEMR iframe navigation.

OpenEMR uses nested iframes (left_nav, RTop/main, modalframe).
This module provides reliable frame identification and switching
for deterministic browser automation.
"""

import asyncio
import logging
from typing import Dict, Optional

from playwright.async_api import Page, Frame

logger = logging.getLogger(__name__)

__all__ = [
    "FrameMap",
    "is_frame_ready",
    "wait_for_frame",
    "get_frame_url",
]


class FrameMap:
    """
    Maps logical frame names to Playwright Frame objects.

    Handles OpenEMR's multi-frame architecture:
    - left_nav: Navigation sidebar frame
    - main: RTop main content area
    - modal: modalframe for dialogs/popups

    Features:
    - Lazy frame discovery with caching
    - Automatic cache invalidation on detached frames
    - Priority-based focus detection
    """

    # Map logical names to OpenEMR frame names
    FRAME_NAMES: Dict[str, str] = {
        "left_nav": "left_nav",      # Navigation frame
        "main": "RTop",               # Main content area
        "modal": "modalframe",        # Dialog/popup frame
    }

    # Priority order for focus detection (most specific first)
    FOCUS_PRIORITY = ["modal", "main", "left_nav"]

    def __init__(self, page: Page):
        """
        Initialize FrameMap with a Playwright page.

        Args:
            page: Playwright Page object to use for frame discovery
        """
        self.page = page
        self._frame_cache: Dict[str, Frame] = {}
        logger.debug("FrameMap initialized for page: %s", page.url)

    async def get_frame(self, logical_name: str) -> Optional[Frame]:
        """
        Get frame by logical name (left_nav, main, modal).

        Uses caching with automatic invalidation when frames are detached.

        Args:
            logical_name: Logical frame identifier ("left_nav", "main", "modal")

        Returns:
            Frame object if found and valid, None otherwise
        """
        frame_name = self.FRAME_NAMES.get(logical_name)
        if not frame_name:
            logger.warning("Unknown logical frame name: %s", logical_name)
            return None

        # Check cache first
        if logical_name in self._frame_cache:
            cached_frame = self._frame_cache[logical_name]
            if not cached_frame.is_detached():
                logger.debug("Cache hit for frame '%s'", logical_name)
                return cached_frame
            else:
                logger.debug("Cached frame '%s' is detached, removing from cache", logical_name)
                del self._frame_cache[logical_name]

        # Query page for frame
        frame = self.page.frame(name=frame_name)
        if frame:
            self._frame_cache[logical_name] = frame
            logger.debug("Frame '%s' found and cached (actual name: %s)", logical_name, frame_name)
        else:
            logger.debug("Frame '%s' not found (actual name: %s)", logical_name, frame_name)

        return frame

    async def get_current_frame(self) -> str:
        """
        Identify which frame currently has focus.

        Checks frames in priority order: modal -> main -> left_nav.
        Returns the logical name of the first frame with document focus.

        Returns:
            Logical name of focused frame, defaults to "main" if none focused
        """
        for logical_name in self.FOCUS_PRIORITY:
            frame = await self.get_frame(logical_name)
            if frame:
                try:
                    has_focus = await frame.evaluate("() => document.hasFocus()")
                    if has_focus:
                        logger.debug("Frame '%s' has focus", logical_name)
                        return logical_name
                except Exception as e:
                    # Frame might be detached or not ready
                    logger.debug(
                        "Could not check focus for frame '%s': %s",
                        logical_name,
                        str(e)
                    )
                    continue

        # Default to main frame if no focused frame found
        logger.debug("No focused frame found, defaulting to 'main'")
        return "main"

    async def switch_to_frame(
        self,
        logical_name: str,
        timeout_ms: int = 5000
    ) -> Optional[Frame]:
        """
        Switch to a frame and wait for it to be ready.

        Waits for the frame to reach domcontentloaded state with timeout.

        Args:
            logical_name: Logical frame identifier ("left_nav", "main", "modal")
            timeout_ms: Maximum time to wait for frame readiness in milliseconds

        Returns:
            Frame object if switch successful, None on timeout or not found
        """
        start_time = asyncio.get_event_loop().time()
        timeout_sec = timeout_ms / 1000

        while True:
            frame = await self.get_frame(logical_name)

            if frame and not frame.is_detached():
                try:
                    # Wait for frame to be loaded
                    await frame.wait_for_load_state(
                        "domcontentloaded",
                        timeout=min(2000, timeout_ms)
                    )
                    logger.debug("Successfully switched to frame '%s'", logical_name)
                    return frame
                except Exception as e:
                    logger.debug(
                        "Frame '%s' not ready yet: %s",
                        logical_name,
                        str(e)
                    )

            # Check timeout
            elapsed = asyncio.get_event_loop().time() - start_time
            if elapsed >= timeout_sec:
                logger.warning(
                    "Timeout waiting for frame '%s' after %.1fs",
                    logical_name,
                    elapsed
                )
                return None

            # Wait before retry
            await asyncio.sleep(0.1)

    def invalidate_cache(self) -> None:
        """
        Clear the frame cache.

        Call this after navigation events or when frames may have been
        recreated. The next get_frame() call will re-query the page.
        """
        cache_size = len(self._frame_cache)
        self._frame_cache.clear()
        logger.debug("Frame cache invalidated (cleared %d entries)", cache_size)


async def is_frame_ready(frame: Frame) -> bool:
    """
    Check if a frame is usable for interactions.

    Validates that the frame is not detached and can execute JavaScript.

    Args:
        frame: Playwright Frame object to validate

    Returns:
        True if frame is ready for interactions, False otherwise
    """
    if frame.is_detached():
        logger.debug("Frame is detached")
        return False

    try:
        # Try to execute simple JavaScript
        await frame.evaluate("() => true")
        return True
    except Exception as e:
        logger.debug("Frame not ready: %s", str(e))
        return False


async def wait_for_frame(
    page: Page,
    frame_name: str,
    timeout_ms: int = 10000
) -> Optional[Frame]:
    """
    Wait for a frame to appear and become ready.

    Useful for waiting for dynamically loaded frames like modals.

    Args:
        page: Playwright Page object
        frame_name: Name attribute of the frame to wait for
        timeout_ms: Maximum time to wait in milliseconds

    Returns:
        Frame object when found and ready, None on timeout
    """
    start_time = asyncio.get_event_loop().time()
    timeout_sec = timeout_ms / 1000

    while True:
        frame = page.frame(name=frame_name)

        if frame and not frame.is_detached():
            # Verify frame is actually ready
            if await is_frame_ready(frame):
                logger.debug("Frame '%s' is ready", frame_name)
                return frame

        # Check timeout
        elapsed = asyncio.get_event_loop().time() - start_time
        if elapsed >= timeout_sec:
            logger.warning(
                "Timeout waiting for frame '%s' after %.1fs",
                frame_name,
                elapsed
            )
            return None

        # Wait before retry
        await asyncio.sleep(0.1)


async def get_frame_url(frame: Frame) -> str:
    """
    Safely get the URL of a frame.

    Args:
        frame: Playwright Frame object

    Returns:
        Frame URL string, or empty string if frame is invalid
    """
    try:
        if frame and not frame.is_detached():
            return frame.url
    except Exception as e:
        logger.debug("Could not get frame URL: %s", str(e))

    return ""
