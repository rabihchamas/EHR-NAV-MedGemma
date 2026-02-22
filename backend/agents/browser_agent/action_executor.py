"""
Execute browser actions with visible cursor animation.

This module provides the execution layer for browser automation,
including visual feedback through an animated cursor overlay.
"""

from playwright.async_api import Page, Frame, TimeoutError as PlaywrightTimeout
import asyncio
import logging
import time
from typing import Optional, Dict, List, Any, Union

from .dom_distiller import (
    move_cursor,
    pulse_cursor,
    inject_cursor,
    highlight_element
)
from .selectors import OpenEMRSelectors, get_selectors_for_frame

logger = logging.getLogger(__name__)

# JavaScript to check if cursor element exists in DOM
CURSOR_CHECK_JS = "() => document.getElementById('ai-cursor') !== null"

# Configuration for cursor retry logic
CURSOR_RETRY_MAX_ATTEMPTS = 3
CURSOR_RETRY_DELAY_MS = 200
CURSOR_CHECK_INTERVAL_S = 2.0  # Rate limit cursor checks


_CSS_FALLBACKS = {
    "auth.username":       '#authUser, input[name="authUser"]',
    "auth.password":       '#clearPass, input[type="password"]',
    "auth.login_button":   '#login-button, button[type="submit"]',
    "navigation.patient_menu": 'div.menuLabel.dropdown-toggle:has-text("Patient")',
    "navigation.new_search_menu": 'div.menuLabel:has-text("New/Search")',
    "patient_search.fname": '#form_fname, input[name="fname"]',
    "patient_search.lname": '#form_lname, input[name="lname"]',
    "patient_search.dob": '#form_DOB, input[name="DOB"]',
    "patient_search.sex": '#form_sex, select[name="sex"]',
    "patient_search.search_button": '#submitbtn, input[type="submit"][value="Search"]',
    "patient_search.create_new_button": '#create, button:has-text("Create New Patient")',
    "patient_search.confirm_create_button": 'button:has-text("Confirm Create New Patient")',
}


class ActionExecutor:
    """
    Executes browser actions with visual feedback.

    Provides human-visible automation with animated cursor movements
    and action feedback to make the AI agent's behavior transparent.
    """

    def __init__(self, page: Page):
        """
        Initialize executor with a Playwright page.

        Args:
            page: Playwright Page instance to control
        """
        self.page = page
        self.elements: List[Dict[str, Any]] = []
        self._cursor_injected = False
        self._last_cursor_check = 0.0  # Timestamp for rate-limiting cursor checks
        self.selectors: Optional[OpenEMRSelectors] = None

    async def setup(self) -> bool:
        """
        Initialize cursor overlay and prepare for action execution.

        Returns:
            True if setup successful
        """
        try:
            await inject_cursor(self.page)
            self._cursor_injected = True

            # Move cursor to viewport center (instead of default 0,0)
            viewport = self.page.viewport_size or {"width": 1280, "height": 800}
            center_x = viewport["width"] // 2
            center_y = viewport["height"] // 2
            await move_cursor(self.page, center_x, center_y, "AI Agent Ready")

            # Initialize semantic selectors
            self.update_selectors()

            logger.info(f"Action executor setup complete, cursor at ({center_x}, {center_y})")
            return True
        except Exception as e:
            logger.warning(f"Cursor injection failed: {e}")
            return False

    def update_selectors(self, context: Optional[Union[Page, Frame]] = None) -> None:
        """
        Update selector registry with current page/frame context.

        Call after page navigation or frame switches to ensure
        selectors target the correct context.

        Args:
            context: Page or Frame to scope selectors to.
                     Defaults to self.page if not provided.
        """
        target = context or self.page
        self.selectors = OpenEMRSelectors(target)
        logger.debug("Selector registry updated for context: %s", type(target).__name__)

    def get_frame_selectors(self, frame_name: str) -> OpenEMRSelectors:
        """
        Get selectors scoped to a specific frame.

        Args:
            frame_name: Logical frame name ('left_nav', 'main', 'modal')

        Returns:
            OpenEMRSelectors scoped to the specified frame.
        """
        return get_selectors_for_frame(self.page, frame_name)

    def _css_fallback(self, selector_path: str, context=None):
        """Get a CSS fallback locator for a selector path, or None."""
        css = _CSS_FALLBACKS.get(selector_path)
        target = context or self.page
        return target.locator(css) if css else None

    def _find_content_frames(self):
        """Find OpenEMR content iframes (patient forms, SOAP, etc.).

        Returns list of Frame objects that likely contain actionable content.
        """
        skip = ("about:blank", "main_screen.php", "tabs/main.php",
                "help_files/", "logoutinnerframe")
        frames = []
        for f in self.page.frames:
            if f == self.page.main_frame:
                continue
            url = f.url
            if not url or any(s in url for s in skip):
                continue
            frames.append(f)
        return frames

    async def update_elements(self, elements: List[Dict[str, Any]]) -> None:
        """
        Update cached elements list from DOM distiller.

        Should be called after each page navigation or significant change.
        """
        self.elements = elements
        logger.debug(f"Updated element cache: {len(elements)} elements")

    def get_element_by_index(self, index: int) -> Optional[Dict[str, Any]]:
        """
        Get element info by its index.

        Args:
            index: Element index from formatted elements list

        Returns:
            Element dict or None if not found
        """
        for el in self.elements:
            if el.get("index") == index:
                return el
        return None

    async def execute(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute a single action with visual feedback.

        Args:
            action: Action dict from planner with action type and parameters

        Returns:
            Result dict with:
            - status: "ok", "error", "needs_input", or special states
            - Additional fields depending on action type
        """
        action_type = action.get("action")

        # Ensure cursor exists before visual actions (click, type, select)
        if action_type in ("click", "type", "select"):
            await self.ensure_cursor_exists()

        try:
            if action_type == "click":
                return await self._click(
                    action.get("index"),
                    action.get("reason", "")
                )

            elif action_type == "type":
                return await self._type(
                    action.get("index"),
                    action.get("text", ""),
                    action.get("reason", "")
                )

            elif action_type == "select":
                return await self._select(
                    action.get("index"),
                    action.get("value", ""),
                    action.get("reason", "")
                )

            elif action_type == "semantic_click":
                return await self._semantic_click(
                    action.get("selector_path"),
                    action.get("reason", "")
                )

            elif action_type == "semantic_type":
                return await self._semantic_type(
                    action.get("selector_path"),
                    action.get("text", ""),
                    action.get("reason", "")
                )

            elif action_type == "semantic_select":
                return await self._semantic_select(
                    action.get("selector_path"),
                    action.get("value") or action.get("text", ""),
                    action.get("reason", "")
                )

            elif action_type == "scroll":
                return await self._scroll(
                    action.get("direction", "down"),
                    action.get("reason", "")
                )

            elif action_type == "wait":
                seconds = min(action.get("seconds", 1), 10)  # Cap at 10 seconds
                await asyncio.sleep(seconds)
                return {
                    "status": "ok",
                    "waited": seconds,
                    "reason": action.get("reason", "")
                }

            elif action_type == "ask_user":
                # This bubbles up to the UI layer
                return {
                    "status": "needs_input",
                    "question": action.get("question", "Please provide information"),
                    "field": action.get("field", "unknown"),
                    "reason": "Required field data not available"
                }

            elif action_type == "complete":
                return {
                    "status": action.get("status", "success"),
                    "message": action.get("message", "Goal completed"),
                    "done": True,
                    "reason": action.get("reason", "")
                }

            elif action_type == "error":
                return {
                    "status": "error",
                    "message": action.get("message", "Unknown error"),
                    "reason": action.get("reason", "")
                }

            else:
                logger.warning(f"Unknown action type: {action_type}")
                return {
                    "status": "error",
                    "message": f"Unknown action type: {action_type}"
                }

        except PlaywrightTimeout as e:
            logger.error(f"Action timeout: {e}")
            return {
                "status": "error",
                "message": f"Action timed out: {str(e)}",
                "reason": "Element not responding"
            }
        except Exception as e:
            logger.error(f"Action execution error: {e}", exc_info=True)
            return {
                "status": "error",
                "message": str(e),
                "reason": "Execution failed"
            }

    async def _click(self, index: int, reason: str = "") -> Dict[str, Any]:
        """
        Click element with cursor animation.

        Args:
            index: Element index to click
            reason: Why this click is being performed

        Returns:
            Result dict
        """
        el = self.get_element_by_index(index)
        if not el:
            return {
                "status": "error",
                "message": f"Element at index {index} not found",
                "reason": "Element not in current element list"
            }

        name = el.get('name', 'unnamed')[:30]
        logger.info(f"Clicking [{index}] {name} - {reason}")

        # Animate cursor to element center
        if self._cursor_injected:
            await move_cursor(
                self.page,
                el["rect"]["centerX"],
                el["rect"]["centerY"],
                f"Click: {name}"
            )
            await asyncio.sleep(0.3)  # Visible cursor travel

        # Highlight element briefly
        await highlight_element(self.page, el["xpath"])

        # Perform click
        if self._cursor_injected:
            await pulse_cursor(self.page)

        try:
            # Try xpath first (most reliable)
            await self.page.click(
                f"xpath={el['xpath']}",
                timeout=5000
            )
        except PlaywrightTimeout:
            # Fallback: try clicking by coordinates
            await self.page.mouse.click(
                el["rect"]["centerX"],
                el["rect"]["centerY"]
            )

        # Wait for potential navigation/update
        await asyncio.sleep(0.5)

        # Check if page navigated
        new_url = self.page.url

        return {
            "status": "ok",
            "clicked": name,
            "index": index,
            "reason": reason,
            "current_url": new_url
        }

    async def _type(self, index: int, text: str, reason: str = "") -> Dict[str, Any]:
        """
        Type into input element with cursor animation.

        Args:
            index: Element index to type into
            text: Text to type
            reason: Why typing this text

        Returns:
            Result dict
        """
        el = self.get_element_by_index(index)
        if not el:
            return {
                "status": "error",
                "message": f"Element at index {index} not found"
            }

        if not text:
            return {
                "status": "error",
                "message": "No text provided to type"
            }

        name = el.get('name', 'unnamed')[:30]
        logger.info(f"Typing into [{index}] {name}: '{text[:50]}...' - {reason}")

        # Move cursor to element
        if self._cursor_injected:
            await move_cursor(
                self.page,
                el["rect"]["centerX"],
                el["rect"]["centerY"],
                f"Type: {name}"
            )
            await asyncio.sleep(0.2)

        # Get locator
        locator = self.page.locator(f"xpath={el['xpath']}")

        # Click to focus
        if self._cursor_injected:
            await pulse_cursor(self.page)
        await locator.click(timeout=5000)

        # Clear existing content and type new text
        await locator.fill("")
        await asyncio.sleep(0.1)

        # Type with visible delay for demo effect
        await locator.type(text, delay=15)  # 15ms between keys

        return {
            "status": "ok",
            "typed": text[:50] + ("..." if len(text) > 50 else ""),
            "field": name,
            "index": index,
            "reason": reason
        }

    async def _select(self, index: int, value: str, reason: str = "") -> Dict[str, Any]:
        """
        Select option from dropdown.

        Args:
            index: Element index of select/dropdown
            value: Option text to select
            reason: Why selecting this option

        Returns:
            Result dict
        """
        el = self.get_element_by_index(index)
        if not el:
            return {
                "status": "error",
                "message": f"Element at index {index} not found"
            }

        name = el.get('name', 'unnamed')[:30]
        logger.info(f"Selecting '{value}' in [{index}] {name} - {reason}")

        # Move cursor
        if self._cursor_injected:
            await move_cursor(
                self.page,
                el["rect"]["centerX"],
                el["rect"]["centerY"],
                f"Select: {value}"
            )
            await asyncio.sleep(0.2)
            await pulse_cursor(self.page)

        try:
            # Try selecting by visible text (label)
            await self.page.select_option(
                f"xpath={el['xpath']}",
                label=value,
                timeout=5000
            )
        except Exception:
            # Fallback: try by value
            try:
                await self.page.select_option(
                    f"xpath={el['xpath']}",
                    value=value,
                    timeout=5000
                )
            except Exception as e:
                return {
                    "status": "error",
                    "message": f"Could not select '{value}': {str(e)}"
                }

        return {
            "status": "ok",
            "selected": value,
            "field": name,
            "index": index,
            "reason": reason
        }

    async def _scroll(self, direction: str, reason: str = "") -> Dict[str, Any]:
        """
        Scroll page to reveal more elements.

        Args:
            direction: "up" or "down"
            reason: Why scrolling

        Returns:
            Result dict
        """
        logger.info(f"Scrolling {direction} - {reason}")

        delta = -400 if direction == "up" else 400
        await self.page.mouse.wheel(0, delta)
        await asyncio.sleep(0.4)  # Wait for scroll animation

        return {
            "status": "ok",
            "scrolled": direction,
            "reason": reason
        }

    async def _semantic_click(self, selector_path: str, reason: str = "") -> Dict[str, Any]:
        """
        Click element using semantic selector path.

        Tries main page first, then content iframes if the element isn't found.

        Args:
            selector_path: Dot-notation path like "auth.username" or "patient_search.search_button"
            reason: Why this click is being performed

        Returns:
            Result dict
        """
        if not self.selectors:
            return {"status": "error", "message": "Selectors not initialized"}

        try:
            # Parse selector path (e.g., "auth.login_button" -> selectors.auth.login_button)
            parts = selector_path.split(".")
            locator = self.selectors
            for part in parts:
                locator = getattr(locator, part)

            # CSS fallback if semantic locator finds nothing visible
            try:
                if await locator.count() == 0:
                    fallback = self._css_fallback(selector_path)
                    if fallback and await fallback.count() > 0:
                        logger.info("Using CSS fallback for %s", selector_path)
                        locator = fallback
            except Exception:
                pass

            # If still not found, try content frames (OpenEMR iframe architecture)
            try:
                if await locator.count() == 0:
                    for frame in self._find_content_frames():
                        frame_selectors = OpenEMRSelectors(frame)
                        try:
                            frame_loc = frame_selectors
                            for part in parts:
                                frame_loc = getattr(frame_loc, part)
                            if await frame_loc.count() > 0:
                                logger.info("Found %s in content frame: %s",
                                            selector_path, frame.url[:60])
                                locator = frame_loc
                                break
                        except (AttributeError, Exception):
                            continue
                    else:
                        # Also try CSS fallback in frames
                        for frame in self._find_content_frames():
                            fb = self._css_fallback(selector_path, context=frame)
                            if fb and await fb.count() > 0:
                                logger.info("CSS fallback in frame for %s", selector_path)
                                locator = fb
                                break
            except Exception:
                pass

            logger.info(f"Semantic click: {selector_path} - {reason}")

            # Get bounding box for cursor animation
            if self._cursor_injected:
                try:
                    box = await locator.bounding_box()
                    if box:
                        center_x = box["x"] + box["width"] / 2
                        center_y = box["y"] + box["height"] / 2
                        await move_cursor(self.page, int(center_x), int(center_y), f"Click: {selector_path}")
                        await asyncio.sleep(0.3)
                        await pulse_cursor(self.page)
                except Exception:
                    pass  # Cursor animation is non-critical

            await locator.click(timeout=5000)
            await asyncio.sleep(0.5)

            return {
                "status": "ok",
                "clicked": selector_path,
                "reason": reason,
                "current_url": self.page.url
            }

        except AttributeError as e:
            return {"status": "error", "message": f"Invalid selector path: {selector_path}"}
        except Exception as e:
            return {"status": "error", "message": f"Semantic click failed: {str(e)}"}

    async def _semantic_type(self, selector_path: str, text: str, reason: str = "") -> Dict[str, Any]:
        """
        Type text into element using semantic selector path.

        Tries main page first, then content iframes if the element isn't found.

        Args:
            selector_path: Dot-notation path like "auth.username" or "demographics.first_name"
            text: Text to type
            reason: Why typing this text

        Returns:
            Result dict
        """
        if not self.selectors:
            return {"status": "error", "message": "Selectors not initialized"}

        try:
            # Parse selector path
            parts = selector_path.split(".")
            locator = self.selectors
            for part in parts:
                locator = getattr(locator, part)

            # CSS fallback if semantic locator finds nothing visible
            try:
                if await locator.count() == 0:
                    fallback = self._css_fallback(selector_path)
                    if fallback and await fallback.count() > 0:
                        logger.info("Using CSS fallback for %s", selector_path)
                        locator = fallback
            except Exception:
                pass

            # If still not found, try content frames
            try:
                if await locator.count() == 0:
                    for frame in self._find_content_frames():
                        frame_selectors = OpenEMRSelectors(frame)
                        try:
                            frame_loc = frame_selectors
                            for part in parts:
                                frame_loc = getattr(frame_loc, part)
                            if await frame_loc.count() > 0:
                                logger.info("Found %s in content frame: %s",
                                            selector_path, frame.url[:60])
                                locator = frame_loc
                                break
                        except (AttributeError, Exception):
                            continue
                    else:
                        for frame in self._find_content_frames():
                            fb = self._css_fallback(selector_path, context=frame)
                            if fb and await fb.count() > 0:
                                logger.info("CSS fallback in frame for %s", selector_path)
                                locator = fb
                                break
            except Exception:
                pass

            logger.info(f"Semantic type into {selector_path}: '{text[:30]}...' - {reason}")

            # Get bounding box for cursor animation
            if self._cursor_injected:
                try:
                    box = await locator.bounding_box()
                    if box:
                        center_x = box["x"] + box["width"] / 2
                        center_y = box["y"] + box["height"] / 2
                        await move_cursor(self.page, int(center_x), int(center_y), f"Type: {selector_path}")
                        await asyncio.sleep(0.3)
                        await pulse_cursor(self.page)
                except Exception:
                    pass  # Cursor animation is non-critical

            # Click to focus, clear, and type
            await locator.click(timeout=5000)
            await locator.fill("")
            await asyncio.sleep(0.1)
            await locator.type(text, delay=15)  # 15ms between keys for visual effect

            return {
                "status": "ok",
                "typed": text[:50] + ("..." if len(text) > 50 else ""),
                "selector": selector_path,
                "reason": reason
            }

        except AttributeError as e:
            return {"status": "error", "message": f"Invalid selector path: {selector_path}"}
        except Exception as e:
            return {"status": "error", "message": f"Semantic type failed: {str(e)}"}

    async def _semantic_select(self, selector_path: str, value: str, reason: str = "") -> Dict[str, Any]:
        """
        Select an option from a dropdown using semantic selector path.

        Tries main page first, then content iframes if the element isn't found.

        Args:
            selector_path: Dot-notation path like "patient_search.sex"
            value: Option label or value to select
            reason: Why selecting this option

        Returns:
            Result dict
        """
        if not self.selectors:
            return {"status": "error", "message": "Selectors not initialized"}

        try:
            # Parse selector path
            parts = selector_path.split(".")
            locator = self.selectors
            for part in parts:
                locator = getattr(locator, part)

            # CSS fallback if semantic locator finds nothing visible
            try:
                if await locator.count() == 0:
                    fallback = self._css_fallback(selector_path)
                    if fallback and await fallback.count() > 0:
                        logger.info("Using CSS fallback for %s", selector_path)
                        locator = fallback
            except Exception:
                pass

            # If still not found, try content frames
            try:
                if await locator.count() == 0:
                    for frame in self._find_content_frames():
                        frame_selectors = OpenEMRSelectors(frame)
                        try:
                            frame_loc = frame_selectors
                            for part in parts:
                                frame_loc = getattr(frame_loc, part)
                            if await frame_loc.count() > 0:
                                logger.info("Found %s in content frame: %s",
                                            selector_path, frame.url[:60])
                                locator = frame_loc
                                break
                        except (AttributeError, Exception):
                            continue
                    else:
                        for frame in self._find_content_frames():
                            fb = self._css_fallback(selector_path, context=frame)
                            if fb and await fb.count() > 0:
                                logger.info("CSS fallback in frame for %s", selector_path)
                                locator = fb
                                break
            except Exception:
                pass

            logger.info(f"Semantic select on {selector_path}: '{value}' - {reason}")

            # Cursor animation
            if self._cursor_injected:
                try:
                    box = await locator.bounding_box()
                    if box:
                        center_x = box["x"] + box["width"] / 2
                        center_y = box["y"] + box["height"] / 2
                        await move_cursor(self.page, int(center_x), int(center_y), f"Select: {selector_path}")
                        await asyncio.sleep(0.3)
                        await pulse_cursor(self.page)
                except Exception:
                    pass

            # Try selecting by label first, then by value
            try:
                await locator.select_option(label=value, timeout=5000)
            except Exception:
                try:
                    await locator.select_option(value=value, timeout=5000)
                except Exception as e:
                    return {"status": "error", "message": f"Could not select '{value}': {str(e)}"}

            await asyncio.sleep(0.3)

            return {
                "status": "ok",
                "selected": value,
                "selector": selector_path,
                "reason": reason
            }

        except AttributeError:
            return {"status": "error", "message": f"Invalid selector path: {selector_path}"}
        except Exception as e:
            return {"status": "error", "message": f"Semantic select failed: {str(e)}"}

    async def take_screenshot(self) -> bytes:
        """
        Capture current page screenshot.

        Returns:
            PNG image bytes
        """
        try:
            return await self.page.screenshot(type="png")
        except Exception as e:
            logger.error(f"Screenshot failed: {e}")
            return b""

    async def get_page_info(self) -> Dict[str, str]:
        """Get current page URL and title."""
        return {
            "url": self.page.url,
            "title": await self.page.title()
        }

    async def wait_for_navigation(self, timeout: int = 5000) -> bool:
        """
        Wait for page navigation to complete.

        Args:
            timeout: Maximum wait time in milliseconds

        Returns:
            True if navigation completed
        """
        try:
            await self.page.wait_for_load_state("networkidle", timeout=timeout)
            return True
        except PlaywrightTimeout:
            return False

    async def reinject_cursor(self) -> bool:
        """
        Re-inject cursor after page navigation.

        Should be called after significant page changes.
        """
        try:
            await inject_cursor(self.page)
            self._cursor_injected = True
            return True
        except Exception as e:
            logger.warning(f"Cursor re-injection failed: {e}")
            self._cursor_injected = False
            return False

    async def cursor_exists(self) -> bool:
        """
        Check if the cursor element exists in the DOM.

        Returns:
            True if cursor element is present
        """
        try:
            return await self.page.evaluate(CURSOR_CHECK_JS)
        except Exception as e:
            logger.debug(f"Cursor existence check failed: {e}")
            return False

    async def ensure_cursor_exists(self) -> bool:
        """
        Ensure cursor exists, re-injecting if needed.

        Rate-limited to avoid excessive checks.

        Returns:
            True if cursor exists or was successfully re-injected
        """
        # Rate limit checks
        now = time.time()
        if now - self._last_cursor_check < CURSOR_CHECK_INTERVAL_S:
            return self._cursor_injected

        self._last_cursor_check = now

        # Check if cursor exists
        if await self.cursor_exists():
            self._cursor_injected = True
            return True

        # Cursor missing, re-inject with retry
        logger.info("Cursor missing, attempting re-injection")
        return await self.reinject_cursor_with_retry()

    async def reinject_cursor_with_retry(self) -> bool:
        """
        Re-inject cursor with retry logic and verification.

        Waits for page load state and retries injection up to
        CURSOR_RETRY_MAX_ATTEMPTS times.

        Returns:
            True if cursor was successfully re-injected
        """
        for attempt in range(CURSOR_RETRY_MAX_ATTEMPTS):
            try:
                # Wait for page to be ready
                try:
                    await self.page.wait_for_load_state("domcontentloaded", timeout=3000)
                except PlaywrightTimeout:
                    logger.debug("DOM content loaded timeout, proceeding anyway")

                # Inject cursor
                await inject_cursor(self.page)

                # Verify cursor exists after injection
                await asyncio.sleep(CURSOR_RETRY_DELAY_MS / 1000)
                if await self.cursor_exists():
                    self._cursor_injected = True
                    self._last_cursor_check = time.time()

                    # Move cursor to center after successful injection
                    viewport = self.page.viewport_size or {"width": 1280, "height": 800}
                    center_x = viewport["width"] // 2
                    center_y = viewport["height"] // 2
                    try:
                        await move_cursor(self.page, center_x, center_y, "Cursor restored")
                    except Exception:
                        pass  # Non-critical if move fails

                    logger.info(f"Cursor re-injected successfully (attempt {attempt + 1})")
                    return True
                else:
                    logger.warning(f"Cursor injection attempt {attempt + 1} failed verification")

            except Exception as e:
                logger.warning(f"Cursor re-injection attempt {attempt + 1} failed: {e}")

            # Wait before retry
            if attempt < CURSOR_RETRY_MAX_ATTEMPTS - 1:
                await asyncio.sleep(CURSOR_RETRY_DELAY_MS / 1000)

        logger.error(f"Cursor re-injection failed after {CURSOR_RETRY_MAX_ATTEMPTS} attempts")
        self._cursor_injected = False
        return False
