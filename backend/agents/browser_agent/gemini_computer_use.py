"""
Gemini Computer Use Agent for OpenEMR.

Uses Google's Gemini 2.5 Computer Use model which can:
1. See screenshots (multimodal vision)
2. Return coordinate-based actions (click, type, scroll)
3. Understand UI visually without DOM parsing

This is a completely different paradigm from DOM-based navigation.
The model "sees" the screen and decides where to click/type.

Requirements:
    pip install google-genai playwright
    playwright install chromium

Setup:
    export GOOGLE_API_KEY="your-api-key"

Usage:
    agent = GeminiComputerUseAgent()
    await agent.run_task(
        "Login to OpenEMR with admin/pass, then create a new patient named John Doe"
    )
"""

import asyncio
import base64
import json
import logging
import os
from typing import Dict, Any, Optional, List, Callable
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

# Screen dimensions for coordinate normalization
# Gemini uses a 1000x1000 normalized grid
NORMALIZED_SIZE = 1000
DEFAULT_SCREEN_WIDTH = 1440
DEFAULT_SCREEN_HEIGHT = 900


class ActionType(Enum):
    """Actions that Gemini Computer Use can request."""
    CLICK = "click_at"
    TYPE = "type_text_at"
    HOVER = "hover_at"
    SCROLL_DOCUMENT = "scroll_document"
    SCROLL_AT = "scroll_at"
    KEY_COMBINATION = "key_combination"
    NAVIGATE = "navigate"
    GO_BACK = "go_back"
    GO_FORWARD = "go_forward"
    WAIT = "wait_5_seconds"
    DRAG_DROP = "drag_and_drop"
    DONE = "done"


@dataclass
class ComputerAction:
    """Parsed action from Gemini response."""
    action_type: str
    x: Optional[int] = None  # Normalized 0-1000
    y: Optional[int] = None  # Normalized 0-1000
    text: Optional[str] = None
    keys: Optional[List[str]] = None
    url: Optional[str] = None
    direction: Optional[str] = None  # up/down/left/right
    amount: Optional[int] = None  # scroll amount
    reason: Optional[str] = None


class GeminiComputerUseAgent:
    """
    Agent that uses Gemini Computer Use to automate browser tasks.

    Unlike DOM-based agents, this one:
    - Sends screenshots to Gemini
    - Receives coordinate-based actions
    - Executes actions via Playwright mouse/keyboard
    - No DOM parsing or element indices needed

    The model ID is: gemini-2.5-computer-use-preview-10-2025
    """

    MODEL_ID = "gemini-2.5-computer-use-preview-10-2025"

    def __init__(
        self,
        api_key: Optional[str] = None,
        screen_width: int = DEFAULT_SCREEN_WIDTH,
        screen_height: int = DEFAULT_SCREEN_HEIGHT,
        on_status: Optional[Callable[[Dict], None]] = None,
        on_screenshot: Optional[Callable[[bytes], None]] = None,
        max_steps: int = 50
    ):
        """
        Initialize the Gemini Computer Use agent.

        Args:
            api_key: Google API key (or set GOOGLE_API_KEY env var)
            screen_width: Browser viewport width
            screen_height: Browser viewport height
            on_status: Callback for status updates
            on_screenshot: Callback for screenshot updates
            max_steps: Maximum actions before stopping (prevents infinite loops)
        """
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Google API key required. Set GOOGLE_API_KEY environment variable."
            )

        self.screen_width = screen_width
        self.screen_height = screen_height
        self.on_status = on_status or (lambda x: None)
        self.on_screenshot = on_screenshot
        self.max_steps = max_steps

        self._client = None
        self._playwright = None
        self.browser = None
        self.context = None
        self.page = None
        self._running = False
        self._chat = None

    def _get_client(self):
        """Get or create the Gemini client."""
        if self._client is None:
            try:
                from google import genai
                from google.genai import types
                self._genai = genai
                self._types = types
                self._client = genai.Client(api_key=self.api_key)
                logger.info(f"Gemini client initialized for model: {self.MODEL_ID}")
            except ImportError:
                raise ImportError(
                    "google-genai package required for Gemini Computer Use. "
                    "Install with: pip install google-genai"
                )
        return self._client

    async def start_browser(self, url: str = "http://localhost/openemr") -> bool:
        """
        Launch browser and navigate to URL.

        Args:
            url: Starting URL

        Returns:
            True if successful
        """
        try:
            from playwright.async_api import async_playwright

            self._playwright = await async_playwright().start()
            self.browser = await self._playwright.chromium.launch(
                headless=False,
                slow_mo=50
            )
            self.context = await self.browser.new_context(
                viewport={"width": self.screen_width, "height": self.screen_height}
            )
            self.page = await self.context.new_page()
            await self.page.goto(url, wait_until="domcontentloaded", timeout=30000)

            self._running = True
            logger.info(f"Browser started, navigated to {url}")
            self._emit_status("ready", f"Browser ready at {url}")
            return True

        except Exception as e:
            logger.error(f"Failed to start browser: {e}", exc_info=True)
            self._emit_status("error", f"Failed to start browser: {e}")
            return False

    async def stop(self):
        """Clean up resources."""
        self._running = False
        if self.browser:
            await self.browser.close()
        if self._playwright:
            await self._playwright.stop()
        self.browser = None
        self.context = None
        self.page = None
        self._playwright = None
        self._chat = None
        logger.info("Gemini Computer Use agent stopped")

    async def take_screenshot(self) -> bytes:
        """Capture current page screenshot."""
        if not self.page:
            return b""
        return await self.page.screenshot(type="png")

    def _normalize_to_screen(self, x: int, y: int) -> tuple[int, int]:
        """
        Convert Gemini's normalized coordinates (0-1000) to screen pixels.

        Gemini uses a 1000x1000 grid regardless of actual screen size.
        """
        screen_x = int((x / NORMALIZED_SIZE) * self.screen_width)
        screen_y = int((y / NORMALIZED_SIZE) * self.screen_height)
        return screen_x, screen_y

    async def _execute_action(self, action: ComputerAction) -> Dict[str, Any]:
        """
        Execute a single action from Gemini.

        Args:
            action: Parsed action to execute

        Returns:
            Result dict with status
        """
        try:
            action_type = action.action_type.lower()

            if action_type == "click_at":
                x, y = self._normalize_to_screen(action.x, action.y)
                logger.info(f"Click at ({x}, {y}) [normalized: {action.x}, {action.y}]")
                await self.page.mouse.click(x, y)
                await asyncio.sleep(0.3)
                return {"status": "ok", "action": "click", "x": x, "y": y}

            elif action_type == "type_text_at":
                if action.x is not None and action.y is not None:
                    x, y = self._normalize_to_screen(action.x, action.y)
                    await self.page.mouse.click(x, y)
                    await asyncio.sleep(0.1)
                await self.page.keyboard.type(action.text or "", delay=50)
                logger.info(f"Typed: {action.text[:50] if action.text else ''}...")
                return {"status": "ok", "action": "type", "text": action.text}

            elif action_type == "hover_at":
                x, y = self._normalize_to_screen(action.x, action.y)
                await self.page.mouse.move(x, y)
                return {"status": "ok", "action": "hover", "x": x, "y": y}

            elif action_type == "scroll_document":
                direction = action.direction or "down"
                amount = action.amount or 300
                if direction == "down":
                    await self.page.evaluate(f"window.scrollBy(0, {amount})")
                elif direction == "up":
                    await self.page.evaluate(f"window.scrollBy(0, -{amount})")
                logger.info(f"Scrolled {direction} by {amount}px")
                return {"status": "ok", "action": "scroll", "direction": direction}

            elif action_type == "scroll_at":
                x, y = self._normalize_to_screen(action.x, action.y)
                direction = action.direction or "down"
                delta = 100 if direction == "down" else -100
                await self.page.mouse.wheel(0, delta)
                return {"status": "ok", "action": "scroll_at", "x": x, "y": y}

            elif action_type == "key_combination":
                keys = action.keys or []
                for key in keys:
                    await self.page.keyboard.press(key)
                logger.info(f"Pressed keys: {keys}")
                return {"status": "ok", "action": "keys", "keys": keys}

            elif action_type == "navigate":
                url = action.url or ""
                await self.page.goto(url, wait_until="domcontentloaded", timeout=30000)
                logger.info(f"Navigated to: {url}")
                return {"status": "ok", "action": "navigate", "url": url}

            elif action_type == "go_back":
                await self.page.go_back(timeout=10000)
                return {"status": "ok", "action": "go_back"}

            elif action_type == "go_forward":
                await self.page.go_forward(timeout=10000)
                return {"status": "ok", "action": "go_forward"}

            elif action_type == "wait_5_seconds":
                await asyncio.sleep(5)
                return {"status": "ok", "action": "wait"}

            elif action_type == "done":
                logger.info("Task marked complete by model")
                return {"status": "done", "action": "done", "reason": action.reason}

            else:
                logger.warning(f"Unknown action type: {action_type}")
                return {"status": "error", "message": f"Unknown action: {action_type}"}

        except Exception as e:
            logger.error(f"Action execution failed: {e}", exc_info=True)
            return {"status": "error", "message": str(e)}

    def _parse_tool_call(self, tool_call) -> Optional[ComputerAction]:
        """Parse a tool call from Gemini response into ComputerAction."""
        try:
            # Tool call has function_call with name and args
            func_call = tool_call.function_call
            name = func_call.name
            args = dict(func_call.args) if func_call.args else {}

            logger.debug(f"Tool call: {name} with args: {args}")

            return ComputerAction(
                action_type=name,
                x=args.get("x"),
                y=args.get("y"),
                text=args.get("text"),
                keys=args.get("keys"),
                url=args.get("url"),
                direction=args.get("direction"),
                amount=args.get("amount"),
                reason=args.get("reason")
            )
        except Exception as e:
            logger.error(f"Failed to parse tool call: {e}")
            return None

    async def run_task(
        self,
        task: str,
        clinical_note: Optional[Dict[str, Any]] = None,
        credentials: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """
        Run a task using Gemini Computer Use.

        This is the main entry point. The agent will:
        1. Take a screenshot
        2. Send to Gemini with the task
        3. Execute the returned action
        4. Repeat until done or max_steps reached

        Args:
            task: Natural language task description
            clinical_note: Optional clinical note data to include in context
            credentials: Optional login credentials {"username": "...", "password": "..."}

        Returns:
            Result dict with success status and details
        """
        if not self.page:
            return {"success": False, "error": "Browser not started. Call start_browser() first."}

        client = self._get_client()
        types = self._types

        # Build the task prompt
        task_prompt = self._build_task_prompt(task, clinical_note, credentials)

        # Configure computer use tool
        config = types.GenerateContentConfig(
            tools=[types.Tool(
                computer_use=types.ComputerUse(
                    environment=types.Environment.ENVIRONMENT_BROWSER
                )
            )]
        )

        # Initial content with task
        contents = [
            types.Content(
                role="user",
                parts=[types.Part(text=task_prompt)]
            )
        ]

        step = 0
        last_screenshot = None

        while self._running and step < self.max_steps:
            step += 1
            logger.info(f"=== Step {step}/{self.max_steps} ===")

            # Take screenshot
            screenshot_bytes = await self.take_screenshot()
            if self.on_screenshot:
                self.on_screenshot(screenshot_bytes)

            # Build function response with screenshot
            # After first step, we send screenshot as function response
            if step > 1 and last_screenshot:
                # Add function response with new screenshot
                function_response = types.Content(
                    role="function",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                name="computer_action_result",
                                response={
                                    "url": self.page.url,
                                    "status": "ok"
                                }
                            )
                        ),
                        types.Part(
                            inline_data=types.Blob(
                                mime_type="image/png",
                                data=screenshot_bytes
                            )
                        )
                    ]
                )
                contents.append(function_response)
            else:
                # First step: include screenshot with initial request
                contents[0] = types.Content(
                    role="user",
                    parts=[
                        types.Part(text=task_prompt),
                        types.Part(
                            inline_data=types.Blob(
                                mime_type="image/png",
                                data=screenshot_bytes
                            )
                        )
                    ]
                )

            self._emit_status("thinking", f"Step {step}: Analyzing screenshot...")

            try:
                # Call Gemini
                response = client.models.generate_content(
                    model=self.MODEL_ID,
                    contents=contents,
                    config=config
                )

                # Check for tool calls in response
                if not response.candidates:
                    logger.warning("No response candidates")
                    continue

                candidate = response.candidates[0]

                # Look for function calls (actions)
                action_found = False
                for part in candidate.content.parts:
                    if hasattr(part, 'function_call') and part.function_call:
                        action = self._parse_tool_call(part)
                        if action:
                            action_found = True

                            # Check if done
                            if action.action_type.lower() == "done":
                                self._emit_status("complete", f"Task complete: {action.reason}")
                                return {
                                    "success": True,
                                    "steps": step,
                                    "message": action.reason or "Task completed"
                                }

                            # Execute action
                            self._emit_status("acting", f"Step {step}: {action.action_type}")
                            result = await self._execute_action(action)

                            # Add model's response to contents
                            contents.append(candidate.content)

                            # Wait for page to settle
                            await asyncio.sleep(0.5)
                            try:
                                await self.page.wait_for_load_state("networkidle", timeout=5000)
                            except:
                                pass

                            break  # Process one action at a time

                    elif hasattr(part, 'text') and part.text:
                        # Model is explaining something
                        logger.info(f"Model says: {part.text[:200]}...")

                if not action_found:
                    # No action returned, might be done or stuck
                    logger.warning("No action in response")
                    # Ask model to continue or confirm done
                    contents.append(types.Content(
                        role="user",
                        parts=[types.Part(text="Please continue with the next action, or say 'done' if the task is complete.")]
                    ))

                last_screenshot = screenshot_bytes

            except Exception as e:
                logger.error(f"Gemini API error: {e}", exc_info=True)
                self._emit_status("error", f"API error: {e}")
                await asyncio.sleep(2)  # Back off

        # Max steps reached
        self._emit_status("warning", f"Max steps ({self.max_steps}) reached")
        return {
            "success": False,
            "steps": step,
            "message": f"Task incomplete after {step} steps"
        }

    def _build_task_prompt(
        self,
        task: str,
        clinical_note: Optional[Dict[str, Any]],
        credentials: Optional[Dict[str, str]]
    ) -> str:
        """Build the initial task prompt for Gemini."""
        parts = [
            "You are an AI assistant automating EHR (Electronic Health Record) tasks in OpenEMR.",
            "",
            "TASK:",
            task,
            "",
        ]

        if credentials:
            parts.extend([
                "LOGIN CREDENTIALS:",
                f"  Username: {credentials.get('username', '')}",
                f"  Password: {credentials.get('password', '')}",
                ""
            ])

        if clinical_note:
            parts.extend([
                "CLINICAL DATA TO ENTER:",
                json.dumps(clinical_note, indent=2),
                ""
            ])

        parts.extend([
            "INSTRUCTIONS:",
            "1. Analyze the screenshot to understand the current state",
            "2. Return ONE action at a time (click, type, scroll, etc.)",
            "3. After each action, I'll send a new screenshot",
            "4. When the task is complete, return a 'done' action",
            "",
            "TIPS:",
            "- For text fields, click on them first, then type",
            "- If a button or link isn't visible, scroll to find it",
            "- Look for visual confirmation (success messages, page changes)",
            "- If stuck, try scrolling or clicking elsewhere",
            "",
            "Begin by analyzing the screenshot and taking the first action."
        ])

        return "\n".join(parts)

    def _emit_status(self, phase: str, message: str, **kwargs):
        """Emit status update."""
        status = {"phase": phase, "message": message, **kwargs}
        self.on_status(status)
        logger.info(f"[{phase}] {message}")


async def test_gemini_computer_use():
    """Test the Gemini Computer Use agent."""
    logging.basicConfig(level=logging.INFO)

    agent = GeminiComputerUseAgent(
        on_status=lambda s: print(f"[STATUS] {s.get('phase')}: {s.get('message')}")
    )

    try:
        # Start browser
        success = await agent.start_browser("http://localhost/openemr")
        if not success:
            print("Failed to start browser")
            return

        # Run a simple task
        result = await agent.run_task(
            task="Login to OpenEMR using the credentials provided",
            credentials={"username": "admin", "password": "pass"}
        )

        print(f"\nResult: {result}")

    finally:
        await agent.stop()


if __name__ == "__main__":
    asyncio.run(test_gemini_computer_use())
