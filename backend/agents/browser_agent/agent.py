"""
Main Browser Automation Agent.

Orchestrates the sense-plan-act loop for OpenEMR navigation.
Uses DOM/Accessibility tree analysis instead of vision models for
accurate, fast, and VRAM-efficient browser automation.
"""

import asyncio
import logging
from playwright.async_api import async_playwright, Browser, BrowserContext, Page
from typing import Optional, Callable, Dict, List, Any, AsyncGenerator
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from playwright_config import BROWSER_CONFIG, VIEWPORT_CONFIG
from model_manager import manager as model_manager
from .dom_distiller import (
    extract_interactive_elements,
    format_elements_for_llm,
    inject_cursor,
    compute_page_hash
)
from .planner import plan_next_action, create_workflow_goals, estimate_goal_complexity
from .strategy_planner import StrategyPlanner
from .navigator import Navigator
from .action_executor import ActionExecutor
from .openemr_schema import extract_note_for_field, get_missing_required_fields
from .frame_map import FrameMap
from .page_state import detect_page_state, PageState, is_login_page
from .selectors import OpenEMRSelectors, get_selectors_for_frame
from .flows import PatientFlow, MissingFieldsError, SOAPFlow
from .recovery import RecoveryManager, RecoveryAction, StuckStateError, check_and_recover
from .workflow_state import WorkflowState
from .workflow_engine import WorkflowEngine
from .user_requests import UserInputHandler
from .core import (
    AgentLoop,
    PlaywrightStateObserver,
    StateVerifier,
    create_agent,
)
from .core.deterministic_planner import DeterministicPlanner
from .core.deterministic_navigator import DeterministicNavigator
from .core.playwright_executor import PlaywrightActionExecutor

logger = logging.getLogger(__name__)


class BrowserAgent:
    """
    Autonomous browser agent for OpenEMR navigation.

    Implements sense-plan-act loop:
    1. SENSE: Extract page state using DOM/accessibility tree
    2. PLAN: Decide next action using LLM planner
    3. ACT: Execute action with visual feedback

    Key features:
    - No vision models required (works within 4GB VRAM)
    - Visual cursor feedback for transparency
    - Asks user when required data is missing
    - Robust error handling and recovery
    """

    def __init__(
        self,
        openemr_url: str = "http://localhost/openemr",
        on_status: Optional[Callable[[Dict], None]] = None,
        on_screenshot: Optional[Callable[[bytes], None]] = None,
        planner_model: str = "qwen2.5:3b",
        llm_provider: str = "ollama",
        use_two_agent_pattern: bool = True
    ):
        """
        Initialize browser agent.

        Args:
            openemr_url: Base URL of OpenEMR installation
            on_status: Callback for status updates
            on_screenshot: Callback for screenshot updates
            planner_model: Model name for action planning
            llm_provider: LLM provider ("ollama" or "gemini")
            use_two_agent_pattern: Use StrategyPlanner + Navigator (recommended)
        """
        self.openemr_url = openemr_url.rstrip('/')
        self.on_status = on_status or (lambda x: None)
        self.on_screenshot = on_screenshot
        self.planner_model = planner_model
        self.llm_provider = llm_provider
        self.use_two_agent_pattern = use_two_agent_pattern

        self._playwright = None
        self.browser: Optional[Browser] = None
        self.context: Optional[BrowserContext] = None
        self.page: Optional[Page] = None
        self.executor: Optional[ActionExecutor] = None
        self.frame_map: Optional[FrameMap] = None
        self.selectors: Optional[OpenEMRSelectors] = None
        self.patient_flow: Optional[PatientFlow] = None
        self.soap_flow: Optional[SOAPFlow] = None
        self.recovery: Optional[RecoveryManager] = None
        self.user_handler: Optional[UserInputHandler] = None
        self._task_context: Dict[str, Any] = {}
        self._websocket_send: Optional[Callable[[Dict], Any]] = None

        # Two-agent pattern: StrategyPlanner (high-level) + Navigator (low-level)
        self.strategy_planner = StrategyPlanner(model=planner_model)
        self.navigator = Navigator(model=planner_model, llm_provider=llm_provider)

        logger.info(f"BrowserAgent initialized with LLM: {llm_provider}:{planner_model}")

        self.history: List[Dict[str, Any]] = []
        self.user_responses: Dict[str, str] = {}
        self._running = False
        self._last_url = ""

    async def start(self) -> bool:
        """
        Launch browser and navigate to OpenEMR.

        Returns:
            True if successful
        """
        self._emit_status("starting", "Launching browser...")

        try:
            self._playwright = await async_playwright().start()

            # Launch visible browser
            self.browser = await self._playwright.chromium.launch(
                headless=BROWSER_CONFIG.get("headless", False),
                slow_mo=BROWSER_CONFIG.get("slow_mo", 50),
                args=BROWSER_CONFIG.get("args", [])
            )

            # Create context with viewport
            self.context = await self.browser.new_context(
                viewport=VIEWPORT_CONFIG,
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            )

            # Create page
            self.page = await self.context.new_page()
            self.frame_map = FrameMap(self.page)
            self.executor = ActionExecutor(self.page)
            self.selectors = OpenEMRSelectors(self.page)
            logger.info("Selector registry initialized")

            # Initialize user input handler
            self.user_handler = UserInputHandler()

            # Set send callback to route messages through WebSocket
            async def send_to_frontend(msg: Dict):
                if self._websocket_send:
                    await self._websocket_send(msg)

            self.user_handler.set_send_callback(send_to_frontend)
            logger.info("User input handler initialized")

            self.patient_flow = PatientFlow(
                self.page,
                self._task_context,
                user_handler=self.user_handler,
                frame_map=self.frame_map
            )
            logger.info("Patient flow initialized")
            self.soap_flow = SOAPFlow(self.page, self._task_context)
            logger.info("SOAP flow initialized")
            self.recovery = RecoveryManager(
                self.page,
                screenshot_dir="/tmp/openemr_recovery",
                max_selector_failures=3,
                default_timeout=60.0
            )
            logger.info("Recovery manager initialized")

            # Navigate to OpenEMR
            self._emit_status("navigating", f"Opening {self.openemr_url}")
            await self.page.goto(self.openemr_url, wait_until="domcontentloaded", timeout=30000)

            # Inject cursor overlay
            await self.executor.setup()

            self._last_url = self.page.url
            self._running = True
            self._emit_status("ready", "Browser ready")

            # Register Ollama model with ModelManager so it can be unloaded when needed
            model_manager.set_ollama_model(self.planner_model)

            logger.info(f"Browser started, navigated to {self.page.url}")
            return True

        except Exception as e:
            logger.error(f"Failed to start browser: {e}", exc_info=True)
            self._emit_status("error", f"Failed to start: {str(e)}")
            await self.stop()
            return False

    def get_frame_selectors(self, frame_name: str) -> Optional[OpenEMRSelectors]:
        """
        Get selectors scoped to a specific frame.

        Args:
            frame_name: Logical frame name ('left_nav', 'main', 'modal')

        Returns:
            OpenEMRSelectors scoped to frame, or None if page not available
        """
        if not self.page:
            return None
        return get_selectors_for_frame(self.page, frame_name)

    def update_task_context(self, context: Dict[str, Any]) -> None:
        """
        Update task context for all flow components.

        Args:
            context: Task data (patient_name, patient_dob, soap_content, etc.)
        """
        self._task_context = context
        if self.patient_flow:
            self.patient_flow.update_context(context)
        if self.soap_flow:
            self.soap_flow.update_context(context)
        logger.debug("Task context updated: %s", list(context.keys()))

    def set_websocket_send(self, send_func: Callable[[Dict], Any]) -> None:
        """
        Set the WebSocket send function for user input requests.

        Args:
            send_func: Async function to send messages to frontend
        """
        self._websocket_send = send_func

    async def handle_websocket_message(self, message: Dict) -> None:
        """
        Handle incoming WebSocket message.

        Routes messages to appropriate handlers:
        - "response": User response to missing fields request
        - "stop": Cancel all pending requests and stop agent

        Args:
            message: WebSocket message dict with "type" field
        """
        msg_type = message.get("type", "")

        if msg_type == "response":
            # User response to missing fields request
            if self.user_handler:
                self.user_handler.handle_response(message)
        elif msg_type == "stop":
            # Cancel all pending user requests
            if self.user_handler:
                self.user_handler.cancel_all()
            await self.stop()

    async def stop(self) -> None:
        """Clean up browser resources."""
        self._running = False

        # Cancel pending user input requests
        if self.user_handler:
            self.user_handler.cancel_all()

        if self.browser:
            try:
                await self.browser.close()
            except Exception as e:
                logger.warning(f"Error closing browser: {e}")

        if self._playwright:
            try:
                await self._playwright.stop()
            except Exception as e:
                logger.warning(f"Error stopping playwright: {e}")

        self.browser = None
        self.context = None
        self.page = None
        self.executor = None
        self.frame_map = None
        self.selectors = None
        self.patient_flow = None
        self.soap_flow = None
        self.recovery = None
        self.user_handler = None
        self._playwright = None

        logger.info("Browser agent stopped")

    async def inject_clinical_note(
        self,
        clinical_note: Dict[str, Any],
        patient_id: Optional[str] = None,
        credentials: Optional[Dict[str, str]] = None
    ) -> AsyncGenerator[Dict[str, Any], Optional[str]]:
        """
        Main workflow: Navigate OpenEMR and inject clinical note.

        This is an async generator that:
        - Yields status updates and questions
        - Receives user responses via send()

        Args:
            clinical_note: Structured clinical note from MedGemma
            patient_id: Optional patient ID/MRN to search for
            credentials: Optional login credentials {"username": "", "password": ""}

        Yields:
            Status updates and questions for user input
        """
        if not self.page:
            started = await self.start()
            if not started:
                yield {"type": "error", "message": "Failed to start browser"}
                return

        # Use two-agent pattern if enabled (recommended)
        if self.use_two_agent_pattern:
            async for result in self._run_two_agent_workflow(clinical_note, patient_id, credentials):
                # Handle question responses
                if result.get("type") == "question":
                    user_response = yield result
                    if user_response:
                        self.user_responses[result.get("field", "unknown")] = user_response
                        clinical_note = self._merge_user_response(
                            clinical_note, result.get("field", "unknown"), user_response
                        )
                else:
                    yield result
        else:
            # Legacy single-agent pattern
            async for result in self._run_single_agent_workflow(clinical_note, patient_id, credentials):
                if result.get("type") == "question":
                    user_response = yield result
                    if user_response:
                        self.user_responses[result.get("field", "unknown")] = user_response
                        clinical_note = self._merge_user_response(
                            clinical_note, result.get("field", "unknown"), user_response
                        )
                else:
                    yield result

    async def _run_two_agent_workflow(
        self,
        clinical_note: Dict[str, Any],
        patient_id: Optional[str] = None,
        credentials: Optional[Dict[str, str]] = None
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Deterministic-first workflow using AgentLoop.

        Known pages (LOGIN, DASHBOARD, PATIENT_SEARCH, etc.) are handled
        instantly via DeterministicPlanner + DeterministicNavigator with
        zero LLM calls. Only UNKNOWN pages fall back to LLM.
        """
        logger.info("=== Starting Deterministic-First Workflow (AgentLoop) ===")
        yield {"type": "status", "phase": "workflow_start", "message": "Starting deterministic workflow"}

        # Build task context — extract patient demographics from clinical note
        patient_info = clinical_note.get("patient_info", {})
        patient_name = (
            patient_info.get("name", "")
            or patient_info.get("patient_name", "")
            or patient_info.get("full_name", "")
        )
        patient_dob = (
            patient_info.get("date_of_birth", "")
            or patient_info.get("dob", "")
            or patient_info.get("DOB", "")
        )
        patient_sex = (
            patient_info.get("sex", "")
            or patient_info.get("gender", "")
        )

        task_context: Dict[str, Any] = {
            "clinical_note": clinical_note,
            "credentials": credentials,
            "patient_name": patient_name,
            "patient_dob": patient_dob,
            "patient_sex": patient_sex,
            "username": (credentials or {}).get("username", "admin"),
            "password": (credentials or {}).get("password", "pass"),
            "soap_content": {
                "chief_complaint": clinical_note.get("patient_info", {}).get("chief_complaint", ""),
                "subjective": self._format_section(clinical_note.get("subjective", {})),
                "objective": self._format_section(clinical_note.get("objective", {})),
                "assessment": self._format_section(clinical_note.get("assessment", {})),
                "plan": self._format_section(clinical_note.get("plan", {})),
            },
            "user_responses": self.user_responses,
        }
        self._task_context = task_context

        # Update flow components
        if self.patient_flow:
            self.patient_flow.update_context(task_context)
        if self.soap_flow:
            self.soap_flow.update_context(task_context)

        # Build task description string for AgentLoop
        patient_name = task_context["patient_name"] or "patient"
        task_description = (
            f"Log in to OpenEMR, find or create {patient_name}, "
            f"open an encounter, and fill SOAP note with clinical data."
        )

        # --- Create deterministic components ---
        workflow_engine = WorkflowEngine(self.page)
        workflow_engine.set_task_context(task_context)

        # Planner: deterministic for known pages, LLM fallback for unknown
        self.strategy_planner.reset()
        det_planner = DeterministicPlanner(
            llm_fallback=self.strategy_planner,
            task_context=task_context,
        )

        # Navigator: deterministic for known pages, LLM fallback for unknown
        self.navigator.reset()
        det_navigator = DeterministicNavigator(
            engine=workflow_engine,
            llm_fallback=self.navigator,
            task_context=task_context,
        )

        # Executor: adapter wrapping existing ActionExecutor
        pw_executor = PlaywrightActionExecutor(self.executor)

        # Observer & Verifier: existing implementations
        observer = PlaywrightStateObserver()
        verifier = StateVerifier()

        # --- Create and run AgentLoop ---
        loop = AgentLoop(
            planner=det_planner,
            navigator=det_navigator,
            verifier=verifier,
            executor=pw_executor,
            observer=observer,
            max_iterations=50,
            max_consecutive_failures=8,
            action_delay=0.5,
        )

        # Track the last navigate action so we can mark fields as filled
        # when the executor confirms success.
        _last_nav_action: Dict[str, Any] = {}

        try:
            async for event in loop.run(task_description, self.page):
                if not self._running:
                    loop.stop()
                    yield {"type": "stopped", "message": "Agent stopped by user"}
                    return

                etype = event.get("type")

                # --- After observe: sync engine selectors with content frame ---
                if etype == "observe":
                    content_frame = observer.last_content_frame
                    if content_frame:
                        workflow_engine.update_selectors(content_frame)
                    else:
                        workflow_engine.update_selectors(self.page)

                # --- Track navigate actions for fill tracking ---
                if etype == "navigate":
                    _last_nav_action = event.get("action", {})

                # --- After successful execute: mark field as filled ---
                if etype == "execute":
                    result = event.get("result", {})
                    action_type = _last_nav_action.get("type", "")
                    selector = _last_nav_action.get("selector", "")
                    if (result.get("status") == "ok"
                            and action_type in ("semantic_type", "semantic_select")
                            and selector):
                        workflow_engine.mark_field_filled(selector)

                # --- Question events: yield to inject_clinical_note for user input ---
                if etype == "question":
                    yield {
                        "type": "question",
                        "field": event.get("field", "unknown"),
                        "question": event.get("question", "Please provide information"),
                        "label": event.get("label", ""),
                    }
                    self._sync_user_responses_to_context(task_context, workflow_engine)
                    det_planner.set_task_context(task_context)
                    det_navigator.set_task_context(task_context)
                    continue

                # Translate AgentLoop events to frontend WebSocket format
                translated = self._translate_loop_event(event)
                if translated is not None:
                    yield translated

                    if etype == "observe":
                        await self._refresh_on_navigation(event)

                    if etype == "milestone" and self.on_screenshot:
                        screenshot = await self.executor.take_screenshot()
                        if screenshot:
                            self.on_screenshot(screenshot)

        except Exception as exc:
            logger.error("AgentLoop error: %s", exc, exc_info=True)
            yield {
                "type": "error",
                "message": f"Workflow error: {str(exc)}",
            }

    def _translate_loop_event(self, event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Translate an AgentLoop event to the frontend WebSocket format."""
        etype = event.get("type")

        if etype == "observe":
            state = event.get("state", {})
            return {
                "type": "status",
                "phase": "sensing",
                "message": f"Analyzing: {state.get('title', '')}",
                "page_type": state.get("page_type", "unknown"),
                "iteration": event.get("iteration"),
            }

        if etype == "plan":
            sub_goal = event.get("sub_goal", {})
            return {
                "type": "status",
                "phase": "goal_start",
                "goal": sub_goal.get("description", ""),
                "priority": sub_goal.get("priority", "medium"),
                "iteration": event.get("iteration"),
            }

        if etype == "navigate":
            action = event.get("action", {})
            return {
                "type": "action",
                "phase": "acting",
                "action": action.get("type", ""),
                "reason": action.get("reason", ""),
                "iteration": event.get("iteration"),
            }

        if etype == "execute":
            return {
                "type": "status",
                "phase": "executing",
                "action_type": event.get("action_type", ""),
                "result": event.get("result", {}),
                "iteration": event.get("iteration"),
            }

        if etype == "verify":
            verification = event.get("verification", {})
            return {
                "type": "status",
                "phase": "verifying",
                "success": verification.get("success", False),
                "summary": verification.get("summary", ""),
                "iteration": event.get("iteration"),
            }

        if etype == "milestone":
            return {
                "type": "status",
                "phase": "goal_complete",
                "goal": event.get("sub_goal", ""),
                "changes": event.get("changes", []),
                "iteration": event.get("iteration"),
            }

        if etype == "complete":
            return {
                "type": "complete",
                "status": "success",
                "message": "Clinical note injection workflow completed",
                "reason": event.get("reason", ""),
                "total_actions": len(self.history),
            }

        if etype == "error":
            return {
                "type": "error",
                "message": event.get("message", "Unknown error"),
                "phase": event.get("phase", ""),
                "iteration": event.get("iteration"),
            }

        if etype == "stopped":
            return {
                "type": "stopped",
                "message": event.get("reason", "Stopped"),
            }

        if etype == "paused":
            return {
                "type": "status",
                "phase": "paused",
                "message": "Agent paused",
            }

        # Pass through unknown events
        return event

    async def _refresh_on_navigation(self, event: Dict[str, Any]) -> None:
        """Refresh selectors and cursor after URL changes."""
        state = event.get("state", {})
        current_url = state.get("url", "")
        if current_url and current_url != self._last_url:
            self._last_url = current_url
            if self.frame_map:
                self.frame_map.invalidate_cache()
            if self.selectors:
                self.selectors = OpenEMRSelectors(self.page)
            if self.executor:
                self.executor.update_selectors(self.page)
            if self.patient_flow:
                self.patient_flow.update_selectors(self.page)
            if self.soap_flow:
                self.soap_flow.update_selectors(self.page)
            try:
                await self.executor.reinject_cursor_with_retry()
            except Exception:
                pass

    @staticmethod
    def _format_section(section: Any) -> str:
        """Format a clinical note section dict/list/str into a string."""
        if isinstance(section, str):
            return section
        if isinstance(section, list):
            return "; ".join(str(item) for item in section)
        if isinstance(section, dict):
            parts = []
            for key, value in section.items():
                if isinstance(value, list):
                    parts.append(f"{key}: {', '.join(str(v) for v in value)}")
                elif isinstance(value, dict):
                    parts.append(f"{key}: {', '.join(f'{k}={v}' for k, v in value.items())}")
                else:
                    parts.append(f"{key}: {value}")
            return "; ".join(parts)
        return str(section) if section else ""

    async def _run_single_agent_workflow(
        self,
        clinical_note: Dict[str, Any],
        patient_id: Optional[str] = None,
        credentials: Optional[Dict[str, str]] = None
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Legacy single-agent workflow (original implementation)."""
        # Reset recovery manager
        if self.recovery:
            self.recovery.reset()

        # Check for missing required fields
        missing_fields = get_missing_required_fields(clinical_note)
        for field in missing_fields:
            logger.info(f"Missing required field: {field}")

        # Create workflow goals
        needs_login = credentials is not None
        goals = create_workflow_goals(
            clinical_note,
            patient_id=patient_id,
            needs_login=needs_login,
            needs_new_encounter=True
        )

        logger.info(f"Starting single-agent workflow with {len(goals)} goals")
        _last_page_state = None  # For recovery state tracking

        try:
          for goal_idx, goal in enumerate(goals):
            if not self._running:
                logger.info("Agent stopped by user request")
                yield {"type": "stopped", "message": "Agent stopped by user"}
                return

            progress = f"{goal_idx + 1}/{len(goals)}"
            logger.info(f"=== Starting Goal {progress}: {goal} ===")
            self._emit_status("working", goal, progress=progress)
            yield {"type": "status", "phase": "goal_start", "goal": goal, "progress": progress}

            # Execute goal with sense-plan-act loop
            max_iterations = estimate_goal_complexity(goal) * 3 + 10
            completed = False

            for iteration in range(max_iterations):
                if not self._running:
                    break

                # Check for page navigation (URL change)
                current_url = self.page.url
                if current_url != self._last_url:
                    logger.info(f"Page navigated: {current_url}")
                    self._last_url = current_url
                    # Invalidate frame cache and refresh selectors on navigation
                    if self.frame_map:
                        self.frame_map.invalidate_cache()
                    if self.selectors:
                        self.selectors = OpenEMRSelectors(self.page)
                    if self.executor:
                        self.executor.update_selectors(self.page)
                    if self.patient_flow:
                        self.patient_flow.update_selectors(self.page)
                    if self.soap_flow:
                        self.soap_flow.update_selectors(self.page)
                    # Wait for page stability before re-injecting cursor
                    try:
                        await self.page.wait_for_load_state("domcontentloaded", timeout=5000)
                    except Exception:
                        await asyncio.sleep(0.5)  # Fallback wait
                    await self.executor.reinject_cursor_with_retry()
                    await asyncio.sleep(0.3)

                # Periodic cursor verification (every 3rd iteration)
                if iteration % 3 == 0:
                    await self.executor.ensure_cursor_exists()

                # SENSE
                elements = await extract_interactive_elements(self.page)
                await self.executor.update_elements(elements)
                elements_text = format_elements_for_llm(elements)
                page_title = await self.page.title()

                # Track state changes for recovery manager
                current_page_state = await detect_page_state(self.page)
                if current_page_state != _last_page_state:
                    _last_page_state = current_page_state
                    if self.recovery:
                        try:
                            workflow_state = WorkflowState(current_page_state)
                            self.recovery.enter_state(workflow_state)
                            logger.debug("Recovery: entered state %s", current_page_state)
                        except ValueError:
                            # Page state doesn't map to WorkflowState - use UNKNOWN
                            self.recovery.enter_state(WorkflowState.UNKNOWN)

                if iteration == 0:
                    yield {
                        "type": "status",
                        "phase": "sensing",
                        "message": f"Analyzing page: {page_title}",
                        "element_count": len(elements),
                        "goal": goal
                    }

                # PLAN
                action = await plan_next_action(
                    page_url=current_url,
                    page_title=page_title,
                    elements_text=elements_text,
                    clinical_note=clinical_note,
                    goal=goal,
                    history=self.history,
                    user_responses=self.user_responses,
                    model=self.planner_model
                )

                action_desc = action.get("reason", action.get("action", "unknown"))
                logger.info(f"[Goal {goal_idx+1}][Iter {iteration}] {action.get('action')}: {action_desc}")

                yield {
                    "type": "action",
                    "phase": "acting",
                    "action": action.get("action"),
                    "reason": action_desc,
                    "index": action.get("index"),
                    "goal": goal,
                    "iteration": iteration
                }

                # ACT — check recovery before executing
                if self.recovery:
                    selector_key = f"{action.get('action', 'unknown')}:{action.get('index', '')}"
                    try:
                        workflow_state = WorkflowState(current_page_state)
                    except ValueError:
                        workflow_state = WorkflowState.UNKNOWN
                    recovery_action = self.recovery.check_before_action(workflow_state, selector_key)
                    if recovery_action == RecoveryAction.HARD_STOP:
                        raise await self.recovery.create_stuck_error()
                    elif recovery_action != RecoveryAction.CONTINUE:
                        # Graduated recovery: back/refresh/re-login
                        await check_and_recover(self.recovery, workflow_state, selector_key, self.page)

                prev_url = self.page.url
                result = await self.executor.execute(action)
                logger.info(f"[Goal {goal_idx+1}][Iter {iteration}] Result: {result.get('status')}")

                # Record action outcome and page change for recovery tracking
                if self.recovery:
                    action_ok = result.get("status") != "error"
                    self.recovery.record_action(selector_key, workflow_state, success=action_ok, error=result.get("message") if not action_ok else None)
                    page_changed = self.page.url != prev_url
                    self.recovery.record_page_change(page_changed)

                self.history.append({
                    "action": action.get("action"),
                    "details": action,
                    "result": result.get("status"),
                    "goal": goal,
                    "iteration": iteration
                })

                # Handle results
                if result.get("status") == "needs_input":
                    question = result.get("question", "Please provide information")
                    field = result.get("field", "unknown")
                    self._emit_status("waiting_for_user", question, field=field)
                    yield {
                        "type": "question",
                        "question": question,
                        "field": field
                    }

                elif result.get("done"):
                    completed = True
                    logger.info(f"Goal completed: {goal}")
                    break

                elif result.get("status") == "error":
                    logger.warning(f"Action error: {result.get('message')}")

                await asyncio.sleep(0.3)

                if self.on_screenshot:
                    screenshot = await self.executor.take_screenshot()
                    if screenshot:
                        self.on_screenshot(screenshot)

            if not completed:
                logger.warning(f"Goal may be incomplete: {goal}")
                yield {
                    "type": "warning",
                    "message": f"Goal may not be fully complete: {goal}",
                    "goal": goal
                }

          yield {
              "type": "complete",
              "status": "success",
              "message": "Clinical note injection workflow completed",
              "goals_attempted": len(goals),
              "total_actions": len(self.history)
          }

        except StuckStateError as e:
            logger.error("Agent stuck: %s", e)
            await self._send_stuck_error(e)
            yield {
                "type": "error",
                "message": f"Agent stuck in loop: {str(e)}",
                "state": e.state.value if e.state else "UNKNOWN",
                "screenshot": e.screenshot_path,
                "duration": e.duration_seconds,
            }
            return

    async def _get_page_summary(self) -> Dict[str, str]:
        """Get a summary of current page state for strategy planner."""
        if not self.page:
            return {"url": "", "title": "", "visible_summary": "No page loaded", "current_frame": "unknown", "page_state": "UNKNOWN"}

        url = self.page.url
        title = await self.page.title()

        # Get current frame context
        current_frame = "unknown"
        if self.frame_map:
            current_frame = await self.frame_map.get_current_frame()

        # Get detected page state
        page_state = await detect_page_state(self.page)

        # Get a brief summary of visible elements
        elements = await extract_interactive_elements(self.page)
        element_types = {}
        for el in elements[:20]:  # Sample first 20
            role = el.get("role", el.get("tag", "unknown"))
            element_types[role] = element_types.get(role, 0) + 1

        visible_summary = f"{len(elements)} elements: " + ", ".join(
            f"{count} {role}s" for role, count in list(element_types.items())[:5]
        )

        return {
            "url": url,
            "title": title,
            "visible_summary": visible_summary,
            "current_frame": current_frame,
            "page_state": page_state,
        }

    async def _execute_with_recovery(
        self,
        action_func,
        selector: str,
        state: WorkflowState
    ) -> bool:
        """
        Execute action with recovery checking.

        Args:
            action_func: Async function to execute
            selector: Selector being used
            state: Current workflow state

        Returns:
            True if action succeeded

        Raises:
            StuckStateError: If unrecoverable loop detected
        """
        if self.recovery:
            # Check before action
            should_continue = await check_and_recover(
                self.recovery, state, selector, self.page
            )
            if not should_continue:
                return False

        try:
            result = await action_func()

            # Record success
            if self.recovery:
                self.recovery.record_action(selector, state, success=True)

            return result

        except Exception as e:
            # Record failure
            if self.recovery:
                self.recovery.record_action(
                    selector, state, success=False, error=str(e)
                )

            # Re-check after failure
            if self.recovery:
                from .recovery import RecoveryAction
                action = self.recovery.check_before_action(state, selector)
                if action == RecoveryAction.HARD_STOP:
                    raise await self.recovery.create_stuck_error()

            raise

    async def _send_stuck_error(self, error: StuckStateError) -> None:
        """
        Send stuck error details to frontend.

        Args:
            error: StuckStateError with diagnostic info
        """
        error_dict = error.to_dict()
        self._emit_status(
            "stuck_error",
            str(error),
            state=error_dict.get("state"),
            screenshot=error_dict.get("screenshot"),
            action_history=error_dict.get("action_history"),
            duration=error_dict.get("duration_seconds"),
        )

    def _merge_user_response(
        self,
        note: Dict[str, Any],
        field: str,
        value: str
    ) -> Dict[str, Any]:
        """
        Merge user-provided value into clinical note.

        Args:
            note: Clinical note to update
            field: Field name
            value: User-provided value

        Returns:
            Updated clinical note
        """
        # Field mapping for common user-provided fields
        field_paths = {
            "patient_name": [("patient_info", "name")],
            "fname": [("patient_info", "fname")],
            "lname": [("patient_info", "lname")],
            "dob": [("patient_info", "date_of_birth")],
            "date_of_birth": [("patient_info", "date_of_birth")],
            "allergies": [("flags",)],  # Append to flags list
            "chief_complaint": [("patient_info", "chief_complaint")],
            "mrn": [("patient_info", "mrn")],
            "patient_id": [("patient_info", "mrn")],
        }

        if field in field_paths:
            for path in field_paths[field]:
                if len(path) == 2:
                    section, key = path
                    if section not in note:
                        note[section] = {}
                    note[section][key] = value
                elif len(path) == 1:
                    section = path[0]
                    if section not in note:
                        note[section] = []
                    if isinstance(note[section], list):
                        note[section].append(f"User reported: {value}")

        return note

    def _sync_user_responses_to_context(
        self,
        task_context: Dict[str, Any],
        workflow_engine: WorkflowEngine,
    ) -> None:
        """Push user_responses into task_context and workflow engine.

        Called after the user answers a question so the next loop iteration
        can use the new data.  Merges user_responses keys into the top-level
        task_context fields that _handle_patient_search reads.
        """
        task_context["user_responses"] = self.user_responses

        # Merge specific user response keys into the fields the engine reads
        field_map = {
            "patient_name": "patient_name",
            "patient_dob": "patient_dob",
            "patient_sex": "patient_sex",
            "fname": "fname",
            "lname": "lname",
        }
        for resp_key, ctx_key in field_map.items():
            if resp_key in self.user_responses and not task_context.get(ctx_key):
                task_context[ctx_key] = self.user_responses[resp_key]

        # If both fname and lname are now known, rebuild patient_name
        fname = task_context.get("fname", "")
        lname = task_context.get("lname", "")
        if fname and lname and not task_context.get("patient_name"):
            task_context["patient_name"] = f"{fname} {lname}"

        workflow_engine.set_task_context(task_context)
        logger.info(
            "Synced user responses to task context: %s",
            list(self.user_responses.keys()),
        )

    def _emit_status(
        self,
        phase: str,
        message: str,
        **kwargs
    ) -> None:
        """Emit status update via callback."""
        status = {
            "phase": phase,
            "message": message,
            **kwargs
        }
        self.on_status(status)
        logger.debug(f"Status: {phase} - {message}")

    async def get_screenshot(self) -> bytes:
        """
        Get current page screenshot.

        Returns:
            PNG image bytes
        """
        if self.executor:
            return await self.executor.take_screenshot()
        return b""

    async def get_page_state(self) -> Dict[str, Any]:
        """
        Get current page state for debugging.

        Returns:
            Dict with URL, title, and element count
        """
        if not self.page:
            return {"error": "Browser not started"}

        elements = await extract_interactive_elements(self.page)

        return {
            "url": self.page.url,
            "title": await self.page.title(),
            "element_count": len(elements),
            "history_length": len(self.history),
            "user_responses": list(self.user_responses.keys())
        }

    def get_history(self) -> List[Dict[str, Any]]:
        """Get action history."""
        return self.history.copy()

    def clear_history(self) -> None:
        """Clear action history."""
        self.history.clear()
        self.user_responses.clear()


async def test_agent():
    """Test the browser agent with a sample workflow."""
    logging.basicConfig(level=logging.INFO)

    # Sample clinical note
    sample_note = {
        "patient_info": {
            "chief_complaint": "Persistent headache for 3 days",
            "history_present_illness": "Patient reports throbbing headache, 7/10 severity, worse in the morning"
        },
        "subjective": {
            "symptoms": ["headache", "photophobia", "nausea"],
            "duration": "3 days",
            "severity": "7/10"
        },
        "objective": {
            "vitals": {
                "bp": "128/82",
                "hr": "76",
                "temp": "98.6"
            },
            "physical_exam": "Alert, oriented. PERRLA. No meningismus."
        },
        "assessment": {
            "primary_diagnosis": "Tension-type headache, likely migraine without aura",
            "differential": ["Migraine", "Tension headache", "Medication overuse headache"]
        },
        "plan": {
            "medications": ["Ibuprofen 400mg PRN"],
            "follow_up": "Return if symptoms worsen or persist > 1 week",
            "patient_education": "Avoid triggers, maintain hydration, regular sleep"
        },
        "flags": ["No red flags identified"]
    }

    agent = BrowserAgent(
        openemr_url="http://localhost/openemr",
        on_status=lambda s: print(f"[STATUS] {s.get('phase')}: {s.get('message')}")
    )

    try:
        # Start and run test
        gen = agent.inject_clinical_note(
            sample_note,
            credentials={"username": "admin", "password": "pass"}
        )

        async for result in gen:
            print(f"[RESULT] {result}")
            if result.get("type") == "question":
                # In a real scenario, would get user input
                user_answer = "Test Patient"
                await gen.asend(user_answer)

    finally:
        await agent.stop()


if __name__ == "__main__":
    asyncio.run(test_agent())
