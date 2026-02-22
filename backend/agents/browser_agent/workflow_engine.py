"""
Workflow Engine for OpenEMR Browser Agent.

The engine takes current state and page content to decide the next action.
This replaces LLM-guessing with deterministic, state-based logic.

Core principle: Each state has a handler that examines page content
and returns either:
1. An action to execute (staying in current state)
2. A state transition (moving to new state)
"""

from typing import Dict, Any, Optional, Set, Tuple, Union, List
from dataclasses import dataclass, field
from enum import Enum, auto
import logging

from playwright.async_api import Page, Frame

from .workflow_state import (
    WorkflowState,
    InvalidTransitionError,
    validate_transition,
    is_valid_transition,
)
from .page_state import (
    detect_page_state,
    PageState,
    is_login_page,
    is_dashboard,
    is_patient_search,
    is_search_results_empty,
    is_patient_summary,
    is_soap_editor,
)
from .selectors import OpenEMRSelectors, get_selectors_for_frame

logger = logging.getLogger(__name__)


class ActionType(Enum):
    """Types of actions the engine can decide to take."""

    # Navigation actions
    CLICK = auto()
    TYPE = auto()
    SELECT = auto()

    # State actions
    TRANSITION = auto()    # Move to new state
    WAIT = auto()          # Wait for page load/animation
    REQUEST_INPUT = auto() # Need user input

    # Error actions
    RECOVER = auto()       # Attempt recovery
    FAIL = auto()          # Unrecoverable error


@dataclass
class EngineDecision:
    """
    Result of engine's decide_action method.

    Contains the action to take and any associated data.
    """

    action_type: ActionType
    target_state: Optional[WorkflowState] = None
    selector_path: Optional[str] = None  # e.g., "auth.login_button"
    text: Optional[str] = None           # For TYPE actions
    reason: str = ""                     # Human-readable explanation
    metadata: Optional[Dict[str, Any]] = field(default_factory=dict)

    def __repr__(self) -> str:
        if self.action_type == ActionType.TRANSITION:
            return f"Decision(TRANSITION -> {self.target_state.name}, reason={self.reason})"
        elif self.action_type == ActionType.CLICK:
            return f"Decision(CLICK {self.selector_path}, reason={self.reason})"
        elif self.action_type == ActionType.TYPE:
            return f"Decision(TYPE '{self.text}' into {self.selector_path}, reason={self.reason})"
        else:
            return f"Decision({self.action_type.name}, reason={self.reason})"


class WorkflowEngine:
    """
    State machine engine for OpenEMR browser automation.

    The engine maintains current state and decides actions based on
    page content. It does NOT execute actions - that's the executor's job.

    Usage:
        engine = WorkflowEngine(page)
        decision = await engine.decide_action(page_content)
        # Executor handles the decision
        engine.transition_to(decision.target_state)
    """

    def __init__(self, page: Page):
        """
        Initialize workflow engine.

        Args:
            page: Playwright Page object for page detection
        """
        self._page = page
        self._current_state = WorkflowState.UNKNOWN
        self._previous_state: Optional[WorkflowState] = None
        self._state_history: List[WorkflowState] = []
        self._selectors = OpenEMRSelectors(page)

        # Task context (set by orchestrator)
        self._task_context: Dict[str, Any] = {}

        # Fill tracking: remember which fields the executor already typed/selected
        # so we don't re-check DOM (fragile in iframes) and advance to next field.
        self._filled_fields: Set[str] = set()

        logger.info("WorkflowEngine initialized in UNKNOWN state")

    @property
    def current_state(self) -> WorkflowState:
        """Current workflow state."""
        return self._current_state

    @property
    def previous_state(self) -> Optional[WorkflowState]:
        """Previous workflow state, if any."""
        return self._previous_state

    @property
    def state_history(self) -> List[WorkflowState]:
        """Full state history for debugging."""
        return self._state_history.copy()

    def mark_field_filled(self, selector_path: str) -> None:
        """Mark a field as successfully filled by the executor.

        Called after a semantic_type/semantic_select action succeeds.
        The engine will skip this field on subsequent iterations instead
        of trying to read back its value from the DOM (which fails in iframes).
        """
        self._filled_fields.add(selector_path)
        logger.info("Field marked as filled: %s (total: %d)", selector_path, len(self._filled_fields))

    def reset_filled_fields(self) -> None:
        """Clear fill tracking (e.g. on page navigation to a new form)."""
        if self._filled_fields:
            logger.debug("Clearing %d filled fields", len(self._filled_fields))
            self._filled_fields.clear()

    def is_field_filled(self, selector_path: str) -> bool:
        """Check if a field was already filled by the executor."""
        return selector_path in self._filled_fields

    def set_task_context(self, context: Dict[str, Any]) -> None:
        """
        Set task context (patient name, SOAP content, etc.).

        Args:
            context: Dict with task-specific data like:
                - patient_name: str
                - patient_dob: str
                - soap_content: Dict[str, str]
        """
        self._task_context = context
        logger.debug("Task context updated: %s", list(context.keys()))

    def transition_to(self, new_state: WorkflowState) -> None:
        """
        Transition to a new state.

        Clears fill tracking since the new page has different fields.

        Args:
            new_state: Target state to transition to

        Raises:
            InvalidTransitionError: If transition is not valid
        """
        if self._current_state != WorkflowState.UNKNOWN:
            validate_transition(self._current_state, new_state)

        self._previous_state = self._current_state
        self._state_history.append(self._current_state)
        self._current_state = new_state

        # New page = new form fields. Reset tracking.
        self.reset_filled_fields()

        logger.info(
            "State transition: %s -> %s",
            self._previous_state.name if self._previous_state else "INIT",
            new_state.name
        )

    async def detect_current_state(self) -> WorkflowState:
        """
        Detect current state from page content.

        Uses Phase 1 page detection functions to determine state.

        Returns:
            Detected WorkflowState
        """
        page_state = await detect_page_state(self._page)

        state_mapping = {
            PageState.LOGIN: WorkflowState.LOGIN,
            PageState.DASHBOARD: WorkflowState.DASHBOARD,
            PageState.PATIENT_SEARCH: WorkflowState.PATIENT_SEARCH,
            PageState.CREATE_PATIENT: WorkflowState.PATIENT_CREATE,
            PageState.DUPLICATE_CHECK: WorkflowState.DUPLICATE_CHECK,
            PageState.PATIENT_SUMMARY: WorkflowState.PATIENT_SUMMARY,
            PageState.SOAP_EDITOR: WorkflowState.SOAP_ENTRY,
        }

        detected = state_mapping.get(page_state, WorkflowState.UNKNOWN)
        logger.debug("Detected page state: %s -> workflow state: %s", page_state, detected.name)

        return detected

    async def sync_state_with_page(self) -> WorkflowState:
        """
        Detect page state and update engine state to match.

        Use after navigation or when state may have changed externally.

        Returns:
            The new current state
        """
        detected = await self.detect_current_state()

        if detected != self._current_state:
            # If we can legally transition, do so
            if is_valid_transition(self._current_state, detected):
                self.transition_to(detected)
            else:
                # Force transition (page changed externally)
                logger.warning(
                    "Forced state sync: %s -> %s (invalid but page changed)",
                    self._current_state.name, detected.name
                )
                self._previous_state = self._current_state
                self._state_history.append(self._current_state)
                self._current_state = detected

        return self._current_state

    async def decide_action(
        self,
        page_content: Optional[Dict[str, Any]] = None
    ) -> EngineDecision:
        """
        Decide next action based on current state and page content.

        This is the core decision function. It examines the current state
        and page content to determine what action to take next.

        Args:
            page_content: Optional dict with page analysis (elements, text, etc.)
                         If None, engine will detect state from page.

        Returns:
            EngineDecision with action to take
        """
        # Handlers for each state
        handlers = {
            WorkflowState.UNKNOWN: self._handle_unknown,
            WorkflowState.LOGIN: self._handle_login,
            WorkflowState.DASHBOARD: self._handle_dashboard,
            WorkflowState.PATIENT_SEARCH: self._handle_patient_search,
            WorkflowState.PATIENT_CREATE: self._handle_patient_create,
            WorkflowState.DUPLICATE_CHECK: self._handle_duplicate_check,
            WorkflowState.PATIENT_SUMMARY: self._handle_patient_summary,
            WorkflowState.ENCOUNTER: self._handle_encounter,
            WorkflowState.SOAP_ENTRY: self._handle_soap_entry,
            WorkflowState.WAITING_USER: self._handle_waiting_user,
            WorkflowState.ERROR: self._handle_error,
        }

        handler = handlers.get(self._current_state)
        if not handler:
            return EngineDecision(
                action_type=ActionType.FAIL,
                reason=f"No handler for state: {self._current_state.name}"
            )

        decision = await handler(page_content)
        logger.info("Engine decision: %s", decision)
        return decision

    # === State Handlers ===

    async def _handle_unknown(self, page_content: Optional[Dict]) -> EngineDecision:
        """Handle UNKNOWN state - detect and sync."""
        detected = await self.detect_current_state()
        return EngineDecision(
            action_type=ActionType.TRANSITION,
            target_state=detected,
            reason=f"Detected page state: {detected.name}"
        )

    async def _handle_login(self, page_content: Optional[Dict]) -> EngineDecision:
        """Handle LOGIN state - fill credentials and submit."""
        username = self._task_context.get("username", "admin")
        password = self._task_context.get("password", "pass")

        fill_steps = [
            ("auth.username", username, self._selectors.auth.username, "Fill username"),
            ("auth.password", password, self._selectors.auth.password, "Fill password"),
        ]

        for selector_path, value, locator, reason in fill_steps:
            if self.is_field_filled(selector_path):
                continue
            if await self._check_field_empty(locator):
                return EngineDecision(
                    action_type=ActionType.TYPE,
                    selector_path=selector_path,
                    text=value,
                    reason=reason,
                )
            else:
                self._filled_fields.add(selector_path)

        # Both filled → click login
        return EngineDecision(
            action_type=ActionType.CLICK,
            selector_path="auth.login_button",
            reason="Submit login form",
        )

    async def _handle_dashboard(self, page_content: Optional[Dict]) -> EngineDecision:
        """Handle DASHBOARD state - navigate to patient search.

        OpenEMR uses dropdown menus: clicking 'Patient/Client' only opens
        the dropdown; we need to click 'New/Search' inside it to navigate.
        Strategy: try the sub-link first (visible if dropdown already open),
        then fall back to opening the dropdown.

        IMPORTANT: Navigation menus live on the main page, but self._selectors
        may be re-scoped to a content iframe (e.g. calendar). We always use
        self._page (the main Playwright Page) for navigation selectors here.
        """
        from .selectors import NavigationSelectors
        nav = NavigationSelectors(self._page)  # Always main page, never iframe

        # Try clicking "New/Search" directly (sub-menu link)
        try:
            new_search = nav.new_search_menu
            if await new_search.count() > 0 and await new_search.first.is_visible():
                return EngineDecision(
                    action_type=ActionType.CLICK,
                    selector_path="navigation.new_search_menu",
                    reason="Click New/Search to open patient search"
                )
        except Exception as e:
            logger.debug("Dashboard: New/Search not visible yet: %s", e)

        # Dropdown not open — click Patient to open it
        return EngineDecision(
            action_type=ActionType.CLICK,
            selector_path="navigation.patient_menu",
            reason="Open Patient dropdown menu"
        )

    def _resolve_patient_field(self, field_key: str) -> str:
        """Resolve a patient field from task_context, then user_responses fallback.

        Args:
            field_key: Key like 'patient_name', 'patient_dob', 'patient_sex'

        Returns:
            The resolved value, or empty string if not found anywhere.
        """
        val = self._task_context.get(field_key, "")
        if val:
            return val
        user_responses = self._task_context.get("user_responses", {})
        return user_responses.get(field_key, "")

    async def _check_field_empty(self, locator, timeout: int = 1500) -> bool:
        """Check if a form field is empty, returning True if empty or unreadable.

        Uses count() first to avoid exceptions on missing elements.
        Falls back to True (assume empty) if anything goes wrong — the executor
        will handle actually finding the element via its own fallback chain.
        """
        try:
            if await locator.count() == 0:
                return True  # Can't find it — treat as empty
            value = await locator.input_value(timeout=timeout)
            return not value
        except Exception:
            return True  # Assume empty on any error

    async def _handle_patient_search(self, page_content: Optional[Dict]) -> EngineDecision:
        """Handle PATIENT_SEARCH state on OpenEMR's combined search+create page.

        Uses fill tracking to remember what was already typed. This eliminates
        infinite loops caused by DOM readback failures in iframes.

        Flow: resolve data → gate missing fields → fill sequentially → click Create.
        """
        patient_name = self._resolve_patient_field("patient_name")
        patient_dob = self._resolve_patient_field("patient_dob")
        patient_sex = self._resolve_patient_field("patient_sex")

        # Parse first/last name — also check explicit fname/lname overrides
        parts = patient_name.strip().split() if patient_name else []
        fname = self._resolve_patient_field("fname") or (parts[0] if parts else "")
        lname = self._resolve_patient_field("lname") or (parts[-1] if len(parts) > 1 else "")

        # --- Fill-then-Submit Gate ---
        required_fields = [
            ("fname", fname, "Patient First Name"),
            ("lname", lname, "Patient Last Name"),
            ("patient_dob", patient_dob, "Date of Birth (YYYY-MM-DD)"),
        ]
        for field_key, value, label in required_fields:
            if not value:
                logger.warning("Patient search: missing required field '%s', requesting user input", label)
                return EngineDecision(
                    action_type=ActionType.REQUEST_INPUT,
                    reason=f"Missing required field: {label}. Please provide it.",
                    metadata={"missing_field": field_key, "label": label},
                )

        # --- Sequential field fill using fill tracking ---
        # Each field is skipped if already marked as filled by the executor.
        # Only falls back to DOM readback if fill tracking says "not yet filled".
        fill_steps = [
            ("patient_search.fname", fname, ActionType.TYPE,
             self._selectors.patient_search.fname, f"Fill first name: {fname}"),
            ("patient_search.lname", lname, ActionType.TYPE,
             self._selectors.patient_search.lname, f"Fill last name: {lname}"),
            ("patient_search.dob", patient_dob, ActionType.TYPE,
             self._selectors.patient_search.dob, f"Fill date of birth: {patient_dob}"),
        ]

        for selector_path, value, action_type, locator, reason in fill_steps:
            if not value:
                continue
            # Skip if executor already confirmed this field was filled
            if self.is_field_filled(selector_path):
                continue
            # Double-check via DOM only if locator is available and fast
            if not await self._check_field_empty(locator):
                # Field has a value in DOM — mark it and move on
                self._filled_fields.add(selector_path)
                continue
            return EngineDecision(
                action_type=action_type,
                selector_path=selector_path,
                text=value,
                reason=reason,
            )

        # Sex (optional SELECT, same pattern)
        if patient_sex and not self.is_field_filled("patient_search.sex"):
            if await self._check_field_empty(self._selectors.patient_search.sex):
                return EngineDecision(
                    action_type=ActionType.SELECT,
                    selector_path="patient_search.sex",
                    text=patient_sex,
                    reason=f"Select sex: {patient_sex}",
                )
            else:
                self._filled_fields.add("patient_search.sex")

        # All fields filled — click "Create New Patient"
        logger.info("All demographics filled, clicking Create New Patient")
        return EngineDecision(
            action_type=ActionType.CLICK,
            selector_path="patient_search.create_new_button",
            reason="Create new patient with filled demographics",
        )

    async def _handle_duplicate_check(self, page_content: Optional[Dict]) -> EngineDecision:
        """Handle DUPLICATE_CHECK state — confirm or cancel patient creation.

        The new_search_popup.php shows any matching patients and offers
        "Confirm Create New Patient" or "Cancel" buttons. We always confirm
        since the workflow explicitly wants to create this patient.
        """
        logger.info("Duplicate check popup: clicking Confirm Create New Patient")
        return EngineDecision(
            action_type=ActionType.CLICK,
            selector_path="patient_search.confirm_create_button",
            reason="Confirm create new patient (no duplicates or intentional)"
        )

    async def _handle_patient_create(self, page_content: Optional[Dict]) -> EngineDecision:
        """Handle PATIENT_CREATE state - fill demographics form.

        Uses same fill-tracking pattern as _handle_patient_search.
        """
        patient_name = self._resolve_patient_field("patient_name")
        patient_dob = self._resolve_patient_field("patient_dob")
        patient_sex = self._resolve_patient_field("patient_sex")

        if not patient_name:
            clinical_note = self._task_context.get("clinical_note", {})
            patient_name = clinical_note.get("patient_info", {}).get("name", "")

        parts = patient_name.strip().split() if patient_name else []
        fname = self._resolve_patient_field("fname") or (parts[0] if parts else "")
        lname = self._resolve_patient_field("lname") or (parts[-1] if len(parts) > 1 else "")

        # --- Fill-then-Submit Gate ---
        required_fields = [
            ("fname", fname, "Patient First Name"),
            ("lname", lname, "Patient Last Name"),
            ("patient_dob", patient_dob, "Date of Birth (YYYY-MM-DD)"),
        ]
        for field_key, value, label in required_fields:
            if not value:
                logger.warning("Patient create: missing required field '%s', requesting user input", label)
                return EngineDecision(
                    action_type=ActionType.REQUEST_INPUT,
                    reason=f"Missing required field: {label}. Please provide it.",
                    metadata={"missing_field": field_key, "label": label},
                )

        # --- Sequential field fill with tracking ---
        fill_steps = [
            ("demographics.first_name", fname, ActionType.TYPE,
             self._selectors.demographics.first_name, f"Fill first name: {fname}"),
            ("demographics.last_name", lname, ActionType.TYPE,
             self._selectors.demographics.last_name, f"Fill last name: {lname}"),
            ("demographics.date_of_birth", patient_dob, ActionType.TYPE,
             self._selectors.demographics.date_of_birth, f"Fill date of birth: {patient_dob}"),
        ]

        for selector_path, value, action_type, locator, reason in fill_steps:
            if not value:
                continue
            if self.is_field_filled(selector_path):
                continue
            if not await self._check_field_empty(locator):
                self._filled_fields.add(selector_path)
                continue
            return EngineDecision(
                action_type=action_type,
                selector_path=selector_path,
                text=value,
                reason=reason,
            )

        # Sex (optional)
        if patient_sex and not self.is_field_filled("demographics.sex"):
            if await self._check_field_empty(self._selectors.demographics.sex):
                return EngineDecision(
                    action_type=ActionType.SELECT,
                    selector_path="demographics.sex",
                    text=patient_sex,
                    reason=f"Select sex: {patient_sex}",
                )
            else:
                self._filled_fields.add("demographics.sex")

        # All filled — save
        return EngineDecision(
            action_type=ActionType.CLICK,
            selector_path="demographics.save_button",
            reason="Save patient demographics",
        )

    async def _handle_patient_summary(self, page_content: Optional[Dict]) -> EngineDecision:
        """Handle PATIENT_SUMMARY state - navigate to encounters."""
        return EngineDecision(
            action_type=ActionType.CLICK,
            selector_path="clinical.encounter_link",
            reason="Navigate to encounter section"
        )

    async def _handle_encounter(self, page_content: Optional[Dict]) -> EngineDecision:
        """Handle ENCOUNTER state - create/select encounter, open SOAP."""
        # Try clicking the Clinical/SOAP note link to open the editor
        return EngineDecision(
            action_type=ActionType.CLICK,
            selector_path="clinical.encounter_link",
            reason="Click encounter/clinical link to open SOAP editor"
        )

    async def _handle_soap_entry(self, page_content: Optional[Dict]) -> EngineDecision:
        """Handle SOAP_ENTRY state - fill SOAP fields."""
        soap_content = self._task_context.get("soap_content", {})

        if not soap_content:
            return EngineDecision(
                action_type=ActionType.REQUEST_INPUT,
                reason="No SOAP content provided",
                metadata={"missing_fields": ["soap_content"]}
            )

        # Fill each SOAP section (with fill tracking)
        sections = [
            ("chief_complaint", "clinical.chief_complaint"),
            ("subjective", "clinical.subjective"),
            ("objective", "clinical.objective"),
            ("assessment", "clinical.assessment"),
            ("plan", "clinical.plan"),
        ]

        for field_name, selector_path in sections:
            content = soap_content.get(field_name, "")
            if not content:
                continue
            if self.is_field_filled(selector_path):
                continue
            # Resolve locator from selector path
            try:
                locator = self._selectors
                for part in selector_path.split("."):
                    locator = getattr(locator, part)
            except AttributeError:
                continue
            if await self._check_field_empty(locator):
                return EngineDecision(
                    action_type=ActionType.TYPE,
                    selector_path=selector_path,
                    text=content,
                    reason=f"Fill {field_name}",
                )
            else:
                self._filled_fields.add(selector_path)

        # All fields filled - save
        return EngineDecision(
            action_type=ActionType.CLICK,
            selector_path="clinical.save_button",
            reason="Save SOAP note"
        )

    async def _handle_waiting_user(self, page_content: Optional[Dict]) -> EngineDecision:
        """Handle WAITING_USER state - cannot proceed without input."""
        return EngineDecision(
            action_type=ActionType.REQUEST_INPUT,
            reason="Waiting for user input"
        )

    async def _handle_error(self, page_content: Optional[Dict]) -> EngineDecision:
        """Handle ERROR state - attempt recovery."""
        return EngineDecision(
            action_type=ActionType.RECOVER,
            reason="Attempting recovery from error state"
        )

    def get_locator_for_path(self, selector_path: str):
        """
        Resolve a dot-notation selector path to a Playwright Locator.

        Args:
            selector_path: e.g. "auth.username", "patient_search.search_button"

        Returns:
            Playwright Locator for the selector path
        """
        parts = selector_path.split(".")
        obj = self._selectors
        for part in parts:
            obj = getattr(obj, part)
        return obj

    def update_selectors(self, context: Union[Page, Frame]) -> None:
        """
        Update selectors with new page/frame context.

        Args:
            context: New Page or Frame to scope selectors to
        """
        self._selectors = OpenEMRSelectors(context)
        logger.debug("Engine selectors updated for: %s", type(context).__name__)
