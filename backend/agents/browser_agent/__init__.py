"""
Browser Automation Agent Package.

This agent navigates OpenEMR using DOM/Accessibility tree analysis,
not vision models. This approach is faster, more accurate, and fits
within our 4GB VRAM constraint.

Key Components:
- dom_distiller: Extracts interactive elements using accessibility APIs
- planner: LLM-based action planning using small local models
- strategy_planner: High-level goal planning (two-agent pattern)
- navigator: Low-level action decisions (two-agent pattern)
- action_executor: Executes browser actions with visual feedback
- agent: Main orchestrator for the sense-plan-act loop
- openemr_schema: Field mappings for OpenEMR forms
"""

from .agent import BrowserAgent
from .dom_distiller import extract_interactive_elements, format_elements_for_llm
from .action_executor import ActionExecutor
from .planner import plan_next_action
from .strategy_planner import StrategyPlanner
from .navigator import Navigator
from .openemr_schema import OPENEMR_FIELD_MAPPINGS, match_field_label
from .frame_map import FrameMap, is_frame_ready, wait_for_frame
from .page_state import (
    PageState,
    is_login_page,
    is_dashboard,
    is_patient_search,
    is_search_results_empty,
    is_create_patient_form,
    is_patient_summary,
    is_soap_editor,
    detect_page_state,
)
from .selectors import (
    OpenEMRSelectors,
    get_selectors_for_frame,
    AuthSelectors,
    NavigationSelectors,
    PatientSearchSelectors,
    DemographicsSelectors,
    ClinicalSelectors,
)
from .workflow_state import (
    WorkflowState,
    InvalidTransitionError,
    VALID_TRANSITIONS,
    is_valid_transition,
    validate_transition,
)
from .workflow_engine import (
    WorkflowEngine,
    EngineDecision,
    ActionType,
)
from .flows import PatientFlow, MissingFieldsError, SOAPFlow, SOAPNoteData
from .recovery import (
    RecoveryManager,
    RecoveryAction,
    StuckStateError,
    check_and_recover,
)
from .user_requests import (
    MissingInformation,
    UserResponse,
    UserInputHandler,
    UserRequestType,
)

__all__ = [
    "BrowserAgent",
    "ActionExecutor",
    "StrategyPlanner",
    "Navigator",
    "extract_interactive_elements",
    "format_elements_for_llm",
    "plan_next_action",
    "OPENEMR_FIELD_MAPPINGS",
    "match_field_label",
    # Frame Map
    "FrameMap",
    "is_frame_ready",
    "wait_for_frame",
    # Page State
    "PageState",
    "is_login_page",
    "is_dashboard",
    "is_patient_search",
    "is_search_results_empty",
    "is_create_patient_form",
    "is_patient_summary",
    "is_soap_editor",
    "detect_page_state",
    # Semantic Selectors (Phase 2)
    "OpenEMRSelectors",
    "get_selectors_for_frame",
    "AuthSelectors",
    "NavigationSelectors",
    "PatientSearchSelectors",
    "DemographicsSelectors",
    "ClinicalSelectors",
    # Workflow State Machine (Phase 3)
    "WorkflowState",
    "InvalidTransitionError",
    "VALID_TRANSITIONS",
    "is_valid_transition",
    "validate_transition",
    "WorkflowEngine",
    "EngineDecision",
    "ActionType",
    # Patient Flow (Phase 4)
    "PatientFlow",
    "MissingFieldsError",
    # SOAP Flow (Phase 5)
    "SOAPFlow",
    "SOAPNoteData",
    # Recovery (Phase 6)
    "RecoveryManager",
    "RecoveryAction",
    "StuckStateError",
    "check_and_recover",
    # User Interaction (Phase 7)
    "MissingInformation",
    "UserResponse",
    "UserInputHandler",
    "UserRequestType",
]
