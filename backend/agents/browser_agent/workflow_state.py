"""
Workflow State Machine for OpenEMR Browser Agent.

This module defines the discrete states the agent can be in and
the valid transitions between them. Replaces LLM-guessing with
explicit state tracking.
"""

from enum import Enum, auto
from typing import Dict, Set, Optional
import logging

logger = logging.getLogger(__name__)


class WorkflowState(Enum):
    """
    Discrete states for the OpenEMR browser agent.

    Each state represents a specific context where the agent
    knows exactly what page it's on and what actions are valid.
    """

    # Authentication
    LOGIN = auto()
    """Agent is on the login page, needs to authenticate."""

    # Main navigation
    DASHBOARD = auto()
    """Agent is on the main dashboard after successful login."""

    # Patient workflow
    PATIENT_SEARCH = auto()
    """Agent is on patient search page, can search or create."""

    PATIENT_CREATE = auto()
    """Agent is filling out new patient demographics form."""

    PATIENT_SUMMARY = auto()
    """Agent has selected a patient, viewing their summary."""

    # Clinical workflow
    ENCOUNTER = auto()
    """Agent is in encounter section, can create/select encounters."""

    SOAP_ENTRY = auto()
    """Agent is in SOAP note editor, can fill clinical notes."""

    DUPLICATE_CHECK = auto()
    """Agent sees duplicate-check popup after Create New Patient."""

    # Special states
    WAITING_USER = auto()
    """Agent needs user input (missing data, confirmation)."""

    ERROR = auto()
    """Agent encountered an unrecoverable error."""

    UNKNOWN = auto()
    """Agent cannot determine current state (needs recovery)."""


class InvalidTransitionError(Exception):
    """Raised when attempting an invalid state transition."""

    def __init__(self, current: WorkflowState, target: WorkflowState, reason: str = ""):
        self.current = current
        self.target = target
        self.reason = reason
        msg = f"Invalid transition: {current.name} -> {target.name}"
        if reason:
            msg += f" ({reason})"
        super().__init__(msg)


# Valid state transitions
# Key: current state, Value: set of valid target states
VALID_TRANSITIONS: Dict[WorkflowState, Set[WorkflowState]] = {
    WorkflowState.LOGIN: {
        WorkflowState.DASHBOARD,  # Successful login
        WorkflowState.ERROR,      # Login failed
    },
    WorkflowState.DASHBOARD: {
        WorkflowState.PATIENT_SEARCH,  # Navigate to patient search
        WorkflowState.LOGIN,           # Session expired
        WorkflowState.ERROR,
    },
    WorkflowState.PATIENT_SEARCH: {
        WorkflowState.PATIENT_CREATE,   # No results, create new
        WorkflowState.PATIENT_SUMMARY,  # Selected existing patient
        WorkflowState.DUPLICATE_CHECK,  # Create clicked, duplicate popup appeared
        WorkflowState.DASHBOARD,        # Back to dashboard
        WorkflowState.WAITING_USER,     # Need user input for search
        WorkflowState.ERROR,
    },
    WorkflowState.PATIENT_CREATE: {
        WorkflowState.PATIENT_SUMMARY,  # Successfully created
        WorkflowState.PATIENT_SEARCH,   # Cancelled creation
        WorkflowState.DUPLICATE_CHECK,  # Duplicate popup appeared
        WorkflowState.WAITING_USER,     # Need user input (missing fields)
        WorkflowState.ERROR,
    },
    WorkflowState.DUPLICATE_CHECK: {
        WorkflowState.PATIENT_SUMMARY,  # Confirmed create → patient record
        WorkflowState.PATIENT_SEARCH,   # Cancelled → back to search
        WorkflowState.PATIENT_CREATE,   # Went back to create form
        WorkflowState.ERROR,
    },
    WorkflowState.PATIENT_SUMMARY: {
        WorkflowState.ENCOUNTER,        # Open encounter section
        WorkflowState.PATIENT_SEARCH,   # Search for different patient
        WorkflowState.DASHBOARD,        # Back to dashboard
        WorkflowState.ERROR,
    },
    WorkflowState.ENCOUNTER: {
        WorkflowState.SOAP_ENTRY,       # Open SOAP editor
        WorkflowState.PATIENT_SUMMARY,  # Back to summary
        WorkflowState.ERROR,
    },
    WorkflowState.SOAP_ENTRY: {
        WorkflowState.ENCOUNTER,        # Saved, back to encounter
        WorkflowState.PATIENT_SUMMARY,  # Back to patient
        WorkflowState.WAITING_USER,     # Need content input
        WorkflowState.ERROR,
    },
    WorkflowState.WAITING_USER: {
        # Can transition to any state once user provides input
        WorkflowState.LOGIN,
        WorkflowState.DASHBOARD,
        WorkflowState.PATIENT_SEARCH,
        WorkflowState.PATIENT_CREATE,
        WorkflowState.DUPLICATE_CHECK,
        WorkflowState.PATIENT_SUMMARY,
        WorkflowState.ENCOUNTER,
        WorkflowState.SOAP_ENTRY,
        WorkflowState.ERROR,
    },
    WorkflowState.ERROR: {
        WorkflowState.LOGIN,            # Recovery: re-login
        WorkflowState.DASHBOARD,        # Recovery: back to dashboard
        WorkflowState.PATIENT_SEARCH,   # Recovery: restart search
    },
    WorkflowState.UNKNOWN: {
        # Can transition to any state once identified
        WorkflowState.LOGIN,
        WorkflowState.DASHBOARD,
        WorkflowState.PATIENT_SEARCH,
        WorkflowState.PATIENT_CREATE,
        WorkflowState.DUPLICATE_CHECK,
        WorkflowState.PATIENT_SUMMARY,
        WorkflowState.ENCOUNTER,
        WorkflowState.SOAP_ENTRY,
        WorkflowState.WAITING_USER,
        WorkflowState.ERROR,
    },
}


def is_valid_transition(current: WorkflowState, target: WorkflowState) -> bool:
    """
    Check if a state transition is valid.

    Args:
        current: Current workflow state
        target: Desired target state

    Returns:
        True if transition is allowed, False otherwise
    """
    valid_targets = VALID_TRANSITIONS.get(current, set())
    return target in valid_targets


def validate_transition(current: WorkflowState, target: WorkflowState) -> None:
    """
    Validate a state transition, raising if invalid.

    Args:
        current: Current workflow state
        target: Desired target state

    Raises:
        InvalidTransitionError: If transition is not allowed
    """
    if not is_valid_transition(current, target):
        valid = VALID_TRANSITIONS.get(current, set())
        valid_names = ", ".join(s.name for s in valid) if valid else "none"
        raise InvalidTransitionError(
            current, target,
            f"Valid targets from {current.name}: {valid_names}"
        )
