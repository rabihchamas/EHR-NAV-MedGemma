"""
Main Test Script for OpenEMR Browser Agent State Machine.

Tests state transitions, frame handling, and user flow logic
using mocked Playwright objects.

Run with: pytest backend/agents/browser_agent/tests/main_test.py -v
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from typing import Dict, Any, Optional

import sys
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent))

from backend.agents.browser_agent.workflow_state import (
    WorkflowState,
    InvalidTransitionError,
    is_valid_transition,
    validate_transition,
    VALID_TRANSITIONS,
)
from backend.agents.browser_agent.workflow_engine import (
    WorkflowEngine,
    EngineDecision,
    ActionType,
)
from backend.agents.browser_agent.page_state import PageState
from backend.agents.browser_agent.user_requests import (
    MissingInformation,
    UserResponse,
    UserInputHandler,
)


# ============================================================
# TEST 1: State Transition Validation
# ============================================================

class TestStateTransitions:
    """Verify all valid and invalid state transitions."""

    def test_login_to_dashboard_valid(self):
        """LOGIN -> DASHBOARD should be valid (successful login)."""
        assert is_valid_transition(WorkflowState.LOGIN, WorkflowState.DASHBOARD)

    def test_login_to_patient_search_invalid(self):
        """LOGIN -> PATIENT_SEARCH should be invalid (must go through DASHBOARD)."""
        assert not is_valid_transition(WorkflowState.LOGIN, WorkflowState.PATIENT_SEARCH)

    def test_patient_search_to_create_valid(self):
        """PATIENT_SEARCH -> PATIENT_CREATE should be valid (no results found)."""
        assert is_valid_transition(WorkflowState.PATIENT_SEARCH, WorkflowState.PATIENT_CREATE)

    def test_patient_search_to_summary_valid(self):
        """PATIENT_SEARCH -> PATIENT_SUMMARY should be valid (patient selected)."""
        assert is_valid_transition(WorkflowState.PATIENT_SEARCH, WorkflowState.PATIENT_SUMMARY)

    def test_patient_create_to_waiting_user_valid(self):
        """PATIENT_CREATE -> WAITING_USER should be valid (missing fields)."""
        assert is_valid_transition(WorkflowState.PATIENT_CREATE, WorkflowState.WAITING_USER)

    def test_patient_create_to_summary_valid(self):
        """PATIENT_CREATE -> PATIENT_SUMMARY should be valid (patient created)."""
        assert is_valid_transition(WorkflowState.PATIENT_CREATE, WorkflowState.PATIENT_SUMMARY)

    def test_soap_entry_to_patient_summary_valid(self):
        """SOAP_ENTRY -> PATIENT_SUMMARY should be valid (note saved)."""
        assert is_valid_transition(WorkflowState.SOAP_ENTRY, WorkflowState.PATIENT_SUMMARY)

    def test_invalid_transition_raises(self):
        """Invalid transitions should raise InvalidTransitionError."""
        with pytest.raises(InvalidTransitionError) as exc_info:
            validate_transition(WorkflowState.LOGIN, WorkflowState.SOAP_ENTRY)
        assert exc_info.value.current == WorkflowState.LOGIN
        assert exc_info.value.target == WorkflowState.SOAP_ENTRY

    def test_unknown_can_transition_anywhere(self):
        """UNKNOWN state can transition to any state (initial detection)."""
        for target in WorkflowState:
            if target != WorkflowState.UNKNOWN:
                assert is_valid_transition(WorkflowState.UNKNOWN, target)

    def test_waiting_user_can_transition_back(self):
        """WAITING_USER can transition to most states (after user input)."""
        # Should be able to go back to where we came from
        assert is_valid_transition(WorkflowState.WAITING_USER, WorkflowState.PATIENT_CREATE)
        assert is_valid_transition(WorkflowState.WAITING_USER, WorkflowState.SOAP_ENTRY)

    def test_error_recovery_transitions(self):
        """ERROR state should allow recovery transitions."""
        assert is_valid_transition(WorkflowState.ERROR, WorkflowState.LOGIN)
        assert is_valid_transition(WorkflowState.ERROR, WorkflowState.DASHBOARD)
        assert is_valid_transition(WorkflowState.ERROR, WorkflowState.PATIENT_SEARCH)


# ============================================================
# TEST 2: Workflow Engine Decision Making
# ============================================================

class TestWorkflowEngine:
    """Test WorkflowEngine state detection and decision making."""

    @pytest.fixture
    def mock_page(self):
        """Create a mock Playwright Page."""
        page = MagicMock()
        page.url = "http://localhost/interface/login/login.php"
        page.title = AsyncMock(return_value="OpenEMR Login")

        # Mock locators
        page.locator = MagicMock(return_value=MagicMock())
        page.get_by_label = MagicMock(return_value=MagicMock())
        page.get_by_role = MagicMock(return_value=MagicMock())
        page.get_by_text = MagicMock(return_value=MagicMock())

        return page

    @pytest.fixture
    def engine(self, mock_page):
        """Create WorkflowEngine with mock page."""
        return WorkflowEngine(mock_page)

    def test_engine_starts_in_unknown(self, engine):
        """Engine should start in UNKNOWN state."""
        assert engine.current_state == WorkflowState.UNKNOWN

    def test_engine_transition_updates_state(self, engine):
        """transition_to() should update current state."""
        # From UNKNOWN, we can go anywhere
        engine.transition_to(WorkflowState.LOGIN)
        assert engine.current_state == WorkflowState.LOGIN

    def test_engine_tracks_history(self, engine):
        """Engine should track state history."""
        engine.transition_to(WorkflowState.LOGIN)
        engine.transition_to(WorkflowState.DASHBOARD)

        history = engine.state_history
        assert WorkflowState.UNKNOWN in history
        assert WorkflowState.LOGIN in history

    def test_set_task_context(self, engine):
        """Task context should be stored and accessible."""
        context = {
            "patient_name": "John Doe",
            "patient_dob": "1990-01-15",
            "patient_sex": "Male"
        }
        engine.set_task_context(context)
        assert engine._task_context == context

    @pytest.mark.asyncio
    async def test_decide_action_unknown_detects(self, engine, mock_page):
        """In UNKNOWN state, decide_action should detect page state."""
        # Mock page detection to return LOGIN
        with patch('backend.agents.browser_agent.workflow_engine.detect_page_state') as mock_detect:
            mock_detect.return_value = PageState.LOGIN

            decision = await engine.decide_action()

            assert decision.action_type == ActionType.TRANSITION
            assert decision.target_state == WorkflowState.LOGIN


# ============================================================
# TEST 3: User Input Handler
# ============================================================

class TestUserInputHandler:
    """Test UserInputHandler async request/response flow."""

    @pytest.fixture
    def handler(self):
        """Create UserInputHandler with mock send callback."""
        async def mock_send(msg):
            pass
        handler = UserInputHandler(send_callback=mock_send)
        return handler

    def test_missing_information_generates_id(self):
        """MissingInformation should auto-generate request_id."""
        info = MissingInformation(missing_fields=["patient_dob"])
        assert info.request_id != ""
        assert len(info.request_id) == 8

    def test_missing_information_default_labels(self):
        """MissingInformation should use default labels for known fields."""
        info = MissingInformation(missing_fields=["patient_dob", "patient_sex"])
        assert info.field_labels["patient_dob"] == "Date of Birth"
        assert info.field_labels["patient_sex"] == "Sex/Gender"

    def test_missing_information_to_dict(self):
        """MissingInformation.to_dict() should serialize properly."""
        info = MissingInformation(
            missing_fields=["patient_dob"],
            context={"patient_name": "John Doe"}
        )
        d = info.to_dict()
        assert d["type"] == "missing_fields"
        assert "patient_dob" in d["fields"]
        assert d["context"]["patient_name"] == "John Doe"

    def test_handle_response_unknown_request(self, handler):
        """handle_response should return False for unknown request."""
        result = handler.handle_response({
            "request_id": "unknown123",
            "data": {"patient_dob": "1990-01-15"}
        })
        assert result is False

    @pytest.mark.asyncio
    async def test_wait_for_response_timeout(self, handler):
        """wait_for_response should timeout if no response."""
        request = MissingInformation(missing_fields=["patient_dob"])

        with pytest.raises(asyncio.TimeoutError):
            await handler.wait_for_response(request, timeout=0.1)

    @pytest.mark.asyncio
    async def test_wait_for_response_success(self, handler):
        """wait_for_response should return data when response received."""
        request = MissingInformation(missing_fields=["patient_dob"])

        async def delayed_response():
            await asyncio.sleep(0.05)
            handler.handle_response({
                "request_id": request.request_id,
                "data": {"patient_dob": "1990-01-15"}
            })

        # Start response in background
        asyncio.create_task(delayed_response())

        response = await handler.wait_for_response(request, timeout=1.0)
        assert response.data["patient_dob"] == "1990-01-15"
        assert response.cancelled is False

    @pytest.mark.asyncio
    async def test_cancel_all_unblocks_waiting(self, handler):
        """cancel_all() should unblock waiting requests."""
        request = MissingInformation(missing_fields=["patient_dob"])

        async def delayed_cancel():
            await asyncio.sleep(0.05)
            handler.cancel_all()

        asyncio.create_task(delayed_cancel())

        response = await handler.wait_for_response(request, timeout=1.0)
        assert response.cancelled is True


# ============================================================
# TEST 4: Full User Flow Simulation
# ============================================================

class TestUserFlowSimulation:
    """Simulate complete user flows through state machine."""

    @pytest.fixture
    def mock_page(self):
        """Create comprehensive mock page."""
        page = MagicMock()
        page.url = "http://localhost/interface/login/login.php"
        page.title = AsyncMock(return_value="OpenEMR Login")
        page.wait_for_load_state = AsyncMock()
        page.locator = MagicMock(return_value=MagicMock())
        page.get_by_label = MagicMock(return_value=MagicMock())
        page.get_by_role = MagicMock(return_value=MagicMock())
        page.get_by_text = MagicMock(return_value=MagicMock())
        return page

    @pytest.mark.asyncio
    async def test_login_to_patient_search_flow(self, mock_page):
        """Simulate: LOGIN -> DASHBOARD -> PATIENT_SEARCH."""
        engine = WorkflowEngine(mock_page)

        # Start in UNKNOWN, detect LOGIN
        with patch('backend.agents.browser_agent.workflow_engine.detect_page_state') as mock_detect:
            mock_detect.return_value = PageState.LOGIN
            decision = await engine.decide_action()
            assert decision.target_state == WorkflowState.LOGIN
            engine.transition_to(WorkflowState.LOGIN)

        # Simulate successful login
        engine.transition_to(WorkflowState.DASHBOARD)
        assert engine.current_state == WorkflowState.DASHBOARD

        # Navigate to patient search
        engine.transition_to(WorkflowState.PATIENT_SEARCH)
        assert engine.current_state == WorkflowState.PATIENT_SEARCH

    @pytest.mark.asyncio
    async def test_search_fail_create_patient_flow(self, mock_page):
        """Simulate: PATIENT_SEARCH (no results) -> PATIENT_CREATE -> PATIENT_SUMMARY."""
        engine = WorkflowEngine(mock_page)
        engine._current_state = WorkflowState.PATIENT_SEARCH

        engine.set_task_context({
            "patient_name": "Test Patient",
            "patient_dob": "1990-01-15",
            "patient_sex": "Male"
        })

        # Simulate empty search results -> create
        engine.transition_to(WorkflowState.PATIENT_CREATE)
        assert engine.current_state == WorkflowState.PATIENT_CREATE

        # Simulate patient created -> summary
        engine.transition_to(WorkflowState.PATIENT_SUMMARY)
        assert engine.current_state == WorkflowState.PATIENT_SUMMARY

    @pytest.mark.asyncio
    async def test_missing_fields_triggers_waiting_user(self, mock_page):
        """Simulate: PATIENT_CREATE with missing DOB -> WAITING_USER."""
        engine = WorkflowEngine(mock_page)
        engine._current_state = WorkflowState.PATIENT_CREATE

        # Set incomplete context (missing DOB)
        engine.set_task_context({
            "patient_name": "Test Patient",
            # patient_dob missing!
            "patient_sex": "Male"
        })

        decision = await engine.decide_action()

        # Should request input for missing DOB
        assert decision.action_type == ActionType.REQUEST_INPUT
        assert "patient_dob" in decision.metadata.get("missing_fields", [])

    @pytest.mark.asyncio
    async def test_full_soap_workflow(self, mock_page):
        """Simulate full workflow: LOGIN -> ... -> SOAP_ENTRY -> PATIENT_SUMMARY."""
        engine = WorkflowEngine(mock_page)

        # Walk through the full flow
        states_sequence = [
            WorkflowState.LOGIN,
            WorkflowState.DASHBOARD,
            WorkflowState.PATIENT_SEARCH,
            WorkflowState.PATIENT_SUMMARY,  # Patient found
            WorkflowState.ENCOUNTER,
            WorkflowState.SOAP_ENTRY,
            WorkflowState.PATIENT_SUMMARY,  # After saving SOAP
        ]

        engine.transition_to(states_sequence[0])

        for i in range(1, len(states_sequence)):
            current = states_sequence[i - 1]
            target = states_sequence[i]

            # Verify transition is valid
            assert is_valid_transition(current, target), \
                f"Invalid transition: {current.name} -> {target.name}"

            engine.transition_to(target)
            assert engine.current_state == target

    @pytest.mark.asyncio
    async def test_recovery_from_error(self, mock_page):
        """Simulate: ERROR -> LOGIN (re-login recovery)."""
        engine = WorkflowEngine(mock_page)
        engine._current_state = WorkflowState.ERROR

        # Should be able to recover by re-login
        assert is_valid_transition(WorkflowState.ERROR, WorkflowState.LOGIN)
        engine.transition_to(WorkflowState.LOGIN)
        assert engine.current_state == WorkflowState.LOGIN


# ============================================================
# TEST 5: Edge Cases and Boundary Conditions
# ============================================================

class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_all_states_have_transitions(self):
        """Every state should have defined transitions."""
        for state in WorkflowState:
            assert state in VALID_TRANSITIONS, \
                f"State {state.name} missing from VALID_TRANSITIONS"

    def test_no_state_is_dead_end_except_error(self):
        """No state should be a dead end (except handled ones)."""
        for state, targets in VALID_TRANSITIONS.items():
            if state == WorkflowState.ERROR:
                # ERROR can be terminal, but has recovery options
                continue
            assert len(targets) > 0, f"State {state.name} is a dead end"

    def test_error_is_reachable_from_most_states(self):
        """ERROR should be reachable from most states for error handling."""
        error_reachable_from = [
            state for state, targets in VALID_TRANSITIONS.items()
            if WorkflowState.ERROR in targets
        ]

        # Most workflow states should allow ERROR transition
        assert WorkflowState.LOGIN in error_reachable_from
        assert WorkflowState.PATIENT_SEARCH in error_reachable_from
        assert WorkflowState.PATIENT_CREATE in error_reachable_from
        assert WorkflowState.SOAP_ENTRY in error_reachable_from

    def test_patient_create_critical_transition(self):
        """PATIENT_SEARCH -> PATIENT_CREATE must be valid (critical for no-results case)."""
        # This is the KEY transition that prevents loops
        assert is_valid_transition(WorkflowState.PATIENT_SEARCH, WorkflowState.PATIENT_CREATE)

    def test_concurrent_user_requests(self):
        """UserInputHandler should handle multiple concurrent requests."""
        handler = UserInputHandler()

        req1 = MissingInformation(missing_fields=["patient_dob"])
        req2 = MissingInformation(missing_fields=["patient_sex"])

        # Both should have unique IDs
        assert req1.request_id != req2.request_id


# ============================================================
# Main Entry Point
# ============================================================

if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "--tb=short"])
