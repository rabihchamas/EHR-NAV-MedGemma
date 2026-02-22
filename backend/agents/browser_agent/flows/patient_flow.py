"""
Patient Flow for OpenEMR Browser Agent.

Translates WorkflowEngine patient-related decisions into
actual Playwright browser actions using semantic selectors.

Flow sequence:
1. Search for patient by name
2. Check results count
3. If 0 results → create patient (or raise MissingFieldsError)
4. If results → select patient from list
5. Verify patient banner matches expected name
"""

import asyncio
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass
import logging

from playwright.async_api import Page, Frame, TimeoutError as PlaywrightTimeout

from ..selectors import OpenEMRSelectors, get_selectors_for_frame
from ..workflow_state import WorkflowState
from ..page_state import is_search_results_empty, is_patient_summary
from ..user_requests import MissingInformation, UserInputHandler, UserResponse
from ..frame_map import FrameMap

logger = logging.getLogger(__name__)


class MissingFieldsError(Exception):
    """
    Raised when patient creation requires fields not in context.

    Phase 7 will handle this by requesting data from user.
    For now, it's a placeholder that stops the flow cleanly.
    """

    def __init__(self, missing_fields: List[str], message: str = ""):
        self.missing_fields = missing_fields
        self.message = message or f"Missing required fields: {', '.join(missing_fields)}"
        super().__init__(self.message)


@dataclass
class PatientSearchResult:
    """Result of a patient search operation."""

    count: int
    """Number of patients found."""

    rows: List[Dict[str, str]]
    """Patient data from each row (name, dob, etc.)."""

    is_empty: bool
    """True if no results found."""


class PatientFlow:
    """
    Handles patient-related browser interactions.

    Connects WorkflowEngine decisions to actual Playwright actions
    using Phase 2 semantic selectors.

    Usage:
        flow = PatientFlow(page, context)
        result = await flow.search_patient("John Doe")
        if result.is_empty:
            await flow.create_patient()
        else:
            await flow.select_patient(0)
    """

    # Required fields for patient creation
    REQUIRED_CREATE_FIELDS = ["patient_name", "patient_dob", "patient_sex"]

    def __init__(
        self,
        page: Page,
        context: Optional[Dict[str, Any]] = None,
        user_handler: Optional[UserInputHandler] = None,
        frame_map: Optional[FrameMap] = None
    ):
        """
        Initialize patient flow.

        Args:
            page: Playwright Page object
            context: Task context with patient data (name, dob, sex, etc.)
            user_handler: Optional handler for requesting missing data from user
            frame_map: Optional FrameMap for frame context management
        """
        self._page = page
        self._context = context or {}
        self._selectors = OpenEMRSelectors(page)
        self._user_handler = user_handler
        self._frame_map = frame_map

        logger.info("PatientFlow initialized (user_handler: %s, frame_map: %s)",
                    user_handler is not None, frame_map is not None)

    def update_context(self, context: Dict[str, Any]) -> None:
        """Update task context with new data."""
        self._context.update(context)
        logger.debug("Context updated: %s", list(context.keys()))

    def update_selectors(self, context: Union[Page, Frame]) -> None:
        """Update selectors for new page/frame context."""
        self._selectors = OpenEMRSelectors(context)

    async def _ensure_frame_context(self) -> None:
        """
        Ensure we're in the correct frame before operations.

        Switches to main frame and updates selectors for that context.
        """
        if self._frame_map:
            try:
                await self._frame_map.switch_to_frame("main")
                # Update selectors for new frame context
                frame = self._frame_map.get_cached_frame("main")
                if frame:
                    self._selectors = OpenEMRSelectors(frame)
                    logger.debug("Switched to main frame and updated selectors")
            except Exception as e:
                logger.warning("Could not switch to main frame: %s", e)

    async def search_patient(self, name: Optional[str] = None) -> PatientSearchResult:
        """
        Search for patient by name.

        Uses semantic selectors to fill search fields and click Search.

        Args:
            name: Patient name to search. If None, uses context['patient_name'].

        Returns:
            PatientSearchResult with count and row data
        """
        search_name = name or self._context.get("patient_name", "")

        if not search_name:
            logger.warning("No patient name provided for search")
            return PatientSearchResult(count=0, rows=[], is_empty=True)

        # Parse first/last name
        parts = search_name.strip().split()
        fname = parts[0] if parts else ""
        lname = parts[-1] if len(parts) > 1 else ""

        logger.info("Searching for patient: %s %s", fname, lname)

        try:
            # Fill first name
            if fname:
                fname_input = self._selectors.patient_search.fname
                await fname_input.clear()
                await fname_input.fill(fname)
                logger.debug("Filled first name: %s", fname)

            # Fill last name
            if lname:
                lname_input = self._selectors.patient_search.lname
                await lname_input.clear()
                await lname_input.fill(lname)
                logger.debug("Filled last name: %s", lname)

            # Ensure frame context before click
            await self._ensure_frame_context()

            # Click search button
            search_btn = self._selectors.patient_search.search_button
            await search_btn.click()
            logger.debug("Clicked search button")

            # Wait for results to load
            await self._page.wait_for_load_state("networkidle", timeout=10000)

            # Count results
            return await self.count_results()

        except PlaywrightTimeout as e:
            logger.error("Search timed out: %s", e)
            return PatientSearchResult(count=0, rows=[], is_empty=True)
        except Exception as e:
            logger.error("Search failed: %s", e)
            raise

    async def count_results(self) -> PatientSearchResult:
        """
        Count rows in patient search results table.

        Returns:
            PatientSearchResult with count and basic row data
        """
        # First check if results are empty using Phase 1 detection
        is_empty = await is_search_results_empty(self._page)

        if is_empty:
            logger.info("Search results empty (no records found)")
            return PatientSearchResult(count=0, rows=[], is_empty=True)

        # Count rows in results table
        try:
            results_table = self._selectors.patient_search.results_table

            # Get all data rows (skip header)
            rows = results_table.locator("tbody tr")
            count = await rows.count()

            logger.info("Found %d patient(s) in results", count)

            # Extract basic info from each row
            row_data = []
            for i in range(min(count, 10)):  # Limit to first 10 rows
                row = rows.nth(i)
                try:
                    # Try to get text content from the row
                    text = await row.text_content(timeout=2000)
                    row_data.append({"index": i, "text": text or ""})
                except Exception:
                    row_data.append({"index": i, "text": ""})

            return PatientSearchResult(
                count=count,
                rows=row_data,
                is_empty=False
            )

        except PlaywrightTimeout:
            logger.warning("Timeout counting results - assuming empty")
            return PatientSearchResult(count=0, rows=[], is_empty=True)
        except Exception as e:
            logger.error("Error counting results: %s", e)
            return PatientSearchResult(count=0, rows=[], is_empty=True)

    async def select_patient(self, index: int = 0) -> bool:
        """
        Select patient from search results by clicking row.

        Args:
            index: Zero-based index of row to click (default: first row)

        Returns:
            True if patient summary loaded, False otherwise
        """
        logger.info("Selecting patient at index %d", index)

        try:
            # Ensure frame context before click
            await self._ensure_frame_context()

            # Get the result row
            row = self._selectors.patient_search.result_row_by_index(index)

            # Click the row
            await row.click()
            logger.debug("Clicked patient row %d", index)

            # Wait for navigation
            await self._page.wait_for_load_state("networkidle", timeout=10000)

            # Verify we reached patient summary
            on_summary = await is_patient_summary(self._page)

            if on_summary:
                logger.info("Successfully navigated to patient summary")
                return True
            else:
                logger.warning("Click did not navigate to patient summary")
                return False

        except PlaywrightTimeout as e:
            logger.error("Select patient timed out: %s", e)
            return False
        except Exception as e:
            logger.error("Select patient failed: %s", e)
            return False

    async def navigate_to_create(self) -> bool:
        """
        Navigate to create patient form.

        Clicks the "Create New Patient" button from search results.

        Returns:
            True if create form loaded, False otherwise
        """
        logger.info("Navigating to create patient form")

        try:
            # Ensure frame context before click
            await self._ensure_frame_context()

            create_btn = self._selectors.patient_search.create_new_button
            await create_btn.click()
            logger.debug("Clicked create new patient button")

            # Wait for form to load
            await self._page.wait_for_load_state("networkidle", timeout=10000)

            return True

        except PlaywrightTimeout as e:
            logger.error("Navigate to create timed out: %s", e)
            return False
        except Exception as e:
            logger.error("Navigate to create failed: %s", e)
            return False

    def validate_create_context(self) -> List[str]:
        """
        Check if context has required fields for patient creation.

        Returns:
            List of missing field names (empty if all present)
        """
        missing = []
        for field in self.REQUIRED_CREATE_FIELDS:
            if not self._context.get(field):
                missing.append(field)
        return missing

    async def create_patient(self) -> WorkflowState:
        """
        Fill and submit patient creation form.

        If fields are missing and user_handler is set, requests data from user
        and waits for response. Returns WAITING_USER while waiting.

        Requires context to have: patient_name, patient_dob, patient_sex

        Returns:
            WorkflowState indicating result:
            - PATIENT_SUMMARY if created successfully
            - ERROR if creation failed or user cancelled

        Raises:
            MissingFieldsError: If fields missing AND no user_handler (backward compat)
        """
        # Validate we have required fields
        missing = self.validate_create_context()

        if missing:
            if self._user_handler:
                # Request from user instead of raising
                logger.info("Requesting missing fields from user: %s", missing)

                try:
                    response = await self._user_handler.request_missing_fields(
                        missing_fields=missing,
                        context={
                            "patient_name": self._context.get("patient_name", ""),
                            "action": "create_patient"
                        }
                    )

                    if response.cancelled:
                        logger.info("User cancelled - returning ERROR")
                        return WorkflowState.ERROR

                    # Update context with user-provided data
                    self._context.update(response.data)
                    logger.info("Received user data: %s", list(response.data.keys()))

                    # Re-validate
                    still_missing = self.validate_create_context()
                    if still_missing:
                        logger.warning("Still missing after user input: %s", still_missing)
                        return WorkflowState.ERROR

                except asyncio.TimeoutError:
                    logger.error("Timeout waiting for user input")
                    return WorkflowState.ERROR
            else:
                # No handler - raise error as before (backward compatibility)
                logger.warning("Cannot create patient - missing fields: %s", missing)
                raise MissingFieldsError(
                    missing_fields=missing,
                    message=f"Patient creation requires: {', '.join(missing)}"
                )

        logger.info("Creating patient with context data")

        # Parse name
        patient_name = self._context.get("patient_name", "")
        parts = patient_name.strip().split()
        fname = parts[0] if parts else ""
        lname = parts[-1] if len(parts) > 1 else ""

        patient_dob = self._context.get("patient_dob", "")
        patient_sex = self._context.get("patient_sex", "")

        try:
            # Ensure frame context before form fills
            await self._ensure_frame_context()

            # Fill first name
            if fname:
                await self._selectors.demographics.first_name.fill(fname)
                logger.debug("Filled first name: %s", fname)

            # Fill last name
            if lname:
                await self._selectors.demographics.last_name.fill(lname)
                logger.debug("Filled last name: %s", lname)

            # Fill date of birth
            if patient_dob:
                await self._selectors.demographics.date_of_birth.fill(patient_dob)
                logger.debug("Filled DOB: %s", patient_dob)

            # Select sex
            if patient_sex:
                await self._selectors.demographics.sex.select_option(patient_sex)
                logger.debug("Selected sex: %s", patient_sex)

            # Click save button
            await self._selectors.demographics.save_button.click()
            logger.debug("Clicked save button")

            # Wait for save to complete
            await self._page.wait_for_load_state("networkidle", timeout=15000)

            # Verify we're on patient summary
            on_summary = await is_patient_summary(self._page)

            if on_summary:
                logger.info("Patient created successfully")
                return WorkflowState.PATIENT_SUMMARY
            else:
                logger.warning("Save completed but not on patient summary")
                return WorkflowState.ERROR

        except PlaywrightTimeout as e:
            logger.error("Create patient timed out: %s", e)
            return WorkflowState.ERROR
        except Exception as e:
            logger.error("Create patient failed: %s", e)
            return WorkflowState.ERROR

    async def verify_patient_banner(self, expected_name: Optional[str] = None) -> bool:
        """
        Verify the patient banner shows the expected patient name.

        Args:
            expected_name: Name to verify. If None, uses context['patient_name'].

        Returns:
            True if banner contains expected name
        """
        name_to_check = expected_name or self._context.get("patient_name", "")

        if not name_to_check:
            logger.warning("No name to verify in banner")
            return False

        try:
            # Look for patient banner - usually contains name prominently
            # This is a basic check - may need refinement based on actual DOM
            page_text = await self._page.content()

            # Check if name parts appear in page
            parts = name_to_check.strip().split()
            for part in parts:
                if part.lower() in page_text.lower():
                    logger.info("Found '%s' in patient banner", part)
                    return True

            logger.warning("Patient name '%s' not found in banner", name_to_check)
            return False

        except Exception as e:
            logger.error("Banner verification failed: %s", e)
            return False

    async def run_search_flow(self) -> WorkflowState:
        """
        Execute complete search flow.

        1. Search for patient
        2. If found → select first result → return PATIENT_SUMMARY
        3. If not found → return PATIENT_CREATE (caller should create)

        Returns:
            Next WorkflowState to transition to
        """
        result = await self.search_patient()

        if result.is_empty:
            logger.info("Search flow: no results -> PATIENT_CREATE")
            return WorkflowState.PATIENT_CREATE
        else:
            logger.info("Search flow: found %d results -> selecting first", result.count)
            success = await self.select_patient(0)
            if success:
                return WorkflowState.PATIENT_SUMMARY
            else:
                logger.warning("Failed to select patient - returning to search")
                return WorkflowState.PATIENT_SEARCH
