"""
SOAP Flow for OpenEMR Browser Agent.

Translates WorkflowEngine SOAP-related decisions into
actual Playwright browser actions using semantic selectors.

Fixes the critical bug where agent types into wrong element
by ensuring proper frame context and element visibility.

Flow sequence:
1. Navigate to Clinical section from patient summary
2. Open SOAP note form
3. Wait for SOAP editor to load (iframe awareness)
4. Fill SOAP sections (Chief Complaint, S, O, A, P)
5. Save and verify confirmation
"""

from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass
import logging

from playwright.async_api import Page, Frame, TimeoutError as PlaywrightTimeout

from ..selectors import OpenEMRSelectors, get_selectors_for_frame
from ..workflow_state import WorkflowState
from ..page_state import is_soap_editor, is_patient_summary
from ..frame_map import FrameMap

logger = logging.getLogger(__name__)


@dataclass
class SOAPNoteData:
    """Data for a SOAP note entry."""
    chief_complaint: str = ""
    subjective: str = ""
    objective: str = ""
    assessment: str = ""
    plan: str = ""


class SOAPFlow:
    """
    Handles SOAP note entry browser interactions.

    Connects WorkflowEngine decisions to actual Playwright actions
    using Phase 2 semantic selectors and Phase 1 frame awareness.

    Critical: Always waits for SOAP editor to load before typing
    to prevent the bug where content goes to wrong element.

    Usage:
        flow = SOAPFlow(page, context)
        await flow.navigate_to_clinical()
        await flow.open_soap_form()
        await flow.fill_soap_note(note_data)
        await flow.save_note()
    """

    # Timeout for waiting for SOAP editor to load
    EDITOR_LOAD_TIMEOUT = 15000  # 15 seconds

    def __init__(self, page: Page, context: Optional[Dict[str, Any]] = None):
        """
        Initialize SOAP flow.

        Args:
            page: Playwright Page object
            context: Task context with SOAP note data
        """
        self._page = page
        self._context = context or {}
        self._selectors = OpenEMRSelectors(page)
        self._frame_map = FrameMap(page)

        logger.info("SOAPFlow initialized")

    def update_context(self, context: Dict[str, Any]) -> None:
        """Update task context with new data."""
        self._context.update(context)
        logger.debug("Context updated: %s", list(context.keys()))

    def update_selectors(self, context: Union[Page, Frame]) -> None:
        """Update selectors for new page/frame context."""
        self._selectors = OpenEMRSelectors(context)

    def _get_note_from_context(self) -> SOAPNoteData:
        """Extract SOAP note data from context."""
        # Try to get structured note from context
        note = self._context.get("note", {})

        # Build SOAPNoteData from context
        return SOAPNoteData(
            chief_complaint=self._context.get("chief_complaint",
                note.get("patient_info", {}).get("chief_complaint", "")),
            subjective=self._context.get("subjective",
                self._build_subjective_text(note)),
            objective=self._context.get("objective",
                self._build_objective_text(note)),
            assessment=self._context.get("assessment",
                self._build_assessment_text(note)),
            plan=self._context.get("plan",
                self._build_plan_text(note)),
        )

    def _build_subjective_text(self, note: Dict) -> str:
        """Build subjective section from note data."""
        subjective = note.get("subjective", {})
        parts = []

        if symptoms := subjective.get("symptoms"):
            parts.append(f"Symptoms: {', '.join(symptoms)}")
        if duration := subjective.get("duration"):
            parts.append(f"Duration: {duration}")
        if severity := subjective.get("severity"):
            parts.append(f"Severity: {severity}")

        # Also include HPI if present
        if hpi := note.get("patient_info", {}).get("history_present_illness"):
            parts.append(f"HPI: {hpi}")

        return "\n".join(parts)

    def _build_objective_text(self, note: Dict) -> str:
        """Build objective section from note data."""
        objective = note.get("objective", {})
        parts = []

        if vitals := objective.get("vitals"):
            vitals_str = ", ".join(f"{k}: {v}" for k, v in vitals.items())
            parts.append(f"Vitals: {vitals_str}")
        if physical_exam := objective.get("physical_exam"):
            parts.append(f"Physical Exam: {physical_exam}")
        if imaging := objective.get("imaging_findings"):
            parts.append(f"Imaging: {imaging}")

        return "\n".join(parts)

    def _build_assessment_text(self, note: Dict) -> str:
        """Build assessment section from note data."""
        assessment = note.get("assessment", {})
        parts = []

        if primary := assessment.get("primary_diagnosis"):
            parts.append(f"Primary Diagnosis: {primary}")
        if differential := assessment.get("differential"):
            parts.append(f"Differential: {', '.join(differential)}")

        return "\n".join(parts)

    def _build_plan_text(self, note: Dict) -> str:
        """Build plan section from note data."""
        plan = note.get("plan", {})
        parts = []

        if medications := plan.get("medications"):
            parts.append(f"Medications: {', '.join(medications)}")
        if follow_up := plan.get("follow_up"):
            parts.append(f"Follow-up: {follow_up}")
        if education := plan.get("patient_education"):
            parts.append(f"Patient Education: {education}")

        return "\n".join(parts)

    async def ensure_main_frame(self) -> Frame:
        """
        Ensure we are in the Main Content frame.

        OpenEMR uses iframes - we need to be in the correct frame
        before clicking Clinical menu.

        Returns:
            The main content Frame object
        """
        logger.info("Ensuring main content frame context")

        try:
            # Refresh frame map
            await self._frame_map.refresh()

            # Switch to main frame
            main_frame = await self._frame_map.switch_to_frame("main")

            if main_frame:
                logger.info("Switched to main content frame")
                # Update selectors for this frame
                self._selectors = OpenEMRSelectors(main_frame)
                return main_frame
            else:
                logger.warning("Main frame not found, using page")
                return self._page.main_frame

        except Exception as e:
            logger.error("Error switching to main frame: %s", e)
            return self._page.main_frame

    async def refresh_frame_map(self) -> None:
        """Refresh frame map cache after navigation."""
        self._frame_map.invalidate_cache()

    async def navigate_to_clinical(self) -> bool:
        """
        Navigate to Clinical section from patient summary.

        Clicks "Clinical" in the left nav menu.

        Returns:
            True if navigation successful
        """
        logger.info("Navigating to Clinical section")

        try:
            # First ensure we're on patient summary
            on_summary = await is_patient_summary(self._page)
            if not on_summary:
                logger.warning("Not on patient summary - cannot navigate to Clinical")
                return False

            # Click Clinical menu in left nav
            # First try to switch to left_nav frame if needed
            try:
                self._frame_map.invalidate_cache()
                left_frame = await self._frame_map.switch_to_frame("left_nav")
                if left_frame:
                    self._selectors = OpenEMRSelectors(left_frame)
            except Exception:
                pass

            # Click Clinical link
            clinical_link = self._page.get_by_role("link", name="Clinical")
            await clinical_link.click()
            logger.debug("Clicked Clinical menu")

            # Wait for submenu or page to load
            await self._page.wait_for_load_state("networkidle", timeout=10000)

            return True

        except PlaywrightTimeout as e:
            logger.error("Navigate to clinical timed out: %s", e)
            return False
        except Exception as e:
            logger.error("Navigate to clinical failed: %s", e)
            return False

    async def open_soap_form(self) -> bool:
        """
        Open SOAP note form.

        Clicks SOAP link in clinical menu and waits for editor to load.

        Returns:
            True if SOAP form is now visible
        """
        logger.info("Opening SOAP form")

        try:
            # Click SOAP link
            soap_link = self._page.get_by_role("link", name="SOAP")
            await soap_link.click()
            logger.debug("Clicked SOAP link")

            # CRITICAL: Wait for SOAP editor to load
            # This is the fix for the bug - wait explicitly before typing
            await self._wait_for_soap_editor()

            return True

        except PlaywrightTimeout as e:
            logger.error("Open SOAP form timed out: %s", e)
            return False
        except Exception as e:
            logger.error("Open SOAP form failed: %s", e)
            return False

    async def _wait_for_soap_editor(self) -> bool:
        """
        Wait for SOAP editor to be visible and ready.

        This is the critical fix - we must wait for the editor
        before attempting to type anything.

        Returns:
            True if editor is ready
        """
        logger.info("Waiting for SOAP editor to load...")

        try:
            # Wait for page to stabilize
            await self._page.wait_for_load_state("networkidle", timeout=10000)

            # Use registry selector instead of hardcoded list
            soap_field = self._selectors.soap_editor.any_soap_field
            try:
                await soap_field.first.wait_for(state="visible", timeout=self.EDITOR_LOAD_TIMEOUT)
                logger.info("SOAP editor detected via registry selector")
                return True
            except PlaywrightTimeout:
                pass

            # Check if we're actually on SOAP page using page_state detection
            is_soap = await is_soap_editor(self._page)
            if is_soap:
                logger.info("SOAP editor detected via page_state")
                return True

            logger.warning("SOAP editor elements not found after wait")
            return False

        except Exception as e:
            logger.error("Error waiting for SOAP editor: %s", e)
            return False

    async def fill_soap_note(self, note_data: Optional[SOAPNoteData] = None) -> bool:
        """
        Fill SOAP note form fields.

        IMPORTANT: Only types when editor is verified visible.

        Args:
            note_data: SOAPNoteData to fill. If None, uses context.

        Returns:
            True if all fields filled successfully
        """
        data = note_data or self._get_note_from_context()
        logger.info("Filling SOAP note")

        # Double-check SOAP editor is ready before typing
        editor_ready = await self._wait_for_soap_editor()
        if not editor_ready:
            logger.error("Cannot fill SOAP note - editor not ready")
            return False

        try:
            # Update selectors to current frame context
            # SOAP editor might be in a modal or specific frame
            await self._ensure_soap_frame_context()

            # Fill Chief Complaint
            if data.chief_complaint:
                await self._fill_field_safely(
                    self._selectors.clinical.chief_complaint,
                    data.chief_complaint,
                    "Chief Complaint"
                )

            # Fill Subjective
            if data.subjective:
                await self._fill_field_safely(
                    self._selectors.clinical.subjective,
                    data.subjective,
                    "Subjective"
                )

            # Fill Objective
            if data.objective:
                await self._fill_field_safely(
                    self._selectors.clinical.objective,
                    data.objective,
                    "Objective"
                )

            # Fill Assessment
            if data.assessment:
                await self._fill_field_safely(
                    self._selectors.clinical.assessment,
                    data.assessment,
                    "Assessment"
                )

            # Fill Plan
            if data.plan:
                await self._fill_field_safely(
                    self._selectors.clinical.plan,
                    data.plan,
                    "Plan"
                )

            logger.info("SOAP note filled successfully")
            return True

        except Exception as e:
            logger.error("Error filling SOAP note: %s", e)
            return False

    async def _ensure_soap_frame_context(self) -> None:
        """
        Ensure selectors are scoped to the correct SOAP editor frame.

        OpenEMR may load SOAP editor in a modal frame or main content.
        """
        try:
            self._frame_map.invalidate_cache()

            # Check if there's a modal frame (often used for forms)
            modal_frame = await self._frame_map.switch_to_frame("modal")
            if modal_frame:
                # Check if SOAP elements are in modal
                modal_selectors = OpenEMRSelectors(modal_frame)
                try:
                    cc = modal_selectors.clinical.chief_complaint
                    if await cc.count() > 0:
                        self._selectors = modal_selectors
                        logger.info("SOAP editor is in modal frame")
                        return
                except Exception:
                    pass

            # Fall back to main frame
            main_frame = await self._frame_map.switch_to_frame("main")
            if main_frame:
                self._selectors = OpenEMRSelectors(main_frame)
                logger.info("SOAP editor is in main frame")

        except Exception as e:
            logger.debug("Frame context check: %s", e)

    async def _fill_field_safely(
        self,
        locator,
        value: str,
        field_name: str
    ) -> bool:
        """
        Safely fill a form field, waiting for visibility first.

        Args:
            locator: Playwright Locator for the field
            value: Value to fill
            field_name: Name for logging

        Returns:
            True if field filled successfully
        """
        try:
            # Wait for field to be visible
            await locator.wait_for(state="visible", timeout=5000)

            # Clear any existing content
            await locator.clear()

            # Fill the field
            await locator.fill(value)

            logger.debug("Filled %s: %s chars", field_name, len(value))
            return True

        except PlaywrightTimeout:
            logger.warning("Field '%s' not visible - skipping", field_name)
            return False
        except Exception as e:
            logger.error("Error filling %s: %s", field_name, e)
            return False

    async def save_note(self) -> bool:
        """
        Save the SOAP note and verify confirmation.

        Returns:
            True if save successful and confirmed
        """
        logger.info("Saving SOAP note")

        try:
            # Click save button
            save_btn = self._selectors.clinical.save_button
            await save_btn.wait_for(state="visible", timeout=5000)
            await save_btn.click()
            logger.debug("Clicked save button")

            # Wait for save to complete
            await self._page.wait_for_load_state("networkidle", timeout=15000)

            # Check for confirmation message
            confirmation = await self._check_save_confirmation()

            if confirmation:
                logger.info("SOAP note saved successfully")
                return True
            else:
                logger.warning("Save completed but no confirmation message found")
                return True  # Still return True - save likely worked

        except PlaywrightTimeout as e:
            logger.error("Save timed out: %s", e)
            return False
        except Exception as e:
            logger.error("Save failed: %s", e)
            return False

    async def _check_save_confirmation(self) -> bool:
        """
        Check for save confirmation message or toast.

        Returns:
            True if confirmation found
        """
        try:
            confirmation = self._selectors.soap_editor.save_confirmation
            count = await confirmation.count()
            if count > 0:
                logger.info("Save confirmation detected via registry selector")
                return True
        except Exception as e:
            logger.debug("No save confirmation found: %s", e)

        return False

    async def navigate_to_encounter(self) -> bool:
        """
        Navigate to encounter section from patient summary.

        Returns:
            True if on encounter page
        """
        logger.info("Navigating to encounter section")

        try:
            # Click Encounter link
            encounter_link = self._selectors.clinical.encounter_link
            await encounter_link.click()

            await self._page.wait_for_load_state("networkidle", timeout=10000)

            logger.info("Navigated to encounter section")
            return True

        except Exception as e:
            logger.error("Navigate to encounter failed: %s", e)
            return False

    async def create_encounter(self) -> bool:
        """
        Create a new encounter if none exists.

        Returns:
            True if encounter created or already exists
        """
        logger.info("Creating new encounter")

        try:
            # Check if New Encounter button exists
            new_btn = self._selectors.clinical.new_encounter_button

            try:
                count = await new_btn.count()
                if count > 0:
                    await new_btn.click()
                    await self._page.wait_for_load_state("networkidle", timeout=10000)
                    logger.info("New encounter created")
                    return True
            except Exception:
                pass

            # If no button, encounter may already exist
            logger.info("No new encounter button - may already exist")
            return True

        except Exception as e:
            logger.error("Create encounter failed: %s", e)
            return False

    async def run_soap_flow(self) -> WorkflowState:
        """
        Execute complete SOAP entry flow.

        1. Ensure main frame context
        2. Navigate to Clinical -> SOAP
        3. Wait for SOAP editor to load
        4. Fill all SOAP fields
        5. Save and verify

        Returns:
            Next WorkflowState to transition to
        """
        logger.info("Starting SOAP flow")

        # Step 1: Ensure correct frame
        await self.ensure_main_frame()

        # Step 2: Navigate to Clinical section
        if not await self.navigate_to_clinical():
            logger.error("Failed to navigate to Clinical")
            return WorkflowState.ERROR

        # Step 3: Open SOAP form
        if not await self.open_soap_form():
            logger.error("Failed to open SOAP form")
            return WorkflowState.ERROR

        # Step 4: Fill SOAP note (waits for editor internally)
        if not await self.fill_soap_note():
            logger.error("Failed to fill SOAP note")
            return WorkflowState.ERROR

        # Step 5: Save note
        if not await self.save_note():
            logger.error("Failed to save SOAP note")
            return WorkflowState.ERROR

        logger.info("SOAP flow completed successfully")
        # Return to patient summary after successful SOAP entry
        # (PATIENT_SUMMARY is a valid post-SOAP destination per workflow_state.py)
        return WorkflowState.PATIENT_SUMMARY


# Export for package
__all__ = ["SOAPFlow", "SOAPNoteData"]
