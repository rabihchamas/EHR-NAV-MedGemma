"""
Semantic Selector Registry for OpenEMR Automation.

This module provides resilient element selectors using Playwright's semantic
locator methods (get_by_label, get_by_role, get_by_text). These selectors
are version-resilient and survive DOM restructuring across OpenEMR updates.

Integration:
    Works with FrameMap from Phase 1 to handle OpenEMR's iframe architecture.
    Selectors accept both Page and Frame contexts.

Pattern:
    Property-based lazy locators using Playwright semantic methods.
    Each selector class takes a page/frame reference and exposes properties
    that return Locator objects for on-demand querying.

Usage:
    from backend.agents.browser_agent.selectors import OpenEMRSelectors

    selectors = OpenEMRSelectors(page)
    await selectors.LOGIN.username.fill("admin")
    await selectors.LOGIN.password.fill("pass")
    await selectors.LOGIN.login_button.click()
"""

from typing import Union
from playwright.async_api import Page, Frame, Locator


class AuthSelectors:
    """
    Selectors for OpenEMR login/authentication page.

    Provides access to login form elements using semantic locators that
    target elements by their labels and roles rather than DOM structure.
    """

    def __init__(self, page: Union[Page, Frame]):
        self._page = page

    @property
    def username(self) -> Locator:
        """Username input field (semantic with CSS fallback)."""
        return self._page.get_by_label("Username", exact=False).or_(
            self._page.locator('#authUser'))

    @property
    def password(self) -> Locator:
        """Password input field (semantic with CSS fallback)."""
        return self._page.get_by_label("Password", exact=False).or_(
            self._page.locator('#clearPass'))

    @property
    def language_dropdown(self) -> Locator:
        """Language selection dropdown."""
        return self._page.get_by_label("Language", exact=False)

    @property
    def login_button(self) -> Locator:
        """Submit button for login form (semantic with CSS fallback)."""
        return self._page.get_by_role("button", name="Login").or_(
            self._page.locator('#login-button'))


# Backward compatibility alias
LoginSelectors = AuthSelectors


class NavigationSelectors:
    """
    Selectors for OpenEMR main menu and navigation elements.

    Provides access to menu buttons for navigating between sections.
    """

    def __init__(self, page: Union[Page, Frame]):
        self._page = page

    @property
    def patient_menu(self) -> Locator:
        """Patient top-level menu (KnockoutJS div with role=button)."""
        return self._page.get_by_role("button", name="Patient").or_(
            self._page.locator('div.menuLabel.dropdown-toggle:has-text("Patient")').first)

    @property
    def new_search_menu(self) -> Locator:
        """New/Search sub-menu item (KnockoutJS div.menuLabel inside dropdown)."""
        return self._page.get_by_text("New/Search", exact=True).or_(
            self._page.locator('div.menuLabel:has-text("New/Search")'))

    @property
    def calendar_menu(self) -> Locator:
        """Calendar menu item."""
        return self._page.locator('div.menuLabel:has-text("Calendar")')

    @property
    def messages_menu(self) -> Locator:
        """Messages menu item."""
        return self._page.locator('div.menuLabel:has-text("Messages")')

    @property
    def reports_menu(self) -> Locator:
        """Reports menu item."""
        return self._page.get_by_role("button", name="Reports").or_(
            self._page.locator('div.menuLabel:has-text("Reports")'))

    @property
    def fees_menu(self) -> Locator:
        """Fees menu item."""
        return self._page.get_by_role("button", name="Fees").or_(
            self._page.locator('div.menuLabel:has-text("Fees")'))

    @property
    def admin_menu(self) -> Locator:
        """Administration menu item."""
        return self._page.get_by_role("button", name="Admin").or_(
            self._page.locator('div.menuLabel:has-text("Admin")'))

    def menu_item(self, name: str) -> Locator:
        """Get any menu item by name."""
        return self._page.locator(f'div.menuLabel:has-text("{name}")')


class PatientSearchSelectors:
    """
    Selectors for patient search page.

    Provides access to search form elements, results table, and actions
    for finding or creating patient records.
    """

    def __init__(self, page: Union[Page, Frame]):
        self._page = page

    @property
    def fname(self) -> Locator:
        """First name search input (CSS-first for iframe reliability)."""
        return self._page.locator('#form_fname, input[name="fname"]').or_(
            self._page.get_by_label("First Name", exact=False))

    @property
    def lname(self) -> Locator:
        """Last name search input (CSS-first for iframe reliability)."""
        return self._page.locator('#form_lname, input[name="lname"]').or_(
            self._page.get_by_label("Last Name", exact=False))

    @property
    def search_button(self) -> Locator:
        """Search submission button."""
        return self._page.get_by_role("button", name="Search")

    @property
    def dob(self) -> Locator:
        """Date of birth input on combined search/create page."""
        return self._page.locator('#form_DOB').or_(
            self._page.get_by_label("Date of Birth", exact=False))

    @property
    def sex(self) -> Locator:
        """Sex dropdown on combined search/create page."""
        return self._page.locator('#form_sex').or_(
            self._page.get_by_label("Sex", exact=False))

    @property
    def create_new_button(self) -> Locator:
        """Button to create a new patient record."""
        return self._page.locator('#create').or_(
            self._page.get_by_role("button", name="Create New Patient"))

    @property
    def confirm_create_button(self) -> Locator:
        """Confirm button in duplicate check popup."""
        return self._page.get_by_role("button", name="Confirm Create New Patient").or_(
            self._page.locator('button:has-text("Confirm Create")'))

    @property
    def results_table(self) -> Locator:
        """Search results table."""
        return self._page.get_by_role("table")

    @property
    def no_results_message(self) -> Locator:
        """Message displayed when search returns empty results."""
        return self._page.get_by_text("No records found", exact=False)

    def result_row(self, patient_name: str) -> Locator:
        """Get specific patient row from results table."""
        return self._page.get_by_role("row").filter(has_text=patient_name)

    def result_row_by_index(self, index: int) -> Locator:
        """Get patient row by index (0-based, skips header)."""
        return self._page.get_by_role("row").nth(index + 1)


class DemographicsSelectors:
    """
    Selectors for patient demographics form.

    Provides access to patient information form fields including name,
    date of birth, contact information, and address fields.
    """

    def __init__(self, page: Union[Page, Frame]):
        """
        Initialize demographics selectors.

        Args:
            page: Playwright Page or Frame object to query for elements
        """
        self._page = page

    @property
    def first_name(self) -> Locator:
        """Patient first name input field (CSS-first for iframe reliability)."""
        return self._page.locator('#form_fname, input[name="fname"]').or_(
            self._page.get_by_label("First Name", exact=False))

    @property
    def last_name(self) -> Locator:
        """Patient last name input field (CSS-first for iframe reliability)."""
        return self._page.locator('#form_lname, input[name="lname"]').or_(
            self._page.get_by_label("Last Name", exact=False))

    @property
    def middle_name(self) -> Locator:
        """Patient middle name input field."""
        return self._page.locator('#form_mname, input[name="mname"]').or_(
            self._page.get_by_label("Middle Name", exact=False))

    @property
    def date_of_birth(self) -> Locator:
        """Patient date of birth input field (CSS-first for iframe reliability)."""
        return self._page.locator('#form_DOB, input[name="DOB"]').or_(
            self._page.get_by_label("Date of Birth", exact=False))

    @property
    def sex(self) -> Locator:
        """Patient sex/gender dropdown field (CSS-first for iframe reliability)."""
        return self._page.locator('#form_sex, select[name="sex"]').or_(
            self._page.get_by_label("Sex", exact=False))

    @property
    def street_address(self) -> Locator:
        """Street address input field."""
        return self._page.get_by_label("Street", exact=False)

    @property
    def city(self) -> Locator:
        """City input field."""
        return self._page.get_by_label("City", exact=False)

    @property
    def state(self) -> Locator:
        """State/province dropdown or input field."""
        return self._page.get_by_label("State", exact=False)

    @property
    def postal_code(self) -> Locator:
        """
        Postal/ZIP code input field.

        Tries "Postal Code" label first, falls back to "ZIP".
        """
        try:
            return self._page.get_by_label("Postal Code", exact=False)
        except Exception:
            return self._page.get_by_label("ZIP", exact=False)

    @property
    def phone(self) -> Locator:
        """Phone number input field."""
        return self._page.get_by_label("Phone", exact=False)

    @property
    def email(self) -> Locator:
        """Email address input field."""
        return self._page.get_by_label("Email", exact=False)

    @property
    def save_button(self) -> Locator:
        """Save button to submit demographics form."""
        return self._page.get_by_role("button", name="Save")

    @property
    def cancel_button(self) -> Locator:
        """Cancel button to discard demographics changes."""
        return self._page.get_by_role("button", name="Cancel")


class ClinicalSelectors:
    """
    Selectors for clinical/SOAP note entry.

    Provides access to clinical note fields following the SOAP format:
    Subjective, Objective, Assessment, Plan, plus Chief Complaint.
    """

    def __init__(self, page: Union[Page, Frame]):
        self._page = page

    # Encounter navigation
    @property
    def encounter_link(self) -> Locator:
        """Navigation link to encounter section."""
        return self._page.get_by_role("link", name="Encounter")

    @property
    def new_encounter_button(self) -> Locator:
        """Create new encounter button."""
        return self._page.get_by_role("button", name="New Encounter")

    # SOAP form fields
    @property
    def chief_complaint(self) -> Locator:
        """Chief complaint textarea."""
        return self._page.get_by_label("Chief Complaint", exact=False)

    @property
    def subjective(self) -> Locator:
        """Subjective section textarea."""
        return self._page.get_by_label("Subjective", exact=False)

    @property
    def objective(self) -> Locator:
        """Objective section textarea."""
        return self._page.get_by_label("Objective", exact=False)

    @property
    def assessment(self) -> Locator:
        """Assessment section textarea."""
        return self._page.get_by_label("Assessment", exact=False)

    @property
    def plan(self) -> Locator:
        """Plan section textarea."""
        return self._page.get_by_label("Plan", exact=False)

    @property
    def save_button(self) -> Locator:
        """Save SOAP note button."""
        return self._page.get_by_role("button").filter(has_text="Save")

    @property
    def cancel_button(self) -> Locator:
        """Cancel button."""
        return self._page.get_by_role("button", name="Cancel")


# Backward compatibility alias
SOAPSelectors = ClinicalSelectors


class SOAPEditorSelectors:
    """
    Selectors for SOAP editor form detection and interaction.

    Used to detect when SOAP editor is loaded and ready.
    """

    def __init__(self, context: Union[Page, Frame]):
        self._context = context

    @property
    def subjective_textarea(self) -> Locator:
        """Subjective section textarea."""
        return self._context.locator('textarea[name*="subjective"], [id*="subjective"]')

    @property
    def objective_textarea(self) -> Locator:
        """Objective section textarea."""
        return self._context.locator('textarea[name*="objective"], [id*="objective"]')

    @property
    def assessment_textarea(self) -> Locator:
        """Assessment section textarea."""
        return self._context.locator('textarea[name*="assessment"], [id*="assessment"]')

    @property
    def plan_textarea(self) -> Locator:
        """Plan section textarea."""
        return self._context.locator('textarea[name*="plan"], [id*="plan"]')

    @property
    def chief_complaint_field(self) -> Locator:
        """Chief complaint field."""
        return self._context.locator('[aria-label*="Chief Complaint"], [name*="chief"]')

    @property
    def any_soap_field(self) -> Locator:
        """Any SOAP field - for editor detection."""
        return self._context.locator(
            'textarea[name*="subjective"], textarea[name*="objective"], '
            'textarea[name*="assessment"], textarea[name*="plan"], '
            '[id*="subjective"], [id*="objective"], '
            '[aria-label*="Subjective"], [aria-label*="Chief Complaint"]'
        )

    @property
    def save_confirmation(self) -> Locator:
        """Save confirmation indicators."""
        return self._context.locator(
            'text=/saved/i, text=/success/i, text=/updated/i, '
            '.alert-success, .toast-success, [class*="success"], [role="alert"]'
        )


class OpenEMRSelectors:
    """
    Central registry for all OpenEMR selectors.

    Provides semantic selectors organized by workflow:
    - auth: Login/authentication elements
    - navigation: Main menu buttons
    - patient_search: Patient search form (fname, lname, search, create new)
    - demographics: Patient demographics/create form
    - clinical: SOAP note entry and encounter elements

    All selectors use Playwright semantic locators (get_by_role, get_by_label,
    get_by_text) which are resilient to DOM changes across OpenEMR versions.

    Supports both Page and Frame contexts for OpenEMR's iframe architecture.

    Usage:
        selectors = OpenEMRSelectors(page)
        await selectors.auth.username.fill("admin")
        await selectors.patient_search.search_button.click()
    """

    def __init__(self, page: Union[Page, Frame]):
        """
        Initialize OpenEMR selector registry.

        Args:
            page: Playwright Page or Frame object for selector scoping
        """
        self._page = page

        # Workflow-organized selectors
        self.auth = AuthSelectors(page)
        self.navigation = NavigationSelectors(page)
        self.patient_search = PatientSearchSelectors(page)
        self.demographics = DemographicsSelectors(page)
        self.clinical = ClinicalSelectors(page)

        # Backward compatibility aliases (UPPERCASE)
        self.LOGIN = self.auth
        self.SEARCH = self.patient_search
        self.DEMOGRAPHICS = self.demographics
        self.SOAP = self.clinical

    @property
    def soap_editor(self) -> SOAPEditorSelectors:
        """SOAP editor form selectors for detection."""
        return SOAPEditorSelectors(self._page)

    def with_context(self, page: Union[Page, Frame]) -> 'OpenEMRSelectors':
        """
        Create new selector registry with different page/frame context.

        Use after frame switches to get properly scoped selectors.

        Args:
            page: New Page or Frame object for selector scoping

        Returns:
            New OpenEMRSelectors instance scoped to the provided page/frame
        """
        return OpenEMRSelectors(page)

    # Backward compatibility alias
    with_page = with_context


def get_selectors_for_frame(page: Page, frame_name: str) -> OpenEMRSelectors:
    """
    Factory function to get selectors scoped to a specific frame.

    Uses frame names from FrameMap: 'left_nav', 'main' (RTop), 'modal'.
    Falls back to page if frame not found.

    Args:
        page: Playwright Page object
        frame_name: Logical frame name ("left_nav", "main", "modal")

    Returns:
        OpenEMRSelectors instance scoped to the specified frame, or to the
        page if the frame is not found
    """
    frame_map = {
        "left_nav": "left_nav",
        "main": "RTop",
        "modal": "modalframe"
    }
    actual_name = frame_map.get(frame_name, frame_name)
    frame = page.frame(name=actual_name)
    return OpenEMRSelectors(frame if frame else page)
