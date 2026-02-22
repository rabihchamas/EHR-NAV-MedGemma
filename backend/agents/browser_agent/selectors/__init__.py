"""
OpenEMR Semantic Selectors Package.

Provides resilient, semantic selectors for OpenEMR browser automation using
Playwright's get_by_label, get_by_role, and get_by_text methods.

Selector groups:
    - auth: Login/authentication elements
    - navigation: Main menu buttons
    - patient_search: Patient search form (fname, lname, search, create new)
    - demographics: Patient demographics/create form
    - clinical: SOAP note entry and encounter elements

Usage:
    from backend.agents.browser_agent.selectors import OpenEMRSelectors

    selectors = OpenEMRSelectors(page)
    await selectors.auth.username.fill("admin")
    await selectors.patient_search.search_button.click()
"""

from .registry import (
    OpenEMRSelectors,
    get_selectors_for_frame,
    # Selector classes
    AuthSelectors,
    NavigationSelectors,
    PatientSearchSelectors,
    DemographicsSelectors,
    ClinicalSelectors,
    SOAPEditorSelectors,
    # Backward compatibility aliases
    LoginSelectors,
    SOAPSelectors,
)

__all__ = [
    "OpenEMRSelectors",
    "get_selectors_for_frame",
    # Primary selector classes
    "AuthSelectors",
    "NavigationSelectors",
    "PatientSearchSelectors",
    "DemographicsSelectors",
    "ClinicalSelectors",
    "SOAPEditorSelectors",
    # Backward compatibility
    "LoginSelectors",
    "SOAPSelectors",
]
