"""
Deterministic Page Type Detection for Browser Agent.

This module provides rule-based page classification that doesn't rely on LLM
interpretation. It's used to identify critical pages like login forms where
deterministic handling is essential to avoid mistakes.

Key benefits:
- No LLM confusion between login fields and clinical data
- Fast, consistent page identification
- Returns field indices for direct interaction
"""

import re
import logging
from enum import Enum
from typing import Dict, List, Any, Optional, NamedTuple

logger = logging.getLogger(__name__)


class PageType(Enum):
    """Types of pages the agent can encounter."""
    LOGIN = "login"
    PATIENT_SEARCH = "patient_search"
    PATIENT_DASHBOARD = "patient_dashboard"
    ENCOUNTER = "encounter"
    SOAP_NOTES = "soap_notes"
    FORM = "form"
    UNKNOWN = "unknown"


class LoginFieldIndices(NamedTuple):
    """Indices for login form fields."""
    username_idx: Optional[int]
    password_idx: Optional[int]
    submit_idx: Optional[int]


class PageDetectionResult(NamedTuple):
    """Result of page type detection."""
    page_type: PageType
    confidence: float  # 0.0 to 1.0
    login_fields: Optional[LoginFieldIndices]
    details: Dict[str, Any]


# URL patterns that indicate login pages
LOGIN_URL_PATTERNS = [
    r'/login',
    r'/signin',
    r'/sign-in',
    r'/interface/login',
    r'login\.php',
    r'index\.php.*login',
    r'/auth',
    r'/authenticate',
]

# Title keywords that indicate login pages
LOGIN_TITLE_KEYWORDS = [
    'login',
    'sign in',
    'sign-in',
    'signin',
    'log in',
    'log-in',
    'authentication',
    'openemr login',
]

# Element identifiers for username fields
USERNAME_IDENTIFIERS = [
    'username',
    'user',
    'userid',
    'user_id',
    'login',
    'email',
    'authuser',
    'uname',
]

# Element identifiers for password fields
PASSWORD_IDENTIFIERS = [
    'password',
    'pass',
    'passwd',
    'pwd',
    'secret',
    'clearpass',
    'authpass',
]

# Element identifiers for submit/login buttons
SUBMIT_IDENTIFIERS = [
    'login',
    'submit',
    'sign in',
    'signin',
    'log in',
    'authenticate',
    'enter',
    'go',
]


def detect_page_type(
    url: str,
    title: str,
    elements: List[Dict[str, Any]]
) -> PageDetectionResult:
    """
    Detect the type of page based on URL, title, and DOM elements.

    Args:
        url: Current page URL
        title: Page title
        elements: List of interactive elements from DOM distiller

    Returns:
        PageDetectionResult with page type, confidence, and field indices
    """
    # Check for login page first (highest priority)
    login_result = _detect_login_page(url, title, elements)
    if login_result.confidence >= 0.6:
        return login_result

    # Check for patient search page
    search_result = _detect_patient_search_page(url, title, elements)
    if search_result.confidence >= 0.5:
        return search_result

    # Check for SOAP notes / encounter page
    soap_result = _detect_soap_page(url, title, elements)
    if soap_result.confidence >= 0.5:
        return soap_result

    # Default to unknown
    return PageDetectionResult(
        page_type=PageType.UNKNOWN,
        confidence=0.0,
        login_fields=None,
        details={"url": url, "title": title}
    )


def is_login_page(
    url: str,
    title: str,
    elements: List[Dict[str, Any]]
) -> bool:
    """
    Quick check if current page is a login page.

    Args:
        url: Current page URL
        title: Page title
        elements: List of interactive elements

    Returns:
        True if page is likely a login page
    """
    result = _detect_login_page(url, title, elements)
    return result.confidence >= 0.6


def get_login_field_indices(
    elements: List[Dict[str, Any]]
) -> Optional[LoginFieldIndices]:
    """
    Find indices of login form fields (username, password, submit).

    Args:
        elements: List of interactive elements from DOM distiller

    Returns:
        LoginFieldIndices with found indices, or None if not a login form
    """
    username_idx = _find_username_field(elements)
    password_idx = _find_password_field(elements)
    submit_idx = _find_submit_button(elements)

    # Need at least username and password to be a valid login form
    if username_idx is not None and password_idx is not None:
        return LoginFieldIndices(
            username_idx=username_idx,
            password_idx=password_idx,
            submit_idx=submit_idx
        )

    return None


def _detect_login_page(
    url: str,
    title: str,
    elements: List[Dict[str, Any]]
) -> PageDetectionResult:
    """Detect if page is a login page."""
    confidence = 0.0
    details = {}

    url_lower = url.lower()
    title_lower = title.lower()

    # Check URL patterns
    for pattern in LOGIN_URL_PATTERNS:
        if re.search(pattern, url_lower):
            confidence += 0.3
            details["url_match"] = pattern
            break

    # Check title keywords
    for keyword in LOGIN_TITLE_KEYWORDS:
        if keyword in title_lower:
            confidence += 0.2
            details["title_match"] = keyword
            break

    # Check for login form elements (most reliable)
    login_fields = get_login_field_indices(elements)
    if login_fields:
        # Found username and password fields
        confidence += 0.4
        details["username_field"] = login_fields.username_idx
        details["password_field"] = login_fields.password_idx
        details["submit_button"] = login_fields.submit_idx

        # If we have a password field, it's very likely a login page
        if login_fields.password_idx is not None:
            confidence += 0.1

    # Check for password input type (strong indicator)
    has_password_input = any(
        (el.get("type") or "") == "password" or (el.get("inputType") or "") == "password"
        for el in elements
    )
    if has_password_input:
        confidence += 0.2
        details["has_password_input"] = True

    confidence = min(confidence, 1.0)

    return PageDetectionResult(
        page_type=PageType.LOGIN,
        confidence=confidence,
        login_fields=login_fields,
        details=details
    )


def _detect_patient_search_page(
    url: str,
    title: str,
    elements: List[Dict[str, Any]]
) -> PageDetectionResult:
    """Detect if page is a patient search page."""
    confidence = 0.0
    details = {}

    url_lower = url.lower()
    title_lower = title.lower()

    # URL patterns for patient search
    search_patterns = [
        r'/patient',
        r'/search',
        r'/find',
        r'patient_search',
        r'finder',
    ]

    for pattern in search_patterns:
        if re.search(pattern, url_lower):
            confidence += 0.3
            details["url_match"] = pattern
            break

    # Title keywords
    search_keywords = ['patient', 'search', 'find', 'lookup']
    for keyword in search_keywords:
        if keyword in title_lower:
            confidence += 0.2
            details["title_match"] = keyword
            break

    # Check for search-related elements
    search_element_keywords = ['search', 'patient', 'name', 'mrn', 'find', 'dob']
    for el in elements:
        name_lower = (el.get("name") or "").lower()
        for keyword in search_element_keywords:
            if keyword in name_lower:
                confidence += 0.1
                details.setdefault("matching_elements", []).append(el.get("index"))
                break
        if confidence >= 0.7:
            break

    confidence = min(confidence, 1.0)

    return PageDetectionResult(
        page_type=PageType.PATIENT_SEARCH,
        confidence=confidence,
        login_fields=None,
        details=details
    )


def _detect_soap_page(
    url: str,
    title: str,
    elements: List[Dict[str, Any]]
) -> PageDetectionResult:
    """Detect if page is a SOAP notes / clinical documentation page."""
    confidence = 0.0
    details = {}

    url_lower = url.lower()
    title_lower = title.lower()

    # URL patterns for SOAP/clinical notes
    soap_patterns = [
        r'/encounter',
        r'/soap',
        r'/notes',
        r'/clinical',
        r'/documentation',
        r'/forms',
        r'form_encounter',
    ]

    for pattern in soap_patterns:
        if re.search(pattern, url_lower):
            confidence += 0.3
            details["url_match"] = pattern
            break

    # Title keywords
    soap_keywords = ['soap', 'encounter', 'note', 'clinical', 'subjective', 'objective', 'assessment', 'plan']
    for keyword in soap_keywords:
        if keyword in title_lower:
            confidence += 0.2
            details["title_match"] = keyword
            break

    # Check for SOAP-related elements
    soap_element_keywords = [
        'chief complaint', 'cc', 'hpi', 'history', 'subjective',
        'vital', 'objective', 'assessment', 'diagnosis', 'plan',
        'medication', 'treatment', 'follow'
    ]

    for el in elements:
        name_lower = (el.get("name") or "").lower()
        for keyword in soap_element_keywords:
            if keyword in name_lower:
                confidence += 0.1
                details.setdefault("matching_elements", []).append(el.get("index"))
                break
        if confidence >= 0.8:
            break

    confidence = min(confidence, 1.0)

    return PageDetectionResult(
        page_type=PageType.SOAP_NOTES,
        confidence=confidence,
        login_fields=None,
        details=details
    )


def _find_username_field(elements: List[Dict[str, Any]]) -> Optional[int]:
    """Find the username/login input field index."""
    candidates = []

    for el in elements:
        # Must be a text input or similar
        role = (el.get("role") or "").lower()
        el_type = (el.get("type") or "").lower()
        input_type = (el.get("inputType") or "").lower()

        # Skip if it's a password field
        if el_type == "password" or input_type == "password":
            continue

        # Check if it's a textbox/input type
        is_text_input = (
            role in ["textbox", "combobox"] or
            el_type in ["text", "email", ""] or
            input_type in ["text", "email", ""]
        )

        if not is_text_input:
            continue

        name_lower = (el.get("name") or "").lower()
        score = 0

        for identifier in USERNAME_IDENTIFIERS:
            if identifier in name_lower:
                score += 2
                break

        # Check element attributes if available
        el_id = (el.get("id") or "").lower()
        el_name_attr = (el.get("elementName") or "").lower()

        for identifier in USERNAME_IDENTIFIERS:
            if identifier in el_id or identifier in el_name_attr:
                score += 1
                break

        if score > 0:
            candidates.append((el.get("index"), score))

    # Return highest scoring candidate
    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0]

    # Fallback: first text input that's not a password
    for el in elements:
        role = (el.get("role") or "").lower()
        el_type = (el.get("type") or "").lower()
        input_type = (el.get("inputType") or "").lower()

        if el_type == "password" or input_type == "password":
            continue

        if role in ["textbox", "combobox"] or el_type in ["text", "email"]:
            return el.get("index")

    return None


def _find_password_field(elements: List[Dict[str, Any]]) -> Optional[int]:
    """Find the password input field index."""
    for el in elements:
        # Check type attribute
        el_type = (el.get("type") or "").lower()
        input_type = (el.get("inputType") or "").lower()

        if el_type == "password" or input_type == "password":
            return el.get("index")

        # Check name/id for password keywords
        name_lower = (el.get("name") or "").lower()
        el_id = (el.get("id") or "").lower()

        for identifier in PASSWORD_IDENTIFIERS:
            if identifier in name_lower or identifier in el_id:
                return el.get("index")

    return None


def _find_submit_button(elements: List[Dict[str, Any]]) -> Optional[int]:
    """Find the login/submit button index."""
    candidates = []

    for el in elements:
        role = (el.get("role") or "").lower()
        el_type = (el.get("type") or "").lower()
        tag = (el.get("tag") or "").lower()

        # Check if it's a button or submit input
        is_button = (
            role == "button" or
            el_type == "submit" or
            tag == "button" or
            (tag == "input" and el_type in ["submit", "button"])
        )

        if not is_button:
            continue

        name_lower = (el.get("name") or "").lower()
        score = 0

        for identifier in SUBMIT_IDENTIFIERS:
            if identifier in name_lower:
                score += 2
                break

        # Check element text/value
        el_value = (el.get("value") or "").lower()
        for identifier in SUBMIT_IDENTIFIERS:
            if identifier in el_value:
                score += 1
                break

        if score > 0:
            candidates.append((el.get("index"), score))

    # Return highest scoring candidate
    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0]

    # Fallback: any submit button
    for el in elements:
        el_type = (el.get("type") or "").lower()
        if el_type == "submit":
            return el.get("index")

    # Last fallback: any button
    for el in elements:
        role = (el.get("role") or "").lower()
        tag = (el.get("tag") or "").lower()
        if role == "button" or tag == "button":
            return el.get("index")

    return None


def should_use_deterministic_login(
    goal: str,
    url: str,
    title: str,
    elements: List[Dict[str, Any]],
    credentials: Optional[Dict[str, str]] = None
) -> bool:
    """
    Check if we should use deterministic login handling instead of LLM.

    Args:
        goal: Current goal description
        url: Current page URL
        title: Page title
        elements: Interactive elements
        credentials: Login credentials if available

    Returns:
        True if deterministic login should be used
    """
    # Need credentials for deterministic login
    if not credentials:
        return False

    # Check if goal mentions login
    goal_lower = goal.lower()
    if "login" not in goal_lower and "sign in" not in goal_lower:
        return False

    # Check if we're on a login page
    if not is_login_page(url, title, elements):
        return False

    # Check if we can find the login fields
    login_fields = get_login_field_indices(elements)
    if login_fields is None:
        return False

    return True
