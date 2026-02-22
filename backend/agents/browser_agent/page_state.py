"""
Boolean Page State Detection for OpenEMR Navigation.

This module provides deterministic boolean page detection functions for the state
machine to identify which page the agent is currently on. Uses multi-signal
detection (URL + title + DOM elements) with confidence thresholds for reliable
page state identification.

Key features:
- Multi-signal detection approach (URL 30%, title 20%, DOM 50%)
- Frame-aware functions with optional frame parameter
- Waits for domcontentloaded before checking
- Confidence threshold of 0.6 for positive detection
- Logging for debugging confidence scores

Page States Covered:
- PAGE-01: Login page
- PAGE-02: Dashboard (post-login)
- PAGE-03: Patient search interface
- PAGE-04: Empty search results
- PAGE-05: Create patient form
- PAGE-06: Patient summary/demographics
- PAGE-07: SOAP note editor
"""

import re
import logging
from enum import Enum
from typing import Optional, Union

from playwright.async_api import Page, Frame

logger = logging.getLogger(__name__)


class PageState(Enum):
    """Valid page states for the OpenEMR navigation state machine."""
    LOGIN = "login"
    DASHBOARD = "dashboard"
    PATIENT_SEARCH = "patient_search"
    SEARCH_RESULTS_EMPTY = "search_results_empty"
    CREATE_PATIENT = "create_patient"
    PATIENT_SUMMARY = "patient_summary"
    SOAP_EDITOR = "soap_editor"
    DUPLICATE_CHECK = "duplicate_check"
    UNKNOWN = "unknown"


# URL patterns for each page type
LOGIN_URL_PATTERNS = [
    r'/login',
    r'/interface/login',
    r'index\.php',
    r'/auth',
    r'/signin',
]

DASHBOARD_URL_PATTERNS = [
    r'/main/',
    r'/interface/main',
    r'main_screen\.php',
    r'/dashboard',
]

PATIENT_SEARCH_URL_PATTERNS = [
    r'/patient',
    r'/search',
    r'/find',
    r'patient_search',
    r'finder',
    r'add_patient',
]

CREATE_PATIENT_URL_PATTERNS = [
    r'/new_patient',
    r'/add_patient',
    r'/demographics',
    r'mode=new',
    r'new_comprehensive',
]

PATIENT_SUMMARY_URL_PATTERNS = [
    r'/demographics',
    r'/patient_summary',
    r'pid=',
    r'patient_data',
]

SOAP_URL_PATTERNS = [
    r'/encounter',
    r'/soap',
    r'/form_encounter',
    r'/clinical',
    r'forms\.php',
]


async def is_login_page(page: Page, frame: Optional[Frame] = None) -> bool:
    """
    Detect if the current page is a login page (PAGE-01).

    Uses multi-signal detection:
    - URL pattern matching (30% weight)
    - Title keywords (20% weight)
    - Password input presence (50% weight - strongest signal)

    Args:
        page: The Playwright Page object
        frame: Optional Frame object for frame-aware detection

    Returns:
        True if confidence >= 0.6
    """
    target = frame if frame else page

    try:
        await page.wait_for_load_state("domcontentloaded", timeout=1500)
    except Exception as e:
        logger.debug(f"is_login_page: wait_for_load_state timeout: {e}")

    confidence = 0.0
    url = page.url.lower()

    try:
        title = (await page.title()).lower()
    except Exception:
        title = ""

    # Signal 1: URL pattern (30% weight)
    for pattern in LOGIN_URL_PATTERNS:
        if re.search(pattern, url):
            confidence += 0.3
            logger.debug(f"is_login_page: URL match '{pattern}' +0.3 -> {confidence}")
            break

    # Signal 2: Title keywords (20% weight)
    title_keywords = ['login', 'sign in', 'signin', 'openemr login', 'log in']
    for keyword in title_keywords:
        if keyword in title:
            confidence += 0.2
            logger.debug(f"is_login_page: title match '{keyword}' +0.2 -> {confidence}")
            break

    # Signal 3: Password input present (50% weight - strongest signal)
    try:
        password_count = await target.locator('input[type="password"]').count()
        if password_count > 0:
            confidence += 0.5
            logger.debug(f"is_login_page: password input found +0.5 -> {confidence}")
    except Exception as e:
        logger.debug(f"is_login_page: error checking password input: {e}")

    result = confidence >= 0.6
    logger.debug(f"is_login_page: final confidence={confidence:.2f}, result={result}")
    return result


async def is_dashboard(page: Page, frame: Optional[Frame] = None) -> bool:
    """
    Detect if the current page is the main dashboard after login (PAGE-02).

    Uses multi-signal detection:
    - URL pattern matching (30% weight)
    - Title keywords (20% weight)
    - Navigation menu present, no password input, user menu present (50% weight)

    Args:
        page: The Playwright Page object
        frame: Optional Frame object for frame-aware detection

    Returns:
        True if confidence >= 0.6
    """
    target = frame if frame else page

    try:
        await page.wait_for_load_state("domcontentloaded", timeout=1500)
    except Exception as e:
        logger.debug(f"is_dashboard: wait_for_load_state timeout: {e}")

    confidence = 0.0
    url = page.url.lower()

    try:
        title = (await page.title()).lower()
    except Exception:
        title = ""

    # Signal 1: URL pattern (30% weight)
    for pattern in DASHBOARD_URL_PATTERNS:
        if re.search(pattern, url):
            confidence += 0.3
            logger.debug(f"is_dashboard: URL match '{pattern}' +0.3 -> {confidence}")
            break

    # Signal 2: Title keywords (20% weight)
    title_keywords = ['openemr', 'dashboard', 'main', 'home']
    for keyword in title_keywords:
        if keyword in title:
            confidence += 0.2
            logger.debug(f"is_dashboard: title match '{keyword}' +0.2 -> {confidence}")
            break

    # Signal 3: DOM elements (50% weight)
    dom_score = 0.0
    try:
        # Check for NO password input (important - excludes login page)
        password_count = await target.locator('input[type="password"]').count()
        if password_count == 0:
            dom_score += 0.15
            logger.debug(f"is_dashboard: no password input +0.15")

        # Check for navigation menu
        nav_selectors = [
            'nav', '[role="navigation"]', '.navbar', '#navigation',
            '.menu', '.nav-menu', '#menu', '.mainmenu'
        ]
        for selector in nav_selectors:
            try:
                nav_count = await target.locator(selector).count()
                if nav_count > 0:
                    dom_score += 0.2
                    logger.debug(f"is_dashboard: nav element '{selector}' found +0.2")
                    break
            except Exception:
                continue

        # Check for user menu / logout link
        logout_selectors = [
            'text=/logout/i', 'text=/sign out/i', '[aria-label*="logout"]',
            'a[href*="logout"]', '.user-menu', '#logout', '.logout'
        ]
        for selector in logout_selectors:
            try:
                logout_count = await target.locator(selector).count()
                if logout_count > 0:
                    dom_score += 0.15
                    logger.debug(f"is_dashboard: logout element '{selector}' found +0.15")
                    break
            except Exception:
                continue

        confidence += min(dom_score, 0.5)
        logger.debug(f"is_dashboard: DOM score={dom_score:.2f}, added={min(dom_score, 0.5):.2f} -> {confidence}")
    except Exception as e:
        logger.debug(f"is_dashboard: error checking DOM elements: {e}")

    result = confidence >= 0.6
    logger.debug(f"is_dashboard: final confidence={confidence:.2f}, result={result}")
    return result


async def is_patient_search(page: Page, frame: Optional[Frame] = None) -> bool:
    """
    Detect if the current page is a patient search interface (PAGE-03).

    Uses multi-signal detection with lower threshold (0.5) since this is a common destination.
    - URL pattern matching (30% weight)
    - Title keywords (20% weight)
    - Search input elements (50% weight)

    Args:
        page: The Playwright Page object
        frame: Optional Frame object for frame-aware detection

    Returns:
        True if confidence >= 0.5
    """
    target = frame if frame else page

    try:
        await page.wait_for_load_state("domcontentloaded", timeout=1500)
    except Exception as e:
        logger.debug(f"is_patient_search: wait_for_load_state timeout: {e}")

    confidence = 0.0
    url = page.url.lower()

    try:
        title = (await page.title()).lower()
    except Exception:
        title = ""

    # Signal 1: URL pattern (30% weight)
    for pattern in PATIENT_SEARCH_URL_PATTERNS:
        if re.search(pattern, url):
            confidence += 0.3
            logger.debug(f"is_patient_search: URL match '{pattern}' +0.3 -> {confidence}")
            break

    # Signal 2: Title keywords (20% weight)
    title_keywords = ['patient', 'search', 'find', 'lookup']
    for keyword in title_keywords:
        if keyword in title:
            confidence += 0.2
            logger.debug(f"is_patient_search: title match '{keyword}' +0.2 -> {confidence}")
            break

    # Signal 3: Search input elements (50% weight)
    try:
        search_selectors = [
            'input[name*="search"]',
            'input[name*="patient"]',
            'input[name*="name"]',
            'input[name*="mrn"]',
            'input[name*="fname"]',
            'input[name*="lname"]',
            'input[placeholder*="search" i]',
            'input[placeholder*="patient" i]',
            '[role="searchbox"]',
        ]

        for selector in search_selectors:
            try:
                count = await target.locator(selector).count()
                if count > 0:
                    confidence += 0.5
                    logger.debug(f"is_patient_search: search element '{selector}' found +0.5 -> {confidence}")
                    break
            except Exception:
                continue
    except Exception as e:
        logger.debug(f"is_patient_search: error checking search elements: {e}")

    result = confidence >= 0.5
    logger.debug(f"is_patient_search: final confidence={confidence:.2f}, result={result}")
    return result


async def is_search_results_empty(page: Page, frame: Optional[Frame] = None) -> bool:
    """
    Detect if search results are empty (PAGE-04).

    IMPORTANT: Waits for networkidle to avoid false positives during loading.
    Checks for loading indicators before making determination.

    Detection signals:
    - "no results", "no patients found", "0 results" text
    - Empty result table (0 rows)
    - No-results message element present

    Args:
        page: The Playwright Page object
        frame: Optional Frame object for frame-aware detection

    Returns:
        True if both signals indicate empty (no results text OR empty table)
    """
    target = frame if frame else page

    # Wait for network to settle to avoid false positives during load
    try:
        await page.wait_for_load_state("networkidle", timeout=2000)
        logger.debug("is_search_results_empty: networkidle reached")
    except Exception as e:
        logger.debug(f"is_search_results_empty: networkidle timeout: {e}")

    # Check for loading indicators - if present, wait for them to disappear
    loading_selectors = ['.loading', '.spinner', '[class*="loading"]', '[class*="spinner"]']
    for selector in loading_selectors:
        try:
            loader_count = await target.locator(selector).count()
            if loader_count > 0:
                logger.debug(f"is_search_results_empty: loader '{selector}' present, waiting...")
                try:
                    await target.locator(selector).first.wait_for(state="hidden", timeout=3000)
                    logger.debug(f"is_search_results_empty: loader hidden")
                except Exception:
                    logger.debug(f"is_search_results_empty: loader wait timeout")
                break
        except Exception:
            continue

    # Check for "no results" text patterns
    no_results_patterns = [
        'no results',
        'no patients found',
        'no patients',
        'no matches',
        '0 results',
        'nothing found',
        'no records',
        'no data',
    ]

    has_no_results_text = False
    try:
        text_content = await target.locator('body').inner_text()
        text_lower = text_content.lower()

        for pattern in no_results_patterns:
            if pattern in text_lower:
                has_no_results_text = True
                logger.debug(f"is_search_results_empty: no-results text '{pattern}' found")
                break
    except Exception as e:
        logger.debug(f"is_search_results_empty: error getting text content: {e}")

    # Check for empty result table
    has_empty_table = False
    try:
        # Look for result table rows (excluding header rows)
        result_selectors = [
            'table tbody tr',
            '.result-item',
            '.patient-row',
            '[class*="result"]',
            'table tr:not(:first-child)',
        ]

        for selector in result_selectors:
            try:
                count = await target.locator(selector).count()
                # If we find a result container but it has 0 items, it's empty
                if count == 0:
                    has_empty_table = True
                    logger.debug(f"is_search_results_empty: empty table detected ('{selector}' count=0)")
                elif count > 0:
                    # Found results, so not empty
                    has_empty_table = False
                    logger.debug(f"is_search_results_empty: results found ('{selector}' count={count})")
                    break
            except Exception:
                continue
    except Exception as e:
        logger.debug(f"is_search_results_empty: error checking table: {e}")

    # Both signals should indicate empty for confidence
    result = has_no_results_text or has_empty_table
    logger.debug(f"is_search_results_empty: no_results_text={has_no_results_text}, empty_table={has_empty_table}, result={result}")
    return result


async def is_create_patient_form(page: Page, frame: Optional[Frame] = None) -> bool:
    """
    Detect if the current page is a new patient creation form (PAGE-05).

    Uses multi-signal detection:
    - URL pattern matching (30% weight)
    - Title keywords (20% weight)
    - Patient form fields present (50% weight)

    Args:
        page: The Playwright Page object
        frame: Optional Frame object for frame-aware detection

    Returns:
        True if confidence >= 0.6
    """
    target = frame if frame else page

    try:
        await page.wait_for_load_state("domcontentloaded", timeout=1500)
    except Exception as e:
        logger.debug(f"is_create_patient_form: wait_for_load_state timeout: {e}")

    confidence = 0.0
    url = page.url.lower()

    try:
        title = (await page.title()).lower()
    except Exception:
        title = ""

    # Signal 1: URL pattern (30% weight)
    for pattern in CREATE_PATIENT_URL_PATTERNS:
        if re.search(pattern, url):
            confidence += 0.3
            logger.debug(f"is_create_patient_form: URL match '{pattern}' +0.3 -> {confidence}")
            break

    # Signal 2: Title keywords (20% weight)
    title_keywords = ['new patient', 'add patient', 'create', 'registration', 'demographics']
    for keyword in title_keywords:
        if keyword in title:
            confidence += 0.2
            logger.debug(f"is_create_patient_form: title match '{keyword}' +0.2 -> {confidence}")
            break

    # Signal 3: Patient form fields (50% weight)
    dom_score = 0.0
    try:
        # Check for required patient fields
        patient_field_selectors = [
            ('input[name*="fname"]', 0.15),
            ('input[name*="lname"]', 0.15),
            ('input[name*="DOB"]', 0.1),
            ('input[name*="sex"]', 0.05),
            ('select[name*="sex"]', 0.05),
        ]

        for selector, weight in patient_field_selectors:
            try:
                count = await target.locator(selector).count()
                if count > 0:
                    dom_score += weight
                    logger.debug(f"is_create_patient_form: field '{selector}' found +{weight}")
            except Exception:
                continue

        # Check for Add/Save button
        button_selectors = [
            'button:has-text("Add")',
            'button:has-text("Save")',
            'input[type="submit"][value*="Add" i]',
            'input[type="submit"][value*="Save" i]',
            'button:has-text("Create")',
        ]

        for selector in button_selectors:
            try:
                count = await target.locator(selector).count()
                if count > 0:
                    dom_score += 0.1
                    logger.debug(f"is_create_patient_form: button '{selector}' found +0.1")
                    break
            except Exception:
                continue

        confidence += min(dom_score, 0.5)
        logger.debug(f"is_create_patient_form: DOM score={dom_score:.2f}, added={min(dom_score, 0.5):.2f} -> {confidence}")
    except Exception as e:
        logger.debug(f"is_create_patient_form: error checking form fields: {e}")

    result = confidence >= 0.6
    logger.debug(f"is_create_patient_form: final confidence={confidence:.2f}, result={result}")
    return result


async def is_patient_summary(page: Page, frame: Optional[Frame] = None) -> bool:
    """
    Detect if the current page is a patient summary/demographics view (PAGE-06).

    Uses multi-signal detection:
    - URL pattern matching (30% weight)
    - Title keywords (20% weight)
    - Patient banner and demographics elements (50% weight)

    Args:
        page: The Playwright Page object
        frame: Optional Frame object for frame-aware detection

    Returns:
        True if confidence >= 0.6
    """
    target = frame if frame else page

    try:
        await page.wait_for_load_state("domcontentloaded", timeout=1500)
    except Exception as e:
        logger.debug(f"is_patient_summary: wait_for_load_state timeout: {e}")

    confidence = 0.0
    url = page.url.lower()

    try:
        title = (await page.title()).lower()
    except Exception:
        title = ""

    # Signal 1: URL pattern (30% weight)
    for pattern in PATIENT_SUMMARY_URL_PATTERNS:
        if re.search(pattern, url):
            confidence += 0.3
            logger.debug(f"is_patient_summary: URL match '{pattern}' +0.3 -> {confidence}")
            break

    # Signal 2: Title keywords (20% weight)
    title_keywords = ['demographics', 'summary', 'patient']
    for keyword in title_keywords:
        if keyword in title:
            confidence += 0.2
            logger.debug(f"is_patient_summary: title match '{keyword}' +0.2 -> {confidence}")
            break

    # Signal 3: Patient banner and demographics elements (50% weight)
    dom_score = 0.0
    try:
        # Check for patient banner
        banner_selectors = [
            '.patient_banner',
            '.patient-banner',
            '#patient-name',
            '#patientBanner',
            '[class*="patient-header"]',
            '[class*="patientHeader"]',
        ]

        for selector in banner_selectors:
            try:
                count = await target.locator(selector).count()
                if count > 0:
                    dom_score += 0.25
                    logger.debug(f"is_patient_summary: banner '{selector}' found +0.25")
                    break
            except Exception:
                continue

        # Check for demographics section
        demographics_selectors = [
            '.demographics',
            '#demographics',
            '[class*="demographics"]',
            'table.demographics',
            '.patient-info',
            '#patient-info',
        ]

        for selector in demographics_selectors:
            try:
                count = await target.locator(selector).count()
                if count > 0:
                    dom_score += 0.25
                    logger.debug(f"is_patient_summary: demographics '{selector}' found +0.25")
                    break
            except Exception:
                continue

        confidence += min(dom_score, 0.5)
        logger.debug(f"is_patient_summary: DOM score={dom_score:.2f}, added={min(dom_score, 0.5):.2f} -> {confidence}")
    except Exception as e:
        logger.debug(f"is_patient_summary: error checking DOM elements: {e}")

    result = confidence >= 0.6
    logger.debug(f"is_patient_summary: final confidence={confidence:.2f}, result={result}")
    return result


async def is_soap_editor(page: Page, frame: Optional[Frame] = None) -> bool:
    """
    Detect if the current page is a SOAP note editor form (PAGE-07).

    Uses multi-signal detection:
    - URL pattern matching (30% weight)
    - Title keywords (20% weight)
    - SOAP form fields presence (50% weight, each field adds confidence)

    Args:
        page: The Playwright Page object
        frame: Optional Frame object for frame-aware detection

    Returns:
        True if confidence >= 0.6
    """
    target = frame if frame else page

    try:
        await page.wait_for_load_state("domcontentloaded", timeout=1500)
    except Exception as e:
        logger.debug(f"is_soap_editor: wait_for_load_state timeout: {e}")

    confidence = 0.0
    url = page.url.lower()

    try:
        title = (await page.title()).lower()
    except Exception:
        title = ""

    # Signal 1: URL pattern (30% weight)
    for pattern in SOAP_URL_PATTERNS:
        if re.search(pattern, url):
            confidence += 0.3
            logger.debug(f"is_soap_editor: URL match '{pattern}' +0.3 -> {confidence}")
            break

    # Signal 2: Title keywords (20% weight)
    title_keywords = ['soap', 'encounter', 'note', 'clinical']
    for keyword in title_keywords:
        if keyword in title:
            confidence += 0.2
            logger.debug(f"is_soap_editor: title match '{keyword}' +0.2 -> {confidence}")
            break

    # Signal 3: SOAP form fields (50% weight)
    # Each SOAP field found adds confidence
    soap_fields = [
        'subjective',
        'objective',
        'assessment',
        'plan',
        'chief_complaint',
        'cc',
        'hpi',
    ]

    dom_score = 0.0
    try:
        for field in soap_fields:
            selectors = [
                f'textarea[name*="{field}"]',
                f'input[name*="{field}"]',
                f'[id*="{field}"]',
                f'[class*="{field}"]',
            ]

            for selector in selectors:
                try:
                    count = await target.locator(selector).count()
                    if count > 0:
                        dom_score += 0.15
                        logger.debug(f"is_soap_editor: field '{field}' found via '{selector}' +0.15")
                        break
                except Exception:
                    continue

            # Cap at 0.5 for DOM score
            if dom_score >= 0.5:
                break

        confidence += min(dom_score, 0.5)
        logger.debug(f"is_soap_editor: DOM score={dom_score:.2f}, added={min(dom_score, 0.5):.2f} -> {confidence}")
    except Exception as e:
        logger.debug(f"is_soap_editor: error checking SOAP fields: {e}")

    result = confidence >= 0.6
    logger.debug(f"is_soap_editor: final confidence={confidence:.2f}, result={result}")
    return result


async def detect_page_state(page: Page, frame: Optional[Frame] = None) -> str:
    """
    Master detection function that identifies the current page state.

    When a content frame is provided, uses the frame's URL for fast-path
    classification (avoids expensive DOM checks against the wrong context).
    Falls back to full multi-signal detection on the frame's DOM.

    Args:
        page: The Playwright Page object
        frame: Optional Frame object for frame-aware detection

    Returns:
        String representation of the page state:
        "LOGIN", "DASHBOARD", "PATIENT_SEARCH", "SEARCH_RESULTS_EMPTY",
        "CREATE_PATIENT", "PATIENT_SUMMARY", "SOAP_EDITOR", or "UNKNOWN"
    """
    # Hash-routing fast-path (mock EHR uses #login, #dashboard, etc.)
    url = page.url
    if '#' in url:
        hash_part = url.split('#', 1)[1].lower().replace('-', '_')
        _HASH_TO_STATE = {
            'login': 'LOGIN', 'dashboard': 'DASHBOARD',
            'patient_search': 'PATIENT_SEARCH', 'duplicate_check': 'DUPLICATE_CHECK',
            'patient_summary': 'PATIENT_SUMMARY', 'encounter': 'ENCOUNTER',
            'soap_entry': 'SOAP_EDITOR', 'success': 'SUCCESS',
        }
        if hash_part in _HASH_TO_STATE:
            logger.info(f"detect_page_state: hash fast-path #{hash_part} -> {_HASH_TO_STATE[hash_part]}")
            return _HASH_TO_STATE[hash_part]

    # Fast-path: if a content frame is provided, classify by its URL first.
    # This avoids running 7 expensive is_*() checks against main_screen.php
    # which always looks like DASHBOARD.
    if frame and frame != page.main_frame:
        frame_url = frame.url.lower()
        logger.debug(f"detect_page_state: frame fast-path for url={frame_url[:80]}")

        # Login page is always in the main frame, not a content frame
        if "login" in frame_url:
            logger.info("detect_page_state: frame detected LOGIN")
            return PageState.LOGIN.value.upper()

        # Duplicate check popup (appears after clicking "Create New Patient")
        if "new_search_popup" in frame_url or "duplicate" in frame_url:
            logger.info("detect_page_state: frame detected DUPLICATE_CHECK")
            return PageState.DUPLICATE_CHECK.value.upper()

        if "new/new.php" in frame_url or "add_patient" in frame_url:
            # This is the patient search/create combined page
            # Check DOM to distinguish search vs create vs empty results
            try:
                target = frame
                # Check for fname/lname inputs (patient search form)
                fname = await target.locator('input[name="fname"], input[name="form_fname"]').count()
                if fname > 0:
                    logger.info("detect_page_state: frame detected PATIENT_SEARCH")
                    return PageState.PATIENT_SEARCH.value.upper()
            except Exception:
                pass
            logger.info("detect_page_state: frame detected PATIENT_SEARCH (by URL)")
            return PageState.PATIENT_SEARCH.value.upper()

        if "demographics" in frame_url or "patient_summary" in frame_url:
            logger.info("detect_page_state: frame detected PATIENT_SUMMARY")
            return PageState.PATIENT_SUMMARY.value.upper()

        if "new_comprehensive" in frame_url or "mode=new" in frame_url:
            logger.info("detect_page_state: frame detected CREATE_PATIENT")
            return PageState.CREATE_PATIENT.value.upper()

        if "encounter" in frame_url or "forms" in frame_url or "soap" in frame_url:
            logger.info("detect_page_state: frame detected SOAP_EDITOR")
            return PageState.SOAP_EDITOR.value.upper()

        # Frame URL doesn't match known patterns — fall through to DOM detection
        logger.debug("detect_page_state: frame URL not recognized, trying DOM detection")

    logger.debug(f"detect_page_state: starting detection for URL={page.url}")

    # Check in priority order - LOGIN first to avoid accidental actions

    # 1. Login page (highest priority)
    if await is_login_page(page, frame):
        logger.info(f"detect_page_state: detected LOGIN")
        return PageState.LOGIN.value.upper()

    # 2. SOAP editor (check before dashboard since it's a specific form)
    if await is_soap_editor(page, frame):
        logger.info(f"detect_page_state: detected SOAP_EDITOR")
        return PageState.SOAP_EDITOR.value.upper()

    # 3. Create patient form
    if await is_create_patient_form(page, frame):
        logger.info(f"detect_page_state: detected CREATE_PATIENT")
        return PageState.CREATE_PATIENT.value.upper()

    # 4. Patient summary
    if await is_patient_summary(page, frame):
        logger.info(f"detect_page_state: detected PATIENT_SUMMARY")
        return PageState.PATIENT_SUMMARY.value.upper()

    # 5. Dashboard (check BEFORE patient search — dashboard DOM can falsely
    #    trigger is_patient_search because it contains generic input elements)
    if await is_dashboard(page, frame):
        logger.info(f"detect_page_state: detected DASHBOARD")
        return PageState.DASHBOARD.value.upper()

    # 6. Patient search
    if await is_patient_search(page, frame):
        # Check if results are empty
        if await is_search_results_empty(page, frame):
            logger.info(f"detect_page_state: detected SEARCH_RESULTS_EMPTY")
            return PageState.SEARCH_RESULTS_EMPTY.value.upper()
        logger.info(f"detect_page_state: detected PATIENT_SEARCH")
        return PageState.PATIENT_SEARCH.value.upper()

    # 7. Unknown state
    logger.info(f"detect_page_state: detected UNKNOWN")
    return PageState.UNKNOWN.value.upper()


# Module exports
__all__ = [
    "PageState",
    "is_login_page",
    "is_dashboard",
    "is_patient_search",
    "is_search_results_empty",
    "is_create_patient_form",
    "is_patient_summary",
    "is_soap_editor",
    "detect_page_state",
]
