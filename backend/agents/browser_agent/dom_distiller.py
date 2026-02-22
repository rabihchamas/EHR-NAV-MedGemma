"""
DOM Distillation: Extract actionable elements using Accessibility Tree.
Based on research: This approach achieves 73%+ accuracy WITHOUT vision models.

Key insight: Modern browser agents use accessibility trees and DOM analysis
rather than vision models for navigation. This is faster, more accurate,
and doesn't require GPU resources.
"""

from playwright.async_api import Page
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

# JavaScript to extract accessibility tree with indices
EXTRACT_ACCESSIBILITY_JS = """
() => {
    const interactiveRoles = new Set([
        'button', 'link', 'textbox', 'checkbox', 'radio',
        'combobox', 'listbox', 'menuitem', 'tab', 'switch',
        'searchbox', 'spinbutton', 'slider', 'option', 'menuitemcheckbox',
        'menuitemradio', 'gridcell', 'row', 'treeitem'
    ]);

    const interactiveSelectors = [
        'a[href]',
        'button:not([disabled])',
        'input:not([disabled]):not([type="hidden"])',
        'select:not([disabled])',
        'textarea:not([disabled])',
        '[role="button"]:not([aria-disabled="true"])',
        '[role="link"]',
        '[role="textbox"]',
        '[role="checkbox"]',
        '[role="radio"]',
        '[role="combobox"]',
        '[role="listbox"]',
        '[role="menuitem"]',
        '[role="tab"]',
        '[role="switch"]',
        '[role="option"]',
        '[onclick]',
        '[tabindex]:not([tabindex="-1"])',
        'label[for]',
        '[contenteditable="true"]'
    ];

    const elements = [];
    let index = 0;

    // Query all potentially interactive elements
    const candidates = document.querySelectorAll(interactiveSelectors.join(','));

    candidates.forEach(el => {
        // Skip invisible elements
        const rect = el.getBoundingClientRect();
        const style = window.getComputedStyle(el);

        if (rect.width === 0 || rect.height === 0) return;
        if (style.display === 'none' || style.visibility === 'hidden') return;
        if (parseFloat(style.opacity) === 0) return;

        // Check if in viewport (or reasonably close for scrolling)
        const inViewport = (
            rect.top < window.innerHeight + 100 &&
            rect.bottom > -100 &&
            rect.left < window.innerWidth + 100 &&
            rect.right > -100
        );

        if (!inViewport) return;

        // Extract element info
        const role = el.getAttribute('role') || getImplicitRole(el);

        // Get accessible name using multiple strategies
        const name = getAccessibleName(el);

        const type = el.getAttribute('type') || '';
        const value = el.value !== undefined ? el.value : (el.textContent || '').slice(0, 100);
        const required = el.hasAttribute('required') ||
                        el.getAttribute('aria-required') === 'true' ||
                        el.classList.contains('required');

        const disabled = el.hasAttribute('disabled') ||
                        el.getAttribute('aria-disabled') === 'true';

        if (disabled) return;

        elements.push({
            index: index++,
            tag: el.tagName.toLowerCase(),
            role: role,
            name: name.trim().slice(0, 100),
            type: type,
            value: (typeof value === 'string' ? value : '').slice(0, 100),
            required: required,
            placeholder: el.getAttribute('placeholder') || '',
            id: el.id || null,
            classes: (el.className || '').toString().slice(0, 100),
            href: el.getAttribute('href') || null,
            rect: {
                x: Math.round(rect.x),
                y: Math.round(rect.y),
                width: Math.round(rect.width),
                height: Math.round(rect.height),
                centerX: Math.round(rect.x + rect.width / 2),
                centerY: Math.round(rect.y + rect.height / 2)
            },
            xpath: getXPath(el),
            isInForm: !!el.closest('form'),
            formId: el.closest('form')?.id || null
        });
    });

    function getImplicitRole(el) {
        const tag = el.tagName.toLowerCase();
        const type = el.getAttribute('type');

        const roleMap = {
            'a': 'link',
            'button': 'button',
            'select': 'combobox',
            'textarea': 'textbox',
            'input': {
                'text': 'textbox',
                'email': 'textbox',
                'password': 'textbox',
                'search': 'searchbox',
                'tel': 'textbox',
                'url': 'textbox',
                'number': 'spinbutton',
                'checkbox': 'checkbox',
                'radio': 'radio',
                'submit': 'button',
                'reset': 'button',
                'button': 'button',
                'range': 'slider',
                'date': 'textbox',
                'datetime-local': 'textbox',
                'time': 'textbox'
            },
            'nav': 'navigation',
            'main': 'main',
            'header': 'banner',
            'footer': 'contentinfo',
            'aside': 'complementary',
            'form': 'form',
            'table': 'table',
            'img': 'img'
        };

        if (tag === 'input') {
            return roleMap.input[type] || 'textbox';
        }

        return roleMap[tag] || tag;
    }

    function getAccessibleName(el) {
        // Priority order for accessible name calculation

        // 1. aria-label
        if (el.getAttribute('aria-label')) {
            return el.getAttribute('aria-label');
        }

        // 2. aria-labelledby
        const labelledBy = el.getAttribute('aria-labelledby');
        if (labelledBy) {
            const labels = labelledBy.split(' ')
                .map(id => document.getElementById(id))
                .filter(Boolean)
                .map(label => label.textContent)
                .join(' ');
            if (labels) return labels;
        }

        // 3. Associated label element (for inputs)
        if (el.id) {
            const label = document.querySelector(`label[for="${el.id}"]`);
            if (label) return label.textContent;
        }

        // 4. Parent label
        const parentLabel = el.closest('label');
        if (parentLabel) {
            // Get text content excluding the input itself
            const clone = parentLabel.cloneNode(true);
            clone.querySelectorAll('input, select, textarea').forEach(e => e.remove());
            const text = clone.textContent.trim();
            if (text) return text;
        }

        // 5. Placeholder for inputs
        if (el.getAttribute('placeholder')) {
            return el.getAttribute('placeholder');
        }

        // 6. Title attribute
        if (el.getAttribute('title')) {
            return el.getAttribute('title');
        }

        // 7. Value for buttons
        if (el.getAttribute('value') && ['submit', 'reset', 'button'].includes(el.type)) {
            return el.getAttribute('value');
        }

        // 8. Name attribute (common in forms)
        if (el.getAttribute('name')) {
            return el.getAttribute('name').replace(/[_-]/g, ' ');
        }

        // 9. Inner text (limited)
        const innerText = (el.textContent || '').trim();
        if (innerText && innerText.length < 100) {
            return innerText;
        }

        // 10. ID as fallback
        if (el.id) {
            return el.id.replace(/[_-]/g, ' ');
        }

        return '';
    }

    function getXPath(el) {
        // Prefer ID-based xpath if available
        if (el.id) {
            return `//*[@id="${el.id}"]`;
        }

        // Build path from root
        const parts = [];
        let current = el;

        while (current && current.nodeType === Node.ELEMENT_NODE) {
            let idx = 1;
            let sibling = current.previousSibling;

            while (sibling) {
                if (sibling.nodeType === Node.ELEMENT_NODE &&
                    sibling.tagName === current.tagName) {
                    idx++;
                }
                sibling = sibling.previousSibling;
            }

            const tagName = current.tagName.toLowerCase();
            parts.unshift(`${tagName}[${idx}]`);
            current = current.parentNode;
        }

        return '/' + parts.join('/');
    }

    // Sort by position (top-to-bottom, left-to-right for natural tab order)
    elements.sort((a, b) => {
        const yDiff = a.rect.y - b.rect.y;
        if (Math.abs(yDiff) > 20) return yDiff;
        return a.rect.x - b.rect.x;
    });

    // Re-index after sorting
    elements.forEach((el, i) => el.index = i);

    return elements;
}
"""

# JavaScript to inject visible cursor overlay
INJECT_CURSOR_JS = """
() => {
    // Remove existing cursor if present
    const existing = document.getElementById('ai-cursor');
    if (existing) existing.remove();

    const cursor = document.createElement('div');
    cursor.id = 'ai-cursor';
    cursor.innerHTML = `
        <div style="
            width: 20px;
            height: 20px;
            background: radial-gradient(circle, rgba(255,50,50,0.95) 0%, rgba(255,50,50,0.4) 60%, transparent 100%);
            border-radius: 50%;
            position: relative;
            box-shadow: 0 0 10px rgba(255,50,50,0.5);
        ">
            <div style="
                position: absolute;
                top: 50%;
                left: 50%;
                width: 6px;
                height: 6px;
                background: white;
                border-radius: 50%;
                transform: translate(-50%, -50%);
                box-shadow: 0 0 3px rgba(0,0,0,0.3);
            "></div>
        </div>
        <div style="
            position: absolute;
            top: 28px;
            left: 10px;
            background: rgba(0,0,0,0.85);
            color: #00ff00;
            font-family: 'Courier New', monospace;
            font-size: 11px;
            padding: 3px 8px;
            border-radius: 4px;
            white-space: nowrap;
            border: 1px solid rgba(0,255,0,0.3);
            letter-spacing: 0.5px;
        " id="ai-cursor-label">AI Agent</div>
    `;
    cursor.style.cssText = `
        position: fixed;
        top: 0;
        left: 0;
        pointer-events: none;
        z-index: 2147483647;
        transition: transform 0.3s cubic-bezier(0.25, 0.46, 0.45, 0.94);
        will-change: transform;
    `;

    // Add pulse animation style
    const style = document.createElement('style');
    style.id = 'ai-cursor-style';
    style.textContent = `
        @keyframes ai-cursor-pulse {
            0% { transform: scale(1); opacity: 1; }
            50% { transform: scale(1.5); opacity: 0.7; }
            100% { transform: scale(1); opacity: 1; }
        }
        @keyframes ai-cursor-click {
            0% { box-shadow: 0 0 0 0 rgba(255,50,50,0.7); }
            100% { box-shadow: 0 0 0 20px rgba(255,50,50,0); }
        }
        #ai-cursor.clicking > div:first-child {
            animation: ai-cursor-click 0.4s ease-out;
        }
    `;
    document.head.appendChild(style);
    document.body.appendChild(cursor);

    // Define global functions for cursor control
    window.moveAICursor = (x, y, label) => {
        cursor.style.transform = `translate(${x - 10}px, ${y - 10}px)`;
        if (label !== undefined) {
            document.getElementById('ai-cursor-label').textContent = label || 'AI Agent';
        }
    };

    window.pulseAICursor = () => {
        cursor.classList.remove('clicking');
        void cursor.offsetWidth; // Trigger reflow
        cursor.classList.add('clicking');
        setTimeout(() => cursor.classList.remove('clicking'), 400);
    };

    window.hideAICursor = () => {
        cursor.style.display = 'none';
    };

    window.showAICursor = () => {
        cursor.style.display = 'block';
    };

    return true;
}
"""

# JavaScript to highlight an element temporarily
HIGHLIGHT_ELEMENT_JS = """
(xpath) => {
    try {
        const result = document.evaluate(xpath, document, null, XPathResult.FIRST_ORDERED_NODE_TYPE, null);
        const el = result.singleNodeValue;
        if (!el) return false;

        const originalOutline = el.style.outline;
        const originalOutlineOffset = el.style.outlineOffset;

        el.style.outline = '3px solid #00ff00';
        el.style.outlineOffset = '2px';

        setTimeout(() => {
            el.style.outline = originalOutline;
            el.style.outlineOffset = originalOutlineOffset;
        }, 1000);

        return true;
    } catch (e) {
        return false;
    }
}
"""


async def extract_interactive_elements(page: Page) -> List[Dict[str, Any]]:
    """
    Extract all interactive elements with their accessibility info.

    Returns indexed list of elements suitable for LLM consumption.
    Each element includes:
    - index: Unique identifier for targeting
    - tag: HTML tag name
    - role: ARIA or implicit role
    - name: Accessible name
    - type: Input type if applicable
    - value: Current value
    - required: Whether field is required
    - rect: Bounding rectangle
    - xpath: XPath selector for targeting
    """
    try:
        elements = await page.evaluate(EXTRACT_ACCESSIBILITY_JS)
        logger.debug(f"Extracted {len(elements)} interactive elements")
        return elements
    except Exception as e:
        logger.error(f"Failed to extract elements: {e}")
        return []


async def inject_cursor(page: Page) -> bool:
    """
    Inject visible AI cursor overlay into page.

    Returns True if successful.
    """
    try:
        result = await page.evaluate(INJECT_CURSOR_JS)
        logger.debug("Cursor overlay injected")
        return result
    except Exception as e:
        logger.warning(f"Failed to inject cursor: {e}")
        return False


async def move_cursor(page: Page, x: int, y: int, label: str = None) -> None:
    """
    Animate cursor to specified position.

    Args:
        page: Playwright page instance
        x: Target X coordinate
        y: Target Y coordinate
        label: Optional label to display (e.g., current action)
    """
    try:
        label_js = f", '{label}'" if label else ""
        await page.evaluate(f"window.moveAICursor && window.moveAICursor({x}, {y}{label_js})")
    except Exception as e:
        logger.debug(f"Cursor move failed (may be expected): {e}")


async def pulse_cursor(page: Page) -> None:
    """Visual feedback animation on click."""
    try:
        await page.evaluate("window.pulseAICursor && window.pulseAICursor()")
    except Exception as e:
        logger.debug(f"Cursor pulse failed (may be expected): {e}")


async def highlight_element(page: Page, xpath: str) -> bool:
    """
    Temporarily highlight an element by its xpath.

    Returns True if element was found and highlighted.
    """
    try:
        return await page.evaluate(HIGHLIGHT_ELEMENT_JS, xpath)
    except Exception as e:
        logger.debug(f"Highlight failed: {e}")
        return False


def format_elements_for_llm(elements: List[Dict[str, Any]], max_elements: int = 50) -> str:
    """
    Format elements into compact string for LLM context.

    Similar to browser-use's approach - concise but informative.

    Args:
        elements: List of element dicts from extract_interactive_elements
        max_elements: Maximum elements to include (to limit context size)

    Returns:
        Formatted string suitable for LLM prompt
    """
    if not elements:
        return "NO INTERACTIVE ELEMENTS FOUND ON PAGE"

    lines = ["INTERACTIVE ELEMENTS ON PAGE:"]
    lines.append("=" * 50)

    # Limit elements to prevent context overflow
    display_elements = elements[:max_elements]

    for el in display_elements:
        # Build descriptive string
        el_type = el.get('type') or el.get('role') or el.get('tag')
        name = el.get('name', '')
        if not name:
            name = f"[{el.get('tag', 'element')}]"

        # Truncate long names
        if len(name) > 50:
            name = name[:47] + "..."

        # Format markers
        markers = []
        if el.get('required'):
            markers.append("*REQ*")
        if el.get('value'):
            val = el['value'][:25] + "..." if len(el.get('value', '')) > 25 else el.get('value', '')
            markers.append(f"val=\"{val}\"")
        if el.get('placeholder'):
            markers.append(f"hint=\"{el['placeholder'][:20]}\"")

        markers_str = " " + " ".join(markers) if markers else ""

        lines.append(f"[{el['index']:2d}] {el_type:12s}: \"{name}\"{markers_str}")

    lines.append("=" * 50)

    if len(elements) > max_elements:
        lines.append(f"(Showing {max_elements} of {len(elements)} elements. Scroll to see more.)")
    else:
        lines.append(f"Total: {len(elements)} interactive elements")

    return "\n".join(lines)


def find_element_by_name(elements: List[Dict], name_pattern: str) -> List[Dict]:
    """
    Find elements matching a name pattern (case-insensitive).

    Useful for finding specific fields by label.
    """
    pattern_lower = name_pattern.lower()
    return [
        el for el in elements
        if pattern_lower in el.get('name', '').lower() or
           pattern_lower in el.get('placeholder', '').lower() or
           pattern_lower in el.get('id', '').lower()
    ]


def find_element_by_role(elements: List[Dict], role: str) -> List[Dict]:
    """Find elements with specific role."""
    return [el for el in elements if el.get('role') == role]


def get_form_fields(elements: List[Dict], form_id: str = None) -> List[Dict]:
    """Get all form fields, optionally filtered by form ID."""
    if form_id:
        return [el for el in elements if el.get('formId') == form_id and el.get('isInForm')]
    return [el for el in elements if el.get('isInForm')]


def compute_page_hash(elements: List[Dict[str, Any]]) -> str:
    """
    Compute hash of page state from interactive elements.

    Used for detecting whether an action actually changed the page.
    Compares hash before and after action to detect stuck loops.

    Args:
        elements: List of interactive elements from extract_interactive_elements

    Returns:
        12-character hash string representing page state
    """
    import hashlib

    if not elements:
        return "empty"

    parts = []
    for el in elements[:50]:  # Limit to first 50 elements for performance
        part = f"{el.get('index')}|{el.get('role')}|{el.get('name')}|{el.get('value')}"
        parts.append(part)

    return hashlib.md5("\n".join(parts).encode()).hexdigest()[:12]
