"""
Playwright configuration for visible browser automation.
"""

BROWSER_CONFIG = {
    "headless": False,  # MUST be visible for demo
    "slow_mo": 50,      # Slow down actions for visibility
    "args": [
        "--disable-blink-features=AutomationControlled",
        "--window-position=960,0",  # Right side of screen
        "--window-size=1280,800",
    ]
}

VIEWPORT_CONFIG = {
    "width": 1280,
    "height": 800
}

GHOST_CURSOR_CONFIG = {
    "visible": True,
    "color": "rgba(255, 0, 0, 0.8)",
    "size": 20,
    "move_duration": 300,  # ms for cursor travel
}
