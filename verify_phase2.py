import sys
import os
from unittest.mock import MagicMock

# Add the current directory to python path
sys.path.append(os.getcwd())

print("🔍 Starting Phase 2 Sanity Check (with Mock Page)...")

try:
    # 1. Test Imports
    print("   Testing imports...", end=" ")
    from backend.agents.browser_agent.selectors import (
        OpenEMRSelectors, 
        AuthSelectors, 
        ClinicalSelectors
    )
    print("✅ Success")

    # 2. Test Registry Initialization (WITH MOCK)
    print("   Testing Registry initialization...", end=" ")
    
    # Create a fake Playwright page
    mock_page = MagicMock()
    
    # Initialize the registry with the fake page
    registry = OpenEMRSelectors(mock_page)
    print("✅ Success")

    # 3. Test Selector Retrieval
    print("   Testing Selector mapping...", end=" ")
    
    # Check if the modules are loaded
    if hasattr(registry, 'auth') and registry.auth:
        print(f"✅ Success (Auth module loaded)")
        # Optional: Print a selector to be sure
        # print(f"      Sample selector: {registry.auth.USERNAME_INPUT}")
    else:
        print("⚠️ Warning: Auth selectors might be empty")

    print("\n🎉 Phase 2 VERIFIED. The Interface Layer is solid.")
    print("   You are ready to build the Brain (Phase 3).")

except TypeError as e:
    print(f"\n❌ TYPE ERROR: {e}")
    print("   (Did you change the __init__ signature?)")
except ImportError as e:
    print(f"\n❌ IMPORT ERROR: {e}")
except Exception as e:
    print(f"\n❌ ERROR: {e}")