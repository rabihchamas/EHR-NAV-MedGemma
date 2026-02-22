#!/usr/bin/env python3
"""
EHR-Nav System Test Script

Tests the clinical pipeline and browser agent with sample data.
Run this to verify the system is working correctly.
"""

import asyncio
import json
import requests
import sys

API_BASE = "http://localhost:8000"

# Sample clinical transcript
SAMPLE_TRANSCRIPT = """
Doctor: Good morning, how can I help you today?

Patient: Hi doctor, I've been having a really bad headache for the past three days. It's been really persistent and nothing seems to help.

Doctor: I'm sorry to hear that. Can you describe the headache for me? Where is it located and what does it feel like?

Patient: It's mostly on the right side of my head, kind of throbbing. Sometimes it moves to behind my eyes. The pain is about 7 out of 10.

Doctor: And have you noticed anything that makes it better or worse?

Patient: It's definitely worse in the morning when I wake up, and bright lights bother me a lot. I've also felt a bit nauseous a few times.

Doctor: Any fever, neck stiffness, or vision changes?

Patient: No fever. My neck is fine. My vision seems okay, just the light sensitivity.

Doctor: Let me check your vitals. Blood pressure is 128 over 82, heart rate 76, temperature is normal at 98.6. Let me examine you... pupils are equal and reactive, no signs of meningismus.

Based on what you're telling me and my examination, this seems consistent with a tension-type headache, possibly migraine without aura given the photophobia and nausea.

Patient: Is that serious?

Doctor: It's not typically dangerous, but it can be very uncomfortable. I'd recommend starting with ibuprofen 400mg as needed for pain, not more than 3 times daily. Try to avoid bright lights and get regular sleep. Keep a headache diary to identify triggers.

Patient: Okay, and when should I come back?

Doctor: If the headaches don't improve within a week, or if they get worse, develop fever, or you have any new neurological symptoms, please come back immediately. Otherwise, let's follow up in two weeks.

Patient: Thank you, doctor.
"""


def test_health():
    """Test API health endpoint."""
    print("Testing API health...")
    try:
        response = requests.get(f"{API_BASE}/health")
        if response.status_code == 200:
            print("  API is healthy")
            return True
        else:
            print(f"  API returned status {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("  Cannot connect to API. Is the backend running?")
        return False


def test_status():
    """Test system status endpoint."""
    print("Testing system status...")
    try:
        response = requests.get(f"{API_BASE}/status")
        data = response.json()
        print(f"  Model status: {data.get('model_status', {})}")
        print(f"  Has transcript: {data.get('has_transcript')}")
        print(f"  Has note: {data.get('has_note')}")
        return True
    except Exception as e:
        print(f"  Error: {e}")
        return False


def test_clinical_analysis():
    """Test clinical analysis with sample transcript."""
    print("\nTesting clinical analysis (this may take a moment)...")
    try:
        response = requests.post(
            f"{API_BASE}/analyze",
            data={"transcript": SAMPLE_TRANSCRIPT}
        )

        if response.status_code != 200:
            print(f"  Error: {response.status_code} - {response.text}")
            return False

        data = response.json()
        note = data.get("note", {})

        print("  Clinical note generated successfully!")
        print(f"\n  Chief Complaint: {note.get('patient_info', {}).get('chief_complaint', 'N/A')}")
        print(f"  Assessment: {note.get('assessment', {}).get('primary_diagnosis', 'N/A')}")

        if note.get("flags"):
            print(f"  Flags: {note['flags']}")

        if note.get("plan", {}).get("medications"):
            print(f"  Medications: {note['plan']['medications']}")

        validation = data.get("validation", {})
        if validation:
            print(f"\n  Validation: {'VALID' if validation.get('valid') else 'INCOMPLETE'}")
            if validation.get("missing_fields"):
                print(f"  Missing: {validation['missing_fields']}")

        return True

    except requests.exceptions.ConnectionError:
        print("  Cannot connect to API. Is the backend running?")
        return False
    except Exception as e:
        print(f"  Error: {e}")
        return False


def test_browser():
    """Test browser automation (quick test)."""
    print("\nTesting browser automation...")
    try:
        response = requests.post(
            f"{API_BASE}/test-browser",
            data={"url": "http://localhost/openemr"}
        )

        if response.status_code != 200:
            print(f"  Browser test failed: {response.status_code}")
            return False

        data = response.json()
        print(f"  Browser test successful!")
        print(f"  Page title: {data.get('page_title', 'N/A')}")
        return True

    except requests.exceptions.ConnectionError:
        print("  Cannot connect to API")
        return False
    except Exception as e:
        print(f"  Error: {e}")
        return False


def main():
    """Run all tests."""
    print("=" * 50)
    print("       EHR-Nav System Test")
    print("=" * 50)
    print()

    results = {
        "API Health": test_health(),
        "System Status": test_status(),
    }

    # Only run analysis test if API is healthy
    if results["API Health"]:
        results["Clinical Analysis"] = test_clinical_analysis()
        results["Browser Test"] = test_browser()

    print("\n" + "=" * 50)
    print("       Test Results")
    print("=" * 50)

    all_passed = True
    for test_name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {test_name}: {status}")
        if not passed:
            all_passed = False

    print()
    if all_passed:
        print("All tests passed!")
        return 0
    else:
        print("Some tests failed. Check the output above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
