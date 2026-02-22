"""
OpenEMR field mappings and validation.

Maps clinical note structure to OpenEMR form fields, handling various
labeling conventions used in different OpenEMR installations.
"""

from typing import Optional, Dict, List, Any
import logging

logger = logging.getLogger(__name__)

# Common field labels in OpenEMR (may vary by installation/configuration)
# Each key is our standard field name, value is list of possible labels
OPENEMR_FIELD_MAPPINGS = {
    # Patient demographics
    "patient_name": [
        "Patient Name", "Name", "Patient", "Full Name",
        "Patient's Name", "Client Name"
    ],
    "date_of_birth": [
        "DOB", "Date of Birth", "Birth Date", "Birthdate",
        "Date Of Birth", "Birthday"
    ],
    "gender": [
        "Sex", "Gender", "Biological Sex"
    ],
    "mrn": [
        "MRN", "Medical Record Number", "Patient ID", "Record Number",
        "Chart Number", "ID", "External ID"
    ],
    "ssn": [
        "SSN", "Social Security", "SS#"
    ],
    "phone": [
        "Phone", "Phone Number", "Telephone", "Contact Number",
        "Primary Phone", "Cell Phone", "Mobile"
    ],
    "address": [
        "Address", "Street Address", "Street", "Address Line 1"
    ],

    # Encounter fields
    "encounter_date": [
        "Date of Service", "Encounter Date", "Visit Date", "Date",
        "Service Date", "DOS", "Visit"
    ],
    "provider": [
        "Provider", "Physician", "Clinician", "Doctor",
        "Attending", "Attending Physician", "Seen By"
    ],
    "facility": [
        "Facility", "Location", "Clinic", "Office", "Site"
    ],
    "visit_type": [
        "Visit Type", "Encounter Type", "Type of Visit", "Reason for Visit Type"
    ],

    # Chief Complaint / HPI
    "chief_complaint": [
        "Chief Complaint", "Reason for Visit", "CC", "Presenting Complaint",
        "Presenting Problem", "Reason For Visit", "Chief complaint",
        "Complaint", "Main Concern", "Primary Concern"
    ],
    "history_present_illness": [
        "HPI", "History of Present Illness", "Present Illness",
        "History Of Present Illness", "History", "Present History",
        "Narrative", "Clinical History"
    ],

    # Review of Systems
    "review_of_systems": [
        "ROS", "Review of Systems", "Review Of Systems",
        "Systems Review", "Constitutional Review"
    ],

    # History
    "past_medical_history": [
        "PMH", "Past Medical History", "Medical History",
        "Past History", "Previous Medical History", "PMHx"
    ],
    "past_surgical_history": [
        "PSH", "Past Surgical History", "Surgical History",
        "Previous Surgeries", "PSHx"
    ],
    "family_history": [
        "FH", "Family History", "FHx", "Family Medical History"
    ],
    "social_history": [
        "SH", "Social History", "SHx", "Social Hx"
    ],

    # Medications and Allergies
    "medications": [
        "Current Medications", "Medications", "Meds", "Active Medications",
        "Medication List", "Current Meds", "Home Medications"
    ],
    "allergies": [
        "Allergies", "Drug Allergies", "Allergy List", "Known Allergies",
        "Medication Allergies", "Allergy", "Allergic To"
    ],

    # Vitals
    "blood_pressure": [
        "BP", "Blood Pressure", "B/P", "Systolic/Diastolic"
    ],
    "systolic": [
        "Systolic", "Systolic BP", "SBP", "Sys"
    ],
    "diastolic": [
        "Diastolic", "Diastolic BP", "DBP", "Dia"
    ],
    "heart_rate": [
        "HR", "Heart Rate", "Pulse", "Pulse Rate", "BPM", "P"
    ],
    "temperature": [
        "Temp", "Temperature", "T", "Body Temperature"
    ],
    "respiratory_rate": [
        "RR", "Respiratory Rate", "Resp Rate", "Respirations", "R"
    ],
    "oxygen_saturation": [
        "O2 Sat", "SpO2", "Oxygen Saturation", "O2", "Sat",
        "Pulse Ox", "Oxygen", "O2 Saturation"
    ],
    "weight": [
        "Weight", "Wt", "Body Weight", "Wt (kg)", "Wt (lbs)"
    ],
    "height": [
        "Height", "Ht", "Stature", "Ht (cm)", "Ht (in)"
    ],
    "bmi": [
        "BMI", "Body Mass Index"
    ],

    # Physical Exam
    "physical_exam": [
        "Physical Exam", "PE", "Examination", "Physical Examination",
        "Exam", "Objective Exam", "Physical Findings"
    ],

    # Assessment & Plan
    "assessment": [
        "Assessment", "Impression", "Diagnosis", "Dx", "Clinical Impression",
        "Assessment/Impression", "A", "Diagnostic Impression"
    ],
    "diagnosis": [
        "Diagnosis", "Dx", "ICD-10", "Primary Diagnosis",
        "Diagnoses", "Working Diagnosis"
    ],
    "plan": [
        "Plan", "Treatment Plan", "Recommendations", "Treatment",
        "P", "Plan of Care", "Management Plan", "A/P"
    ],
    "follow_up": [
        "Follow Up", "Follow-up", "Return Visit", "F/U",
        "Next Visit", "Follow-up Date", "Return"
    ],

    # Clinical Notes (combined fields)
    "clinical_notes": [
        "Clinical Notes", "Progress Note", "SOAP Note", "Notes",
        "Clinical Documentation", "Visit Note", "Progress Notes",
        "Note", "Encounter Notes"
    ],
    "subjective": [
        "Subjective", "S", "Patient States", "Subjective Findings"
    ],
    "objective": [
        "Objective", "O", "Objective Findings", "Examination Findings"
    ],

    # Orders
    "labs": [
        "Labs", "Laboratory", "Lab Orders", "Laboratory Orders",
        "Tests", "Lab Tests"
    ],
    "imaging": [
        "Imaging", "Radiology", "X-ray", "Imaging Orders",
        "Radiology Orders", "Diagnostic Imaging"
    ],
    "referrals": [
        "Referrals", "Referral", "Specialist Referral", "Consult",
        "Consultation", "Refer To"
    ],

    # Patient Instructions
    "patient_education": [
        "Patient Education", "Instructions", "Patient Instructions",
        "Discharge Instructions", "Home Instructions", "Education"
    ],
}

# Required fields that should prompt user if missing
REQUIRED_FIELDS = [
    "chief_complaint",
    "assessment",
    "plan",
]

# Fields that are important but may be collected automatically
IMPORTANT_FIELDS = [
    "allergies",
    "history_present_illness",
    "physical_exam",
]


def match_field_label(label: str) -> Optional[str]:
    """
    Match an OpenEMR field label to our standard field name.

    Args:
        label: Field label text from OpenEMR page

    Returns:
        Standard field name or None if no match
    """
    if not label:
        return None

    label_lower = label.lower().strip()

    # Remove common prefixes/suffixes
    label_lower = label_lower.rstrip(':').rstrip('*').strip()

    for field_name, variants in OPENEMR_FIELD_MAPPINGS.items():
        for variant in variants:
            variant_lower = variant.lower()
            # Exact match
            if variant_lower == label_lower:
                return field_name
            # Label contains variant
            if variant_lower in label_lower:
                return field_name
            # Variant contains label (for abbreviations)
            if len(label_lower) >= 2 and label_lower in variant_lower:
                return field_name

    return None


def extract_note_for_field(clinical_note: Dict[str, Any], field_name: str) -> Optional[str]:
    """
    Extract the appropriate value from clinical note for a given field.

    Args:
        clinical_note: Full clinical note dict
        field_name: Standard field name

    Returns:
        Value string or None if not available
    """
    if not clinical_note:
        return None

    # Direct mappings for complex fields
    if field_name == "chief_complaint":
        return clinical_note.get("patient_info", {}).get("chief_complaint")

    elif field_name == "history_present_illness":
        return clinical_note.get("patient_info", {}).get("history_present_illness")

    elif field_name == "assessment":
        assess = clinical_note.get("assessment", {})
        if assess.get("primary_diagnosis"):
            return assess["primary_diagnosis"]
        return None

    elif field_name == "plan":
        return format_plan(clinical_note.get("plan", {}))

    elif field_name == "clinical_notes":
        return format_full_soap(clinical_note)

    elif field_name == "allergies":
        flags = clinical_note.get("flags", [])
        allergies = [f for f in flags if "allergy" in f.lower()]
        return ", ".join(allergies) if allergies else None

    elif field_name == "physical_exam":
        return clinical_note.get("objective", {}).get("physical_exam")

    elif field_name in ["blood_pressure", "bp"]:
        return clinical_note.get("objective", {}).get("vitals", {}).get("bp")

    elif field_name in ["heart_rate", "hr"]:
        return clinical_note.get("objective", {}).get("vitals", {}).get("hr")

    elif field_name in ["temperature", "temp"]:
        return clinical_note.get("objective", {}).get("vitals", {}).get("temp")

    elif field_name in ["respiratory_rate", "rr"]:
        return clinical_note.get("objective", {}).get("vitals", {}).get("rr")

    elif field_name in ["oxygen_saturation", "spo2"]:
        return clinical_note.get("objective", {}).get("vitals", {}).get("spo2")

    elif field_name == "follow_up":
        return clinical_note.get("plan", {}).get("follow_up")

    elif field_name == "medications":
        meds = clinical_note.get("plan", {}).get("medications", [])
        return ", ".join(meds) if meds else None

    elif field_name == "referrals":
        refs = clinical_note.get("plan", {}).get("referrals", [])
        return ", ".join(refs) if refs else None

    elif field_name == "patient_education":
        return clinical_note.get("plan", {}).get("patient_education")

    # Generic lookup through common sections
    for section in ["subjective", "objective", "assessment", "plan", "patient_info"]:
        section_data = clinical_note.get(section, {})
        if isinstance(section_data, dict) and field_name in section_data:
            val = section_data[field_name]
            if isinstance(val, list):
                return ", ".join(str(v) for v in val)
            return str(val) if val else None

    return None


def format_plan(plan: Dict[str, Any]) -> str:
    """
    Format plan section as readable text.

    Args:
        plan: Plan dict from clinical note

    Returns:
        Formatted string
    """
    if not plan:
        return ""

    parts = []

    if plan.get("medications"):
        meds = plan["medications"]
        if isinstance(meds, list):
            parts.append(f"Medications: {', '.join(meds)}")
        else:
            parts.append(f"Medications: {meds}")

    if plan.get("procedures"):
        procs = plan["procedures"]
        if isinstance(procs, list):
            parts.append(f"Procedures: {', '.join(procs)}")
        else:
            parts.append(f"Procedures: {procs}")

    if plan.get("labs_imaging"):
        labs = plan["labs_imaging"]
        if isinstance(labs, list):
            parts.append(f"Labs/Imaging: {', '.join(labs)}")
        else:
            parts.append(f"Labs/Imaging: {labs}")

    if plan.get("follow_up"):
        parts.append(f"Follow-up: {plan['follow_up']}")

    if plan.get("patient_education"):
        parts.append(f"Instructions: {plan['patient_education']}")

    if plan.get("referrals"):
        refs = plan["referrals"]
        if isinstance(refs, list):
            parts.append(f"Referrals: {', '.join(refs)}")
        else:
            parts.append(f"Referrals: {refs}")

    return "\n".join(parts) if parts else ""


def format_full_soap(note: Dict[str, Any]) -> str:
    """
    Format complete SOAP note as text for a single text area.

    Args:
        note: Full clinical note dict

    Returns:
        Formatted SOAP note string
    """
    if not note:
        return ""

    sections = []

    # Chief Complaint
    cc = note.get("patient_info", {}).get("chief_complaint")
    if cc:
        sections.append(f"CHIEF COMPLAINT:\n{cc}")

    # Subjective
    subj = note.get("subjective", {})
    if subj and not isinstance(subj, str):
        subj_parts = []
        if subj.get("symptoms"):
            symptoms = subj["symptoms"]
            if isinstance(symptoms, list):
                subj_parts.append(f"Symptoms: {', '.join(symptoms)}")
        if subj.get("duration"):
            subj_parts.append(f"Duration: {subj['duration']}")
        if subj.get("severity"):
            subj_parts.append(f"Severity: {subj['severity']}")
        if subj.get("associated_factors"):
            subj_parts.append(f"Associated factors: {subj['associated_factors']}")
        if subj_parts:
            sections.append("SUBJECTIVE:\n" + "\n".join(subj_parts))
    elif isinstance(subj, str):
        sections.append(f"SUBJECTIVE:\n{subj}")

    # HPI if present
    hpi = note.get("patient_info", {}).get("history_present_illness")
    if hpi:
        sections.append(f"HISTORY OF PRESENT ILLNESS:\n{hpi}")

    # Objective
    obj = note.get("objective", {})
    if obj:
        obj_parts = []
        vitals = obj.get("vitals", {})
        vital_items = []
        for key, label in [("bp", "BP"), ("hr", "HR"), ("temp", "Temp"),
                          ("rr", "RR"), ("spo2", "SpO2"), ("weight", "Wt"),
                          ("height", "Ht")]:
            if vitals.get(key):
                vital_items.append(f"{label}: {vitals[key]}")
        if vital_items:
            obj_parts.append(f"Vitals: {', '.join(vital_items)}")

        if obj.get("physical_exam"):
            obj_parts.append(f"Physical Exam: {obj['physical_exam']}")

        if obj.get("imaging_findings"):
            obj_parts.append(f"Imaging: {obj['imaging_findings']}")

        if obj_parts:
            sections.append("OBJECTIVE:\n" + "\n".join(obj_parts))

    # Assessment
    assess = note.get("assessment", {})
    if assess:
        assess_parts = []
        if assess.get("primary_diagnosis"):
            assess_parts.append(assess["primary_diagnosis"])
        if assess.get("differential"):
            diff = assess["differential"]
            if isinstance(diff, list):
                assess_parts.append(f"DDx: {', '.join(diff)}")
        if assess.get("clinical_reasoning"):
            assess_parts.append(f"Reasoning: {assess['clinical_reasoning']}")
        if assess_parts:
            sections.append("ASSESSMENT:\n" + "\n".join(assess_parts))

    # Plan
    plan_text = format_plan(note.get("plan", {}))
    if plan_text:
        sections.append(f"PLAN:\n{plan_text}")

    return "\n\n".join(sections)


def get_missing_required_fields(clinical_note: Dict[str, Any]) -> List[str]:
    """
    Identify required fields that are missing from the clinical note.

    Returns:
        List of missing field names
    """
    missing = []

    for field in REQUIRED_FIELDS:
        value = extract_note_for_field(clinical_note, field)
        if not value or (isinstance(value, str) and not value.strip()):
            missing.append(field)

    return missing


def validate_field_value(field_name: str, value: str) -> Dict[str, Any]:
    """
    Validate a field value for common issues.

    Returns:
        Dict with 'valid' bool and optional 'warnings' list
    """
    if not value:
        return {"valid": False, "warnings": ["Empty value"]}

    warnings = []

    # Field-specific validation
    if field_name in ["blood_pressure", "bp"]:
        if "/" not in value and "-" not in value:
            warnings.append("Blood pressure should be in format systolic/diastolic")

    if field_name in ["heart_rate", "hr", "respiratory_rate", "rr"]:
        try:
            num = int(value.split()[0])
            if num < 0 or num > 300:
                warnings.append("Value seems out of normal range")
        except ValueError:
            pass

    if field_name == "temperature":
        try:
            temp = float(value.split()[0].replace("°", "").replace("F", "").replace("C", ""))
            if temp > 50:  # Likely Fahrenheit
                if temp < 90 or temp > 110:
                    warnings.append("Temperature seems unusual")
            else:  # Likely Celsius
                if temp < 32 or temp > 43:
                    warnings.append("Temperature seems unusual")
        except ValueError:
            pass

    return {
        "valid": len(warnings) == 0,
        "warnings": warnings
    }
