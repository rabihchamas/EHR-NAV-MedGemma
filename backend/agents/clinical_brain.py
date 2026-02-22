"""
MedGemma 1.5 4B interface via Ollama.
Generates structured clinical notes from transcripts and medical images.
"""

import ollama
import json
import base64
import logging
from pathlib import Path
from typing import Optional, List

logger = logging.getLogger(__name__)

CLINICAL_SYSTEM_PROMPT = """You are an offline clinical documentation assistant powered by MedGemma.

Your task: Generate a structured clinical note from the provided transcript and any medical images.

OUTPUT FORMAT (strict JSON, no markdown code blocks):
{
  "patient_info": {
    "name": "Patient full name if mentioned in transcript, otherwise empty string",
    "date_of_birth": "Patient date of birth if mentioned (YYYY-MM-DD format), otherwise empty string",
    "sex": "Patient sex/gender if mentioned (Male/Female), otherwise empty string",
    "chief_complaint": "Primary reason for visit",
    "history_present_illness": "Detailed HPI narrative"
  },
  "subjective": {
    "symptoms": ["list of reported symptoms"],
    "duration": "how long symptoms present",
    "severity": "1-10 scale or descriptive (mild/moderate/severe)",
    "associated_factors": "what makes it better/worse",
    "review_of_systems": "relevant positive and negative findings"
  },
  "objective": {
    "vitals": {
      "bp": "blood pressure if mentioned",
      "hr": "heart rate if mentioned",
      "temp": "temperature if mentioned",
      "rr": "respiratory rate if mentioned",
      "spo2": "oxygen saturation if mentioned",
      "weight": "weight if mentioned",
      "height": "height if mentioned"
    },
    "physical_exam": "examination findings from transcript",
    "imaging_findings": "if images provided, describe radiological findings"
  },
  "assessment": {
    "primary_diagnosis": "most likely diagnosis (use hedging: 'Findings suggest...', 'Clinical presentation consistent with...')",
    "differential": ["other diagnostic possibilities to consider"],
    "clinical_reasoning": "brief explanation of diagnostic reasoning"
  },
  "plan": {
    "medications": ["medications discussed or prescribed"],
    "procedures": ["procedures discussed or ordered"],
    "labs_imaging": ["laboratory tests or imaging ordered"],
    "follow_up": "recommended follow-up timeframe and conditions",
    "patient_education": "instructions and counseling provided to patient",
    "referrals": ["specialist referrals if mentioned"]
  },
  "flags": ["CRITICAL: List any safety concerns, drug allergies, medication interactions, red flag symptoms, or urgent findings"],
  "missing_info": ["Important clinical information that should be documented but was not mentioned in the transcript"]
}

CRITICAL RULES:
1. Extract ALL clinical information mentioned in the transcript
2. NEVER diagnose definitively - always use hedging language (suggest, consistent with, concerning for)
3. Flag ALL medication allergies, drug interactions, or contraindications mentioned
4. If imaging provided, describe findings objectively without over-interpreting
5. List what essential information is MISSING for a complete clinical encounter
6. Be concise but thorough - this is a legal medical document
7. Return ONLY valid JSON, no markdown formatting or code blocks
8. If information for a field is not available, use empty string "" or empty array []
"""


def generate_clinical_note(
    transcript: str,
    image_paths: Optional[List[str]] = None,
    model: str = "medgemma4b",
    temperature: float = 0.3
) -> dict:
    """
    Generate structured clinical note from transcript and optional medical images.

    Args:
        transcript: Medical consultation transcript text
        image_paths: Optional list of paths to medical images (CT, X-ray, etc.)
        model: Ollama model name (default: medgemma:4b)
        temperature: Generation temperature (lower = more deterministic)

    Returns:
        Structured clinical note as dict, or error dict if parsing fails
    """
    logger.info(f"Generating clinical note from transcript ({len(transcript)} chars)")

    messages = [{"role": "system", "content": CLINICAL_SYSTEM_PROMPT}]

    # Build user content
    user_content = f"TRANSCRIPT:\n{transcript}"

    # Handle medical images
    images_for_ollama = []
    if image_paths:
        valid_images = []
        for img_path in image_paths:
            path = Path(img_path)
            if path.exists() and path.is_file():
                try:
                    with open(path, "rb") as f:
                        img_b64 = base64.b64encode(f.read()).decode("utf-8")
                        images_for_ollama.append(img_b64)
                        valid_images.append(path.name)
                except Exception as e:
                    logger.warning(f"Failed to read image {img_path}: {e}")
            else:
                logger.warning(f"Image not found: {img_path}")

        if valid_images:
            user_content += f"\n\nMEDICAL IMAGES PROVIDED: {len(valid_images)} image(s) - {', '.join(valid_images)}"
            user_content += "\nAnalyze the images and include radiological findings in the objective section."
            logger.info(f"Including {len(valid_images)} medical images in analysis")

    user_message = {"role": "user", "content": user_content}
    if images_for_ollama:
        user_message["images"] = images_for_ollama

    messages.append(user_message)

    try:
        logger.info(f"Calling Ollama model: {model}")
        response = ollama.chat(
            model=model,
            messages=messages,
            options={
                "temperature": temperature,
                "num_predict": 2048  # Adequate for clinical notes
            }
        )

        raw_response = response["message"]["content"]
        logger.debug(f"Raw response: {raw_response[:500]}...")

        # Parse JSON from response
        return _parse_clinical_json(raw_response)

    except ollama.ResponseError as e:
        logger.error(f"Ollama API error: {e}")
        return {
            "error": f"Model API error: {str(e)}",
            "flags": ["MODEL_ERROR: Unable to generate clinical note"]
        }
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return {
            "error": f"Unexpected error: {str(e)}",
            "flags": ["SYSTEM_ERROR: Manual documentation required"]
        }


def _parse_clinical_json(raw_response: str) -> dict:
    """
    Parse JSON from model response, handling common formatting issues.

    Args:
        raw_response: Raw text response from model

    Returns:
        Parsed dict or error dict
    """
    # Try direct parse first
    try:
        return json.loads(raw_response.strip())
    except json.JSONDecodeError:
        pass

    # Try extracting from markdown code blocks
    cleaned = raw_response
    if "```json" in cleaned:
        try:
            cleaned = cleaned.split("```json")[1].split("```")[0]
            return json.loads(cleaned.strip())
        except (IndexError, json.JSONDecodeError):
            pass

    if "```" in cleaned:
        try:
            cleaned = cleaned.split("```")[1].split("```")[0]
            return json.loads(cleaned.strip())
        except (IndexError, json.JSONDecodeError):
            pass

    # Try finding JSON object boundaries
    try:
        start = raw_response.find("{")
        end = raw_response.rfind("}") + 1
        if start >= 0 and end > start:
            json_str = raw_response[start:end]
            return json.loads(json_str)
    except json.JSONDecodeError:
        pass

    # Failed to parse - return error with raw content
    logger.error(f"Failed to parse JSON from response: {raw_response[:200]}...")
    return {
        "error": "Failed to parse structured response from model",
        "raw_response": raw_response,
        "subjective": {"raw_content": raw_response},
        "flags": ["PARSE_ERROR: Manual review required - model output could not be parsed"]
    }


def validate_clinical_note(note: dict) -> dict:
    """
    Validate and enhance clinical note, identifying missing required fields.

    Args:
        note: Clinical note dict

    Returns:
        Validation result with missing fields and warnings
    """
    required_fields = [
        ("patient_info", "chief_complaint"),
        ("assessment", "primary_diagnosis"),
        ("plan",)
    ]

    missing = []
    warnings = []

    for field_path in required_fields:
        current = note
        found = True
        for key in field_path:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                found = False
                break

        if not found or (isinstance(current, (str, list)) and not current):
            missing.append(".".join(field_path))

    # Check for critical flags
    flags = note.get("flags", [])
    critical_keywords = ["allergy", "interaction", "contraindicated", "urgent", "emergency"]
    for flag in flags:
        if any(kw in flag.lower() for kw in critical_keywords):
            warnings.append(f"CRITICAL FLAG: {flag}")

    return {
        "valid": len(missing) == 0,
        "missing_fields": missing,
        "warnings": warnings,
        "flags_count": len(flags)
    }


def format_note_for_display(note: dict) -> str:
    """
    Format clinical note as readable text for review.

    Args:
        note: Clinical note dict

    Returns:
        Formatted string representation
    """
    sections = []

    # Header
    if note.get("flags"):
        sections.append("=" * 50)
        sections.append("ALERTS/FLAGS:")
        for flag in note["flags"]:
            sections.append(f"  !!! {flag}")
        sections.append("=" * 50)
        sections.append("")

    # Patient Info
    pi = note.get("patient_info", {})
    if pi:
        sections.append("CHIEF COMPLAINT:")
        sections.append(f"  {pi.get('chief_complaint', 'Not documented')}")
        sections.append("")
        if pi.get("history_present_illness"):
            sections.append("HISTORY OF PRESENT ILLNESS:")
            sections.append(f"  {pi['history_present_illness']}")
            sections.append("")

    # Subjective
    subj = note.get("subjective", {})
    if subj and not subj.get("raw_content"):
        sections.append("SUBJECTIVE:")
        if subj.get("symptoms"):
            sections.append(f"  Symptoms: {', '.join(subj['symptoms'])}")
        if subj.get("duration"):
            sections.append(f"  Duration: {subj['duration']}")
        if subj.get("severity"):
            sections.append(f"  Severity: {subj['severity']}")
        sections.append("")

    # Objective
    obj = note.get("objective", {})
    if obj:
        sections.append("OBJECTIVE:")
        vitals = obj.get("vitals", {})
        vital_parts = []
        for key in ["bp", "hr", "temp", "rr", "spo2"]:
            if vitals.get(key):
                vital_parts.append(f"{key.upper()}: {vitals[key]}")
        if vital_parts:
            sections.append(f"  Vitals: {', '.join(vital_parts)}")
        if obj.get("physical_exam"):
            sections.append(f"  Exam: {obj['physical_exam']}")
        if obj.get("imaging_findings"):
            sections.append(f"  Imaging: {obj['imaging_findings']}")
        sections.append("")

    # Assessment
    assess = note.get("assessment", {})
    if assess:
        sections.append("ASSESSMENT:")
        if assess.get("primary_diagnosis"):
            sections.append(f"  {assess['primary_diagnosis']}")
        if assess.get("differential"):
            sections.append(f"  DDx: {', '.join(assess['differential'])}")
        sections.append("")

    # Plan
    plan = note.get("plan", {})
    if plan:
        sections.append("PLAN:")
        if plan.get("medications"):
            sections.append(f"  Medications: {', '.join(plan['medications'])}")
        if plan.get("procedures"):
            sections.append(f"  Procedures: {', '.join(plan['procedures'])}")
        if plan.get("follow_up"):
            sections.append(f"  Follow-up: {plan['follow_up']}")
        sections.append("")

    # Missing Info
    if note.get("missing_info"):
        sections.append("INFORMATION TO COLLECT:")
        for item in note["missing_info"]:
            sections.append(f"  - {item}")

    return "\n".join(sections)
