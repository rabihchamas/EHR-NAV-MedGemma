"""
OpenEMR Workflow Flows Package.

Contains flow classes that translate WorkflowEngine decisions
into actual Playwright browser actions.

Flows:
- PatientFlow: Patient search, create, and selection
- SOAPFlow: Encounter and SOAP note entry (Phase 5)
"""

from .patient_flow import PatientFlow, MissingFieldsError
from .soap_flow import SOAPFlow, SOAPNoteData

__all__ = [
    "PatientFlow",
    "MissingFieldsError",
    "SOAPFlow",
    "SOAPNoteData",
]
