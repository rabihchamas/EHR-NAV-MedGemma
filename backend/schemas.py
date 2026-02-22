"""
Pydantic models for API request/response validation.
"""

from pydantic import BaseModel, Field
from typing import Optional, Dict, List, Any
from enum import Enum


class AgentPhase(str, Enum):
    """Browser agent execution phases."""
    IDLE = "idle"
    STARTING = "starting"
    NAVIGATING = "navigating"
    READY = "ready"
    WORKING = "working"
    ACTING = "acting"
    WAITING_FOR_USER = "waiting_for_user"
    COMPLETE = "complete"
    ERROR = "error"
    STOPPED = "stopped"


class TranscribeRequest(BaseModel):
    """Request for audio transcription."""
    language: str = Field(default="en", description="Language code for transcription")


class TranscribeResponse(BaseModel):
    """Response from transcription."""
    transcript: str = Field(..., description="Full transcript text")
    segments: List[Dict[str, Any]] = Field(
        default=[],
        description="Timestamped segments"
    )
    language: str = Field(..., description="Detected/specified language")


class AnalyzeRequest(BaseModel):
    """Request for clinical analysis."""
    transcript: Optional[str] = Field(
        None,
        description="Transcript text (uses stored if not provided)"
    )


class ClinicalNote(BaseModel):
    """Structured clinical note from MedGemma."""
    patient_info: Optional[Dict[str, Any]] = None
    subjective: Optional[Dict[str, Any]] = None
    objective: Optional[Dict[str, Any]] = None
    assessment: Optional[Dict[str, Any]] = None
    plan: Optional[Dict[str, Any]] = None
    flags: List[str] = Field(default=[])
    missing_info: List[str] = Field(default=[])
    error: Optional[str] = None
    raw_response: Optional[str] = None


class AnalyzeResponse(BaseModel):
    """Response from clinical analysis."""
    note: ClinicalNote
    transcript: str
    validation: Optional[Dict[str, Any]] = None


class InjectRequest(BaseModel):
    """Request to start browser agent for EHR injection."""
    patient_id: Optional[str] = Field(
        None,
        description="Patient ID/MRN to search for"
    )
    openemr_url: str = Field(
        default="http://localhost/openemr",
        description="OpenEMR base URL"
    )
    credentials: Optional[Dict[str, str]] = Field(
        None,
        description="Login credentials {username, password}"
    )


class UserResponse(BaseModel):
    """User response to agent question."""
    field: str = Field(..., description="Field name the response is for")
    value: str = Field(..., description="User-provided value")


class AgentStatus(BaseModel):
    """Browser agent status update."""
    phase: AgentPhase
    message: Optional[str] = None
    goal: Optional[str] = None
    progress: Optional[str] = None
    action: Optional[Dict[str, Any]] = None
    iteration: Optional[int] = None
    field: Optional[str] = None


class AgentQuestion(BaseModel):
    """Question from agent requiring user input."""
    type: str = Field(default="question")
    question: str = Field(..., description="Question text")
    field: str = Field(..., description="Field name for the answer")


class AgentComplete(BaseModel):
    """Agent completion status."""
    type: str = Field(default="complete")
    status: str = Field(..., description="success, partial, or error")
    message: str
    goals_attempted: Optional[int] = None
    total_actions: Optional[int] = None


class WebSocketMessage(BaseModel):
    """Generic WebSocket message structure."""
    type: str = Field(..., description="Message type")
    data: Optional[Dict[str, Any]] = None


class SystemStatus(BaseModel):
    """Overall system status."""
    model_status: Dict[str, Any]
    has_transcript: bool
    has_note: bool
    browser_active: bool
    vram_available: Optional[float] = None


class ErrorResponse(BaseModel):
    """Error response structure."""
    error: str
    detail: Optional[str] = None
    code: Optional[str] = None
