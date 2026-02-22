"""
User Interaction Requests for OpenEMR Browser Agent.

Handles requesting missing data from users instead of failing.
Works with WebSocket to send requests to frontend and receive responses.
"""

import asyncio
import logging
from typing import Dict, Any, Optional, List, Callable, Awaitable
from dataclasses import dataclass, field
from enum import Enum

from .workflow_state import WorkflowState

logger = logging.getLogger(__name__)


class UserRequestType(Enum):
    """Types of user requests."""
    MISSING_FIELDS = "missing_fields"
    CONFIRMATION = "confirmation"
    CHOICE = "choice"


@dataclass
class MissingInformation:
    """
    Event indicating missing required fields.

    Sent to frontend to prompt user for data.
    Agent pauses until user provides the data.
    """
    missing_fields: List[str]
    """List of field names that are missing."""

    field_labels: Dict[str, str] = field(default_factory=dict)
    """Human-readable labels for fields."""

    context: Dict[str, Any] = field(default_factory=dict)
    """Additional context (patient name, etc.)."""

    request_id: str = ""
    """Unique ID for matching response."""

    def __post_init__(self):
        # Generate request ID if not provided
        if not self.request_id:
            import uuid
            self.request_id = str(uuid.uuid4())[:8]

        # Default labels for common fields
        default_labels = {
            "patient_dob": "Date of Birth",
            "patient_sex": "Sex/Gender",
            "patient_name": "Patient Name",
            "patient_phone": "Phone Number",
            "patient_email": "Email Address",
        }
        for field_name in self.missing_fields:
            if field_name not in self.field_labels:
                self.field_labels[field_name] = default_labels.get(
                    field_name, field_name.replace("_", " ").title()
                )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "type": "missing_fields",
            "request_id": self.request_id,
            "fields": self.missing_fields,
            "labels": self.field_labels,
            "context": self.context,
        }


@dataclass
class UserResponse:
    """Response from user providing missing data."""
    request_id: str
    """ID of the request this responds to."""

    data: Dict[str, Any]
    """User-provided field values."""

    cancelled: bool = False
    """True if user cancelled the request."""


class UserInputHandler:
    """
    Handles user input requests and responses.

    Provides async waiting for user responses with timeout.
    Integrates with WebSocket message handling.

    Usage:
        handler = UserInputHandler()

        # In flow when data missing:
        request = MissingInformation(missing_fields=["patient_dob"])
        response = await handler.wait_for_response(request, timeout=120)

        if response.cancelled:
            return WorkflowState.ERROR
        else:
            context.update(response.data)
    """

    DEFAULT_TIMEOUT = 300  # 5 minutes

    def __init__(self, send_callback: Optional[Callable[[Dict], Awaitable[None]]] = None):
        """
        Initialize user input handler.

        Args:
            send_callback: Async function to send messages to frontend
        """
        self._send_callback = send_callback
        self._pending_requests: Dict[str, asyncio.Event] = {}
        self._responses: Dict[str, UserResponse] = {}

        logger.info("UserInputHandler initialized")

    def set_send_callback(self, callback: Callable[[Dict], Awaitable[None]]) -> None:
        """Set the callback for sending messages to frontend."""
        self._send_callback = callback

    async def request_missing_fields(
        self,
        missing_fields: List[str],
        context: Optional[Dict[str, Any]] = None,
        timeout: float = DEFAULT_TIMEOUT
    ) -> UserResponse:
        """
        Request missing fields from user.

        Args:
            missing_fields: List of field names needed
            context: Additional context to display
            timeout: Seconds to wait for response

        Returns:
            UserResponse with user-provided data

        Raises:
            asyncio.TimeoutError: If user doesn't respond in time
        """
        request = MissingInformation(
            missing_fields=missing_fields,
            context=context or {}
        )

        return await self.wait_for_response(request, timeout)

    async def wait_for_response(
        self,
        request: MissingInformation,
        timeout: float = DEFAULT_TIMEOUT
    ) -> UserResponse:
        """
        Send request to frontend and wait for response.

        Args:
            request: MissingInformation event to send
            timeout: Seconds to wait

        Returns:
            UserResponse from user

        Raises:
            asyncio.TimeoutError: If timeout expires
        """
        request_id = request.request_id

        # Create event for this request
        event = asyncio.Event()
        self._pending_requests[request_id] = event

        logger.info("Requesting user input: %s (fields: %s)",
                   request_id, request.missing_fields)

        # Send request to frontend
        if self._send_callback:
            await self._send_callback({
                "type": "question",
                "request_id": request_id,
                "question": f"Please provide: {', '.join(request.field_labels.values())}",
                "fields": request.missing_fields,
                "labels": request.field_labels,
                "context": request.context,
            })
        else:
            logger.warning("No send callback - cannot send request to frontend")

        try:
            # Wait for response with timeout
            await asyncio.wait_for(event.wait(), timeout=timeout)

            # Get response
            response = self._responses.pop(request_id, None)
            if response:
                logger.info("Received user response for %s", request_id)
                return response
            else:
                # No response stored - treat as cancelled
                logger.warning("No response stored for %s", request_id)
                return UserResponse(request_id=request_id, data={}, cancelled=True)

        except asyncio.TimeoutError:
            logger.error("Timeout waiting for user input: %s", request_id)
            # Clean up
            self._pending_requests.pop(request_id, None)
            raise

        finally:
            # Clean up event
            self._pending_requests.pop(request_id, None)

    def handle_response(self, message: Dict[str, Any]) -> bool:
        """
        Handle incoming response message from frontend.

        Call this when WebSocket receives a response message.

        Args:
            message: Response message with request_id and data

        Returns:
            True if response was handled, False if no pending request
        """
        request_id = message.get("request_id", "")

        if request_id not in self._pending_requests:
            logger.warning("Received response for unknown request: %s", request_id)
            return False

        # Store response
        cancelled = message.get("cancelled", False)
        data = message.get("data", {})

        # Also handle field/value format from frontend
        if "field" in message and "value" in message:
            data[message["field"]] = message["value"]

        self._responses[request_id] = UserResponse(
            request_id=request_id,
            data=data,
            cancelled=cancelled
        )

        # Signal waiting coroutine
        event = self._pending_requests.get(request_id)
        if event:
            event.set()
            logger.debug("Signaled response for %s", request_id)

        return True

    def cancel_request(self, request_id: str) -> None:
        """Cancel a pending request."""
        if request_id in self._pending_requests:
            self._responses[request_id] = UserResponse(
                request_id=request_id,
                data={},
                cancelled=True
            )
            event = self._pending_requests.get(request_id)
            if event:
                event.set()
            logger.info("Cancelled request: %s", request_id)

    def cancel_all(self) -> None:
        """Cancel all pending requests."""
        for request_id in list(self._pending_requests.keys()):
            self.cancel_request(request_id)


# Export for package
__all__ = [
    "UserRequestType",
    "MissingInformation",
    "UserResponse",
    "UserInputHandler",
]
