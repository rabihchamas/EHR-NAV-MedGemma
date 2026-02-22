"""
FastAPI server with WebSocket for real-time browser agent updates.

Provides endpoints for:
- Audio transcription (Whisper Small)
- Clinical analysis (MedGemma 4B via Ollama)
- Browser agent control (WebSocket)
- System status
"""

import asyncio
import base64
import json
import logging
import os
import tempfile
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from model_manager import manager, ModelSlot
from agents.transcriber import load_whisper_small, transcribe, cleanup as cleanup_whisper
from agents.clinical_brain import generate_clinical_note, validate_clinical_note, format_note_for_display
from agents.browser_agent import BrowserAgent
from agents.browser_agent.gemini_computer_use import GeminiComputerUseAgent
from schemas import (
    TranscribeResponse,
    AnalyzeResponse,
    ClinicalNote,
    SystemStatus,
    ErrorResponse
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Application state
class AppState:
    """Global application state."""
    def __init__(self):
        self.current_note: dict = {}
        self.transcript: str = ""
        self.browser_agent: Optional[BrowserAgent] = None
        self.gemini_agent: Optional[GeminiComputerUseAgent] = None  # For Gemini Computer Use mode
        self.active_websocket: Optional[WebSocket] = None
        self.agent_task: Optional[asyncio.Task] = None


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    logger.info("EHR-Nav API starting up...")
    yield
    # Cleanup on shutdown
    logger.info("Shutting down...")
    if state.browser_agent:
        await state.browser_agent.stop()
    manager.unload_current()


app = FastAPI(
    title="EHR-Nav API",
    description="Clinical documentation and EHR automation API",
    version="1.0.0",
    lifespan=lifespan
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== HEALTH CHECK ====================

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "ehr-nav"}


# ==================== TRANSCRIPTION ====================

@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_audio(
    audio: UploadFile = File(..., description="Audio file to transcribe"),
    language: str = Form(default="en", description="Language code")
):
    """
    Transcribe audio using Whisper Small.

    The model is loaded, used, then unloaded to free VRAM for subsequent operations.
    Supports various audio formats (wav, mp3, m4a, etc.).
    """
    logger.info(f"Transcription request: {audio.filename}, language: {language}")

    # Validate file
    if not audio.filename:
        raise HTTPException(status_code=400, detail="No audio file provided")

    # Save uploaded file temporarily
    suffix = os.path.splitext(audio.filename)[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        content = await audio.read()
        f.write(content)
        audio_path = f.name

    try:
        # Load Whisper model
        logger.info("Loading Whisper Small model...")
        manager.load(ModelSlot.TRANSCRIPTION, load_whisper_small)

        # Transcribe
        result = transcribe(audio_path, language=language)
        state.transcript = result["text"]

        logger.info(f"Transcription complete: {len(state.transcript)} characters")

        return TranscribeResponse(
            transcript=result["text"],
            segments=result.get("segments", []),
            language=result.get("language", language)
        )

    except Exception as e:
        logger.error(f"Transcription failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

    finally:
        # Cleanup
        os.unlink(audio_path)
        cleanup_whisper()
        manager.unload_current()  # Free VRAM


# ==================== CLINICAL ANALYSIS ====================

@app.post("/analyze")
async def analyze_clinical(
    transcript: Optional[str] = Form(None, description="Transcript text"),
    images: List[UploadFile] = File([], description="Medical images")
):
    """
    Generate structured clinical note from transcript and medical images.

    Uses MedGemma 1.5 4B via Ollama for clinical reasoning.
    If no transcript provided, uses the most recently transcribed text.
    """
    # Use provided or stored transcript
    text = transcript or state.transcript
    if not text:
        raise HTTPException(
            status_code=400,
            detail="No transcript provided. Either provide transcript or transcribe audio first."
        )

    logger.info(f"Clinical analysis request: {len(text)} chars, {len(images)} images")

    # Ensure VRAM is free (Whisper should be unloaded)
    manager.unload_current()

    # Save images temporarily
    image_paths = []
    for img in images:
        if img.filename:
            suffix = os.path.splitext(img.filename)[1] or ".png"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
                content = await img.read()
                f.write(content)
                image_paths.append(f.name)
                logger.info(f"Saved image: {img.filename}")

    try:
        # Generate clinical note
        note = generate_clinical_note(
            text,
            image_paths=image_paths if image_paths else None
        )

        # Store for later use
        state.current_note = note
        state.transcript = text

        # Validate note
        validation = validate_clinical_note(note)

        logger.info(f"Clinical note generated. Valid: {validation['valid']}")

        return {
            "note": note,
            "transcript": text,
            "validation": validation,
            "formatted": format_note_for_display(note)
        }

    except Exception as e:
        logger.error(f"Clinical analysis failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

    finally:
        # Cleanup temp images
        for path in image_paths:
            try:
                os.unlink(path)
            except Exception:
                pass


@app.get("/note")
async def get_current_note():
    """Get current clinical note and transcript."""
    return {
        "note": state.current_note,
        "transcript": state.transcript,
        "has_note": bool(state.current_note),
        "has_transcript": bool(state.transcript)
    }


@app.post("/note/update")
async def update_note(updates: dict):
    """
    Update current clinical note with user corrections.

    Allows human-in-the-loop corrections before EHR injection.
    """
    if not state.current_note:
        raise HTTPException(status_code=404, detail="No clinical note to update")

    # Deep merge updates
    def deep_merge(base: dict, updates: dict) -> dict:
        for key, value in updates.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                deep_merge(base[key], value)
            else:
                base[key] = value
        return base

    state.current_note = deep_merge(state.current_note, updates)

    return {"note": state.current_note, "message": "Note updated"}


# ==================== SYSTEM STATUS ====================

@app.get("/status", response_model=SystemStatus)
async def get_status():
    """Get system status including VRAM usage."""
    model_status = manager.get_status()

    return SystemStatus(
        model_status=model_status,
        has_transcript=bool(state.transcript),
        has_note=bool(state.current_note),
        browser_active=state.browser_agent is not None,
        vram_available=model_status.get("vram_total_gb")
    )


# ==================== BROWSER AGENT WEBSOCKET ====================

@app.websocket("/ws/agent")
async def websocket_agent(websocket: WebSocket):
    """
    WebSocket for real-time browser agent communication.

    Client messages:
    - {"type": "start", "patient_id": "...", "openemr_url": "...", "credentials": {...},
       "llm_provider": "ollama|gemini", "model": "qwen2.5:3b|gemini-2.0-flash-exp"}
    - {"type": "response", "field": "...", "value": "..."} - Answer to agent's question
    - {"type": "stop"} - Stop the agent
    - {"type": "screenshot"} - Request current screenshot

    Server messages:
    - {"type": "status", ...} - Status updates
    - {"type": "question", "question": "...", "field": "..."} - Needs user input
    - {"type": "screenshot", "data": "base64..."} - Current browser state
    - {"type": "complete", ...} - Done
    - {"type": "error", ...} - Error occurred

    LLM Provider Options:
    - llm_provider="ollama", model="qwen2.5:3b" (default, local)
    - llm_provider="gemini", model="gemini-2.0-flash-exp" (API, requires GOOGLE_API_KEY)
    """
    await websocket.accept()
    state.active_websocket = websocket
    logger.info("WebSocket client connected")

    agent_generator = None
    pending_user_response = asyncio.Event()
    user_response_value = {"value": None}
    agent_running = False

    async def send_status(status_data: dict):
        """Send status update to WebSocket client."""
        try:
            await websocket.send_json({"type": "status", **status_data})
        except Exception as e:
            logger.warning(f"Failed to send status: {e}")

    async def send_screenshot():
        """Send current screenshot to client."""
        if state.browser_agent:
            try:
                screenshot = await state.browser_agent.get_screenshot()
                if screenshot:
                    await websocket.send_json({
                        "type": "screenshot",
                        "data": base64.b64encode(screenshot).decode()
                    })
            except Exception as e:
                logger.warning(f"Failed to send screenshot: {e}")

    async def run_agent_loop(generator):
        """Run the agent loop continuously until completion or question."""
        nonlocal agent_running
        agent_running = True

        try:
            result = None
            while agent_running:
                try:
                    # Get next result from generator
                    if result is not None and result.get("type") == "question":
                        # We need user input - wait for it
                        logger.info(f"Agent waiting for user input: {result.get('question')}")
                        await websocket.send_json(result)
                        await send_screenshot()

                        # Wait for user response
                        pending_user_response.clear()
                        await pending_user_response.wait()

                        # Send user response to generator
                        result = await generator.asend(user_response_value["value"])
                    else:
                        # Get next action
                        result = await generator.__anext__()

                    # Send result to client
                    await websocket.send_json(result)

                    # Send screenshot after actions (not after every status)
                    if result.get("type") in ("action", "status") and result.get("phase") == "acting":
                        await send_screenshot()

                    # Check for completion
                    if result.get("type") == "complete":
                        logger.info("Agent workflow completed")
                        await send_screenshot()
                        break

                    # Check for error
                    if result.get("type") == "error":
                        logger.error(f"Agent error: {result.get('message')}")
                        break

                    # Small yield to allow other tasks to run
                    await asyncio.sleep(0.05)

                except StopAsyncIteration:
                    logger.info("Agent generator exhausted")
                    await websocket.send_json({
                        "type": "complete",
                        "status": "success",
                        "message": "Workflow completed"
                    })
                    await send_screenshot()
                    break

        except asyncio.CancelledError:
            logger.info("Agent loop cancelled")
        except Exception as e:
            logger.error(f"Agent loop error: {e}", exc_info=True)
            try:
                await websocket.send_json({
                    "type": "error",
                    "message": f"Agent error: {str(e)}"
                })
            except Exception:
                pass
        finally:
            agent_running = False

    try:
        while True:
            # Receive message from client
            data = await websocket.receive_json()
            msg_type = data.get("type")

            if msg_type == "start":
                # Validate we have a clinical note
                if not state.current_note:
                    await websocket.send_json({
                        "type": "error",
                        "message": "No clinical note available. Please analyze a transcript first."
                    })
                    continue

                # Stop any existing agent task
                if state.agent_task and not state.agent_task.done():
                    state.agent_task.cancel()
                    try:
                        await state.agent_task
                    except asyncio.CancelledError:
                        pass

                # Ensure VRAM is free
                manager.unload_current()

                # Initialize browser agent with model selection
                openemr_url = data.get("openemr_url", "http://localhost/openemr")
                llm_provider = data.get("llm_provider", "ollama")
                model = data.get("model")  # None uses provider default

                # Check for Gemini Computer Use mode (vision-based)
                use_computer_use = data.get("use_computer_use", False)

                if use_computer_use or llm_provider == "gemini_computer_use":
                    # ========== GEMINI COMPUTER USE MODE ==========
                    # This uses screenshots + coordinate-based actions (no DOM parsing)
                    logger.info(f"Starting Gemini Computer Use agent for {openemr_url}")

                    state.gemini_agent = GeminiComputerUseAgent(
                        on_status=lambda s: asyncio.create_task(send_status(s)),
                        on_screenshot=lambda img: asyncio.create_task(
                            websocket.send_json({
                                "type": "screenshot",
                                "data": base64.b64encode(img).decode()
                            })
                        )
                    )

                    # Start browser
                    success = await state.gemini_agent.start_browser(openemr_url)
                    if not success:
                        await websocket.send_json({
                            "type": "error",
                            "message": "Failed to start browser for Gemini Computer Use"
                        })
                        continue

                    # Build task from clinical note
                    task = data.get("task", "Fill out the patient information and clinical notes")

                    # Run Gemini Computer Use agent
                    async def run_gemini_agent():
                        try:
                            result = await state.gemini_agent.run_task(
                                task=task,
                                clinical_note=state.current_note,
                                credentials=data.get("credentials")
                            )
                            await websocket.send_json({
                                "type": "complete" if result.get("success") else "error",
                                **result
                            })
                        except Exception as e:
                            logger.error(f"Gemini agent error: {e}", exc_info=True)
                            await websocket.send_json({
                                "type": "error",
                                "message": str(e)
                            })

                    state.agent_task = asyncio.create_task(run_gemini_agent())
                    logger.info("Gemini Computer Use agent started")

                else:
                    # ========== DOM-BASED AGENT MODE ==========
                    # This uses DOM extraction + LLM (Ollama or Gemini text API)
                    if model is None:
                        if llm_provider == "gemini":
                            model = "gemini-2.0-flash-exp"
                        else:
                            model = "qwen2.5:3b"

                    logger.info(f"Starting browser agent for {openemr_url} with LLM: {llm_provider}:{model}")

                    state.browser_agent = BrowserAgent(
                        openemr_url=openemr_url,
                        on_status=lambda s: asyncio.create_task(send_status(s)),
                        planner_model=model,
                        llm_provider=llm_provider
                    )

                    # Start the agent
                    success = await state.browser_agent.start()
                    if not success:
                        await websocket.send_json({
                            "type": "error",
                            "message": "Failed to start browser"
                        })
                        continue

                    # Begin injection workflow
                    agent_generator = state.browser_agent.inject_clinical_note(
                        clinical_note=state.current_note,
                        patient_id=data.get("patient_id"),
                        credentials=data.get("credentials")
                    )

                    # Run the agent loop in background task
                    state.agent_task = asyncio.create_task(run_agent_loop(agent_generator))
                    logger.info("Agent loop started as background task")

            elif msg_type == "response":
                # User answered a question - signal the agent loop
                user_response_value["value"] = data.get("value", "")
                logger.info(f"User response for {data.get('field')}: {user_response_value['value'][:50]}...")
                pending_user_response.set()

            elif msg_type == "stop":
                # Stop the agent
                agent_running = False
                if state.agent_task and not state.agent_task.done():
                    state.agent_task.cancel()
                    try:
                        await state.agent_task
                    except asyncio.CancelledError:
                        pass
                if state.browser_agent:
                    await state.browser_agent.stop()
                    state.browser_agent = None
                    agent_generator = None
                if state.gemini_agent:
                    await state.gemini_agent.stop()
                    state.gemini_agent = None
                await websocket.send_json({"type": "stopped"})
                logger.info("Agent stopped by user")

            elif msg_type == "screenshot":
                # Manual screenshot request
                await send_screenshot()

            elif msg_type == "status":
                # Request current status
                if state.browser_agent:
                    page_state = await state.browser_agent.get_page_state()
                    await websocket.send_json({
                        "type": "page_state",
                        **page_state
                    })

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)
        try:
            await websocket.send_json({
                "type": "error",
                "message": str(e)
            })
        except Exception:
            pass
    finally:
        # Cleanup
        agent_running = False
        if state.agent_task and not state.agent_task.done():
            state.agent_task.cancel()
            try:
                await state.agent_task
            except asyncio.CancelledError:
                pass
        if state.browser_agent:
            await state.browser_agent.stop()
            state.browser_agent = None
        if state.gemini_agent:
            await state.gemini_agent.stop()
            state.gemini_agent = None
        state.active_websocket = None


# ==================== BROWSER TESTING ====================

@app.post("/test-browser")
async def test_browser(url: str = Form(default="http://localhost/openemr")):
    """
    Quick test that browser automation works.

    Launches browser, navigates to URL, captures title, then closes.
    """
    from playwright.async_api import async_playwright

    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=False)
            page = await browser.new_page()
            await page.goto(url, wait_until="domcontentloaded", timeout=15000)
            title = await page.title()
            screenshot = await page.screenshot()
            await browser.close()

        return {
            "status": "ok",
            "page_title": title,
            "url": url,
            "screenshot": base64.b64encode(screenshot).decode()
        }

    except Exception as e:
        logger.error(f"Browser test failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== MOCK EHR ====================

app.mount("/mock-ehr", StaticFiles(directory="mock_ehr", html=True), name="mock_ehr")


# ==================== RUN SERVER ====================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
