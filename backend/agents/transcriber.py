"""
Whisper Small for medical transcription.
~0.5GB VRAM, good accuracy for clear clinical audio.
"""

import whisper
import torch
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_model: Optional[whisper.Whisper] = None


def load_whisper_small() -> whisper.Whisper:
    """
    Load Whisper Small model onto GPU.

    ModelManager should unload Ollama models first to free VRAM.

    Returns:
        Loaded Whisper model
    """
    global _model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading Whisper Small model on {device}...")
    _model = whisper.load_model("base", device=device)
    logger.info(f"Whisper Small loaded successfully on {device}")
    return _model


def transcribe(audio_path: str, language: str = "en") -> dict:
    """
    Transcribe audio file.

    Args:
        audio_path: Path to audio file (wav, mp3, etc.)
        language: Language code (default: English)

    Returns:
        dict with:
            - text: Full transcript
            - segments: List of timestamped segments
            - language: Detected/specified language
    """
    global _model
    if _model is None:
        raise RuntimeError("Whisper not loaded. Call load_whisper_small() first.")

    if not Path(audio_path).exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    logger.info(f"Transcribing: {audio_path}")

    # fp16 only works on CUDA
    use_fp16 = str(_model.device) == "cuda"

    result = _model.transcribe(
        audio_path,
        language=language,
        task="transcribe",
        fp16=use_fp16,
        verbose=False,
        condition_on_previous_text=True,
        initial_prompt="This is a medical consultation between a doctor and patient."
    )

    transcript = {
        "text": result["text"].strip(),
        "segments": [
            {
                "id": segment["id"],
                "start": round(segment["start"], 2),
                "end": round(segment["end"], 2),
                "text": segment["text"].strip()
            }
            for segment in result["segments"]
        ],
        "language": result.get("language", language)
    }

    logger.info(f"Transcription complete: {len(transcript['text'])} characters, {len(transcript['segments'])} segments")

    return transcript


def get_model() -> Optional[whisper.Whisper]:
    """Get the current model instance."""
    return _model


def cleanup():
    """Clear model reference (actual unload handled by ModelManager)."""
    global _model
    _model = None
    logger.info("Whisper model reference cleared")
