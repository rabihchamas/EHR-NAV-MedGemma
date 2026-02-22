"""
Sequential model loading for 4GB VRAM constraint.
Only ONE model loaded at a time.
"""

import gc
import torch
import requests
from typing import Optional, Callable, Any
from enum import Enum
import logging

logger = logging.getLogger(__name__)

# Ollama API endpoint
OLLAMA_API_BASE = "http://localhost:11434"


class ModelSlot(Enum):
    TRANSCRIPTION = "transcription"
    CLINICAL = "clinical"
    BROWSER_AGENT = "browser_agent"  # Ollama models for browser agent


class ModelManager:
    """
    Singleton manager for GPU model lifecycle.
    Ensures only one heavy model is loaded at a time to stay within VRAM budget.
    Also manages Ollama models which run in a separate process.
    """
    _instance = None
    _current_model: Any = None
    _current_slot: Optional[ModelSlot] = None
    _ollama_model_loaded: Optional[str] = None  # Track which Ollama model is loaded

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def unload_ollama(self):
        """
        Unload any Ollama models from GPU memory.

        Uses keep_alive=0 to immediately unload the model.
        """
        if self._ollama_model_loaded:
            try:
                logger.info(f"Unloading Ollama model: {self._ollama_model_loaded}")
                # Send request with keep_alive=0 to unload model
                response = requests.post(
                    f"{OLLAMA_API_BASE}/api/generate",
                    json={
                        "model": self._ollama_model_loaded,
                        "prompt": "",
                        "keep_alive": 0
                    },
                    timeout=10
                )
                if response.status_code == 200:
                    logger.info(f"Ollama model {self._ollama_model_loaded} unloaded")
                else:
                    logger.warning(f"Ollama unload returned status {response.status_code}")
            except requests.exceptions.RequestException as e:
                logger.warning(f"Failed to unload Ollama model: {e}")
            finally:
                self._ollama_model_loaded = None

    def set_ollama_model(self, model_name: str):
        """Track which Ollama model is currently loaded."""
        self._ollama_model_loaded = model_name
        self._current_slot = ModelSlot.BROWSER_AGENT

    def unload_current(self):
        """Aggressively free VRAM from both PyTorch and Ollama models."""
        # Unload Ollama models first (separate process)
        self.unload_ollama()

        # Unload PyTorch models
        if self._current_model is not None:
            logger.info(f"Unloading {self._current_slot.value}")
            del self._current_model
            self._current_model = None
            self._current_slot = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

    def load(self, slot: ModelSlot, loader_fn: Callable) -> Any:
        """Load model, unloading current if different slot."""
        if self._current_slot == slot and self._current_model is not None:
            return self._current_model

        self.unload_current()
        logger.info(f"Loading {slot.value}")
        self._current_model = loader_fn()
        self._current_slot = slot
        return self._current_model

    def get_current_slot(self) -> Optional[ModelSlot]:
        """Get currently loaded model slot."""
        return self._current_slot

    def is_loaded(self, slot: ModelSlot) -> bool:
        """Check if a specific slot is currently loaded."""
        return self._current_slot == slot and self._current_model is not None

    def get_status(self) -> dict:
        """Get current status including VRAM usage."""
        status = {
            "current_slot": self._current_slot.value if self._current_slot else None,
            "model_loaded": self._current_model is not None
        }
        if torch.cuda.is_available():
            status["vram_allocated_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
            status["vram_reserved_gb"] = round(torch.cuda.memory_reserved() / 1e9, 2)
            status["vram_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        else:
            status["cuda_available"] = False
        return status


# Global singleton instance
manager = ModelManager()
