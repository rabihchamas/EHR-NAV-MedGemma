"""
LLM Provider abstraction for Navigator.

Supports multiple backends:
- Ollama (local, e.g., qwen2.5:3b)
- Gemini (API, e.g., gemini-2.0-flash)

Allows runtime switching for debugging model capability issues.
"""

import asyncio
import os
import json
import logging
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, Optional
from enum import Enum

logger = logging.getLogger(__name__)

# Thread pool for blocking calls
_executor = ThreadPoolExecutor(max_workers=2)


class LLMProvider(Enum):
    """Available LLM providers."""
    OLLAMA = "ollama"
    GEMINI = "gemini"


class BaseLLM(ABC):
    """Base class for LLM providers."""

    @abstractmethod
    async def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        """Send a chat request and return the response text."""
        pass

    @abstractmethod
    def get_name(self) -> str:
        """Return provider/model name for logging."""
        pass


class OllamaLLM(BaseLLM):
    """Ollama local model provider."""

    def __init__(self, model: str = "qwen2.5:3b", timeout: int = 30, max_retries: int = 3):
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def get_name(self) -> str:
        return f"ollama:{self.model}"

    async def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        import ollama

        def _call():
            return ollama.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                options={
                    "temperature": temperature,
                    "num_predict": 256
                }
            )

        last_error = None
        for attempt in range(self.max_retries):
            try:
                loop = asyncio.get_event_loop()
                response = await asyncio.wait_for(
                    loop.run_in_executor(_executor, _call),
                    timeout=self.timeout
                )
                return response["message"]["content"]

            except asyncio.TimeoutError:
                last_error = f"Timeout after {self.timeout}s"
                logger.warning(f"Ollama attempt {attempt + 1}: {last_error}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(1)

            except Exception as e:
                last_error = str(e)
                logger.error(f"Ollama error (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(1)

        raise RuntimeError(f"Ollama failed after {self.max_retries} attempts: {last_error}")


class GeminiLLM(BaseLLM):
    """Google Gemini API provider."""

    def __init__(self, model: str = "gemini-2.0-flash-exp", api_key: Optional[str] = None):
        self.model = model
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Gemini API key required. Set GOOGLE_API_KEY or GEMINI_API_KEY environment variable."
            )
        self._client = None

    def get_name(self) -> str:
        return f"gemini:{self.model}"

    def _get_client(self):
        if self._client is None:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self._client = genai.GenerativeModel(self.model)
            except ImportError:
                raise ImportError(
                    "google-generativeai package required for Gemini. "
                    "Install with: pip install google-generativeai"
                )
        return self._client

    async def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        def _call():
            client = self._get_client()
            # Gemini doesn't have system messages, so we prepend to user prompt
            combined_prompt = f"{system_prompt}\n\n---\n\n{user_prompt}"
            response = client.generate_content(
                combined_prompt,
                generation_config={
                    "temperature": temperature,
                    "max_output_tokens": 256,
                }
            )
            return response.text

        try:
            loop = asyncio.get_event_loop()
            response = await asyncio.wait_for(
                loop.run_in_executor(_executor, _call),
                timeout=60  # Gemini can be slower
            )
            return response

        except asyncio.TimeoutError:
            raise RuntimeError("Gemini API timeout after 60s")
        except Exception as e:
            raise RuntimeError(f"Gemini API error: {e}")


def create_llm(
    provider: str = "ollama",
    model: Optional[str] = None,
    **kwargs
) -> BaseLLM:
    """
    Factory function to create an LLM provider.

    Args:
        provider: "ollama" or "gemini"
        model: Model name (defaults to provider-specific default)
        **kwargs: Additional provider-specific arguments

    Returns:
        BaseLLM instance

    Examples:
        # Local Ollama
        llm = create_llm("ollama", "qwen2.5:3b")

        # Gemini API
        llm = create_llm("gemini", "gemini-2.0-flash-exp")
    """
    provider = provider.lower()

    if provider == "ollama":
        model = model or "qwen2.5:3b"
        return OllamaLLM(model=model, **kwargs)

    elif provider == "gemini":
        model = model or "gemini-2.0-flash-exp"
        return GeminiLLM(model=model, **kwargs)

    else:
        raise ValueError(f"Unknown LLM provider: {provider}. Supported: ollama, gemini")


# Default provider for backward compatibility
_default_provider: Optional[BaseLLM] = None


def get_default_llm() -> BaseLLM:
    """Get or create the default LLM provider."""
    global _default_provider
    if _default_provider is None:
        _default_provider = create_llm("ollama", "qwen2.5:3b")
    return _default_provider


def set_default_llm(provider: str, model: Optional[str] = None, **kwargs):
    """Set the default LLM provider."""
    global _default_provider
    _default_provider = create_llm(provider, model, **kwargs)
    logger.info(f"Default LLM set to: {_default_provider.get_name()}")
