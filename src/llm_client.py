"""Local Ollama REST API client for CampusMind AI.

Communicates strictly with a localhost Ollama server (http://127.0.0.1:11434)
using non-streaming POST /api/chat requests. Cloud APIs and external hosts are
explicitly rejected.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import urlparse

import requests

from src.config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_STREAM,
    OLLAMA_TEMPERATURE,
    OLLAMA_TIMEOUT_SECONDS,
)
from src.utils import get_logger

logger = get_logger(__name__)

_ALLOWED_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class OllamaError(Exception):
    """Base exception for local Ollama client errors."""


class OllamaConnectionError(OllamaError):
    """Raised when the local Ollama server cannot be reached or times out."""


class OllamaModelError(OllamaError):
    """Raised when the configured model is missing or Ollama reports a model error."""


class OllamaResponseError(OllamaError):
    """Raised when Ollama returns a non-success HTTP status or malformed payload."""


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------
@dataclass
class LLMResponse:
    """Structured response returned by the local Ollama /api/chat endpoint."""

    content: str
    model: str
    generation_time: float  # seconds (wall-clock via perf_counter)
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None
    done_reason: Optional[str] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _validate_local_base_url(base_url: str) -> str:
    """Ensure base_url points strictly to a local HTTP Ollama endpoint."""
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a non-empty string.")

    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)

    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme in Ollama base_url: '{cleaned}'.")
    if parsed.hostname not in _ALLOWED_LOCAL_HOSTS:
        raise ValueError(
            f"Refusing non-local LLM endpoint '{cleaned}'. "
            "CampusMind AI only permits localhost Ollama URLs (127.0.0.1 / localhost)."
        )

    return cleaned


def _extract_error_message(response: Any) -> Optional[str]:
    """Best-effort extraction of an 'error' string from an Ollama HTTP error response."""
    try:
        data = response.json()
        if isinstance(data, dict) and data.get("error"):
            return str(data["error"])
    except Exception:
        pass
    text = getattr(response, "text", "")
    if isinstance(text, str) and text.strip():
        return text.strip()[:300]
    return None


def _optional_int(value: Any) -> Optional[int]:
    """Return int if value is an integer (excluding bool), otherwise None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
class OllamaClient:
    """Reusable non-streaming client for the local Ollama /api/chat REST API."""

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model: str = OLLAMA_MODEL,
        timeout: int = OLLAMA_TIMEOUT_SECONDS,
        num_ctx: int = OLLAMA_NUM_CTX,
        temperature: float = OLLAMA_TEMPERATURE,
        stream: bool = OLLAMA_STREAM,
        session: Optional[Any] = None,
    ) -> None:
        self.base_url = _validate_local_base_url(base_url)

        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string.")
        if timeout <= 0:
            raise ValueError("timeout must be a positive number of seconds.")
        if num_ctx <= 0:
            raise ValueError("num_ctx must be a positive integer.")
        if not (0.0 <= temperature <= 2.0):
            raise ValueError("temperature must be between 0.0 and 2.0.")
        if stream:
            raise ValueError("Streaming is disabled in CampusMind AI; stream must be False.")

        self.model = model.strip()
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.stream = False
        self._http = session if session is not None else requests

    @property
    def chat_url(self) -> str:
        """Full URL for Ollama chat completion endpoint."""
        return f"{self.base_url}/api/chat"

    @property
    def tags_url(self) -> str:
        """Full URL for listing locally installed Ollama models."""
        return f"{self.base_url}/api/tags"

    def health_check(self) -> dict[str, Any]:
        """Check whether local Ollama is reachable and whether self.model is available."""
        check_timeout = min(self.timeout, 5)
        try:
            response = self._http.get(self.tags_url, timeout=check_timeout)
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            logger.warning("Local Ollama health check failed: %s", exc)
            return {
                "reachable": False,
                "model_available": False,
                "available_models": [],
                "error": f"Could not reach local Ollama at {self.base_url}. Run: ollama serve",
            }
        except requests.exceptions.RequestException as exc:
            logger.warning("Unexpected Ollama health check error: %s", exc)
            return {
                "reachable": False,
                "model_available": False,
                "available_models": [],
                "error": str(exc),
            }

        if response.status_code != 200:
            return {
                "reachable": True,
                "model_available": False,
                "available_models": [],
                "error": f"Ollama returned HTTP {response.status_code} from /api/tags.",
            }

        try:
            data = response.json()
        except (ValueError, json.JSONDecodeError) as exc:
            return {
                "reachable": True,
                "model_available": False,
                "available_models": [],
                "error": f"Invalid JSON from Ollama /api/tags: {exc}",
            }

        models_raw = data.get("models", []) if isinstance(data, dict) else []
        available_models = [
            str(entry["name"])
            for entry in models_raw
            if isinstance(entry, dict) and isinstance(entry.get("name"), str)
        ]

        model_available = self.model in available_models
        error_msg = (
            None
            if model_available
            else f"Model '{self.model}' not found locally. Run: ollama pull {self.model}"
        )

        return {
            "reachable": True,
            "model_available": model_available,
            "available_models": available_models,
            "error": error_msg,
        }

    def chat(
        self,
        user_message: str,
        system_message: Optional[str] = None,
        temperature: Optional[float] = None,
        num_ctx: Optional[int] = None,
    ) -> LLMResponse:
        """Send a non-streaming chat request to local Ollama /api/chat."""
        if not isinstance(user_message, str) or not user_message.strip():
            raise ValueError("user_message must be a non-empty string.")

        eff_temp = self.temperature if temperature is None else temperature
        eff_num_ctx = self.num_ctx if num_ctx is None else num_ctx

        if not (0.0 <= eff_temp <= 2.0):
            raise ValueError("temperature must be between 0.0 and 2.0.")
        if eff_num_ctx <= 0:
            raise ValueError("num_ctx must be a positive integer.")

        messages: list[dict[str, str]] = []
        if system_message is not None:
            if not isinstance(system_message, str):
                raise TypeError("system_message must be a string or None.")
            stripped_sys = system_message.strip()
            if stripped_sys:
                messages.append({"role": "system", "content": stripped_sys})

        messages.append({"role": "user", "content": user_message.strip()})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": eff_temp,
                "num_ctx": eff_num_ctx,
            },
        }

        logger.info(
            "Sending chat request to local Ollama (model='%s', messages=%d, stream=False).",
            self.model,
            len(messages),
        )

        start_time = time.perf_counter()
        try:
            response = self._http.post(
                self.chat_url,
                json=payload,
                timeout=self.timeout,
            )
        except requests.exceptions.Timeout as exc:
            logger.error("Local Ollama request timed out after %ss.", self.timeout)
            raise OllamaConnectionError(
                f"Local Ollama timed out after {self.timeout}s while generating an answer."
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            logger.error("Could not connect to local Ollama at '%s': %s", self.chat_url, exc)
            raise OllamaConnectionError(
                f"Could not connect to local Ollama at {self.base_url}. "
                "Make sure Ollama is running (run: ollama serve)."
            ) from exc
        except requests.exceptions.RequestException as exc:
            logger.error("Ollama request failed: %s", exc)
            raise OllamaError(f"Failed to communicate with local Ollama: {exc}") from exc

        generation_time = time.perf_counter() - start_time

        # Handle HTTP error statuses explicitly
        status_code = getattr(response, "status_code", None)
        if status_code != 200:
            detail = _extract_error_message(response)
            if status_code == 404:
                msg = (
                    f"Ollama model '{self.model}' was not found (HTTP 404). "
                    f"Install it locally with: ollama pull {self.model}"
                )
                if detail:
                    msg = f"{msg} ({detail})"
                logger.error("%s", msg)
                raise OllamaModelError(msg)

            msg = f"Local Ollama returned HTTP {status_code}."
            if detail:
                msg = f"{msg} Detail: {detail}"
            logger.error("%s", msg)
            raise OllamaResponseError(msg)

        # Parse JSON response safely
        try:
            data = response.json()
        except (ValueError, json.JSONDecodeError) as exc:
            logger.error("Invalid JSON returned by Ollama: %s", exc)
            raise OllamaResponseError(
                "Local Ollama returned an invalid JSON response."
            ) from exc

        if not isinstance(data, dict):
            raise OllamaResponseError(
                f"Expected a JSON object from Ollama, got {type(data).__name__}."
            )

        if data.get("error"):
            err_msg = str(data["error"])
            logger.error("Ollama returned error payload: %s", err_msg)
            raise OllamaModelError(f"Local Ollama error: {err_msg}")

        message_obj = data.get("message")
        if not isinstance(message_obj, dict):
            raise OllamaResponseError(
                "Ollama response is missing the 'message' object."
            )

        content = message_obj.get("content")
        if not isinstance(content, str) or not content.strip():
            raise OllamaResponseError(
                "Ollama response returned empty or invalid message content."
            )

        response_model = str(data.get("model") or self.model)
        logger.info(
            "Received Ollama response in %.2fs (model='%s', chars=%d).",
            generation_time,
            response_model,
            len(content.strip()),
        )

        return LLMResponse(
            content=content.strip(),
            model=response_model,
            generation_time=generation_time,
            prompt_eval_count=_optional_int(data.get("prompt_eval_count")),
            eval_count=_optional_int(data.get("eval_count")),
            done_reason=str(data["done_reason"]) if data.get("done_reason") is not None else None,
        )
