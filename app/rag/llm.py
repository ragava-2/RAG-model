"""Groq LLM service wrapper with singleton client caching and structured error handling."""

from __future__ import annotations

import hashlib
import logging
import threading
from typing import Any, Optional, Sequence

import groq
from groq import Groq

from app.config import Settings

logger = logging.getLogger(__name__)

_CLIENT_LOCK = threading.Lock()
_CLIENT_CACHE: dict[tuple[str, float], Groq] = {}


class LLMError(Exception):
    """Base exception for Groq LLM failures."""


class MissingAPIKeyError(LLMError):
    """Raised when GROQ_API_KEY is missing or left as a placeholder."""


class LLMAuthenticationError(LLMError):
    """Raised when Groq rejects the configured API key."""


class LLMRateLimitError(LLMError):
    """Raised when Groq rate limits or quotas are exceeded."""


class LLMModelUnavailableError(LLMError):
    """Raised when the configured Groq model is unavailable or invalid."""


class LLMTimeoutError(LLMError):
    """Raised when a Groq API call times out."""


class LLMConnectionError(LLMError):
    """Raised when Groq cannot be reached due to network connectivity issues."""


def _is_valid_api_key(api_key: Optional[str]) -> bool:
    if not api_key or not api_key.strip():
        return False
    lowered = api_key.strip().lower()
    placeholders = {"your_actual_groq_api_key", "your-groq-api-key", "changeme"}
    return lowered not in placeholders


def _get_cached_groq_client(api_key: str, timeout_seconds: float) -> Groq:
    """Initialize and reuse a single Groq client instance per credential digest and timeout."""
    key_digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    cache_key = (key_digest, float(timeout_seconds))
    cached = _CLIENT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    with _CLIENT_LOCK:
        cached = _CLIENT_CACHE.get(cache_key)
        if cached is None:
            cached = Groq(api_key=api_key, timeout=timeout_seconds)
            _CLIENT_CACHE[cache_key] = cached
            logger.info("Initialized reusable Groq client (timeout=%.1fs).", timeout_seconds)
        return cached


class GroqLLMService:
    """Reusable Groq chat completion service for grounded RAG responses."""

    def __init__(
        self,
        api_key: Optional[str],
        model: str = "llama-3.3-70b-versatile",
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout_seconds: float = 30.0,
        client: Optional[Any] = None,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("Groq model name must not be empty.")
        if temperature < 0.0 or temperature > 2.0:
            raise ValueError(f"temperature must be between 0.0 and 2.0, got {temperature}.")
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}.")

        self._api_key = api_key.strip() if isinstance(api_key, str) else None
        self.model = model.strip()
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_seconds = float(timeout_seconds)
        self._injected_client = client

    @property
    def is_configured(self) -> bool:
        """Return True when a non-placeholder Groq API key (or injected client) is available."""
        return self._injected_client is not None or _is_valid_api_key(self._api_key)

    def _get_client(self) -> Any:
        if self._injected_client is not None:
            return self._injected_client
        if not _is_valid_api_key(self._api_key):
            raise MissingAPIKeyError(
                "GROQ_API_KEY is not configured. Add a valid key to .env to enable AI answers."
            )
        return _get_cached_groq_client(self._api_key, self.timeout_seconds)  # type: ignore[arg-type]

    def generate_answer(
        self,
        system_prompt: str,
        user_prompt: str,
        history_messages: Optional[Sequence[dict[str, str]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
    ) -> str:
        """
        Send system prompt, optional conversation history, and grounded user prompt to Groq.

        Does not silently substitute an unavailable model.
        """
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must not be empty.")
        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("user_prompt must not be empty.")

        active_model = (model or self.model).strip()
        active_temp = self.temperature if temperature is None else float(temperature)
        active_max_tokens = self.max_tokens if max_tokens is None else int(max_tokens)

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt.strip()}]
        if history_messages:
            for msg in history_messages:
                role = msg.get("role")
                content = (msg.get("content") or "").strip()
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_prompt.strip()})

        client = self._get_client()
        logger.info(
            "Calling Groq chat completions (model=%s, messages=%d, max_tokens=%d, temp=%.2f)",
            active_model,
            len(messages),
            active_max_tokens,
            active_temp,
        )

        try:
            completion = client.chat.completions.create(
                model=active_model,
                messages=messages,
                temperature=active_temp,
                max_tokens=active_max_tokens,
            )
        except groq.AuthenticationError as exc:
            logger.error("Groq authentication failed.")
            raise LLMAuthenticationError(
                "Groq API authentication failed. Please verify GROQ_API_KEY in .env."
            ) from exc
        except groq.RateLimitError as exc:
            logger.warning("Groq rate limit exceeded: %s", exc)
            raise LLMRateLimitError(
                "Groq API rate limit exceeded. Please wait a moment and try again."
            ) from exc
        except groq.APITimeoutError as exc:
            logger.warning("Groq request timed out after %.1fs.", self.timeout_seconds)
            raise LLMTimeoutError(
                "The Groq AI service timed out while generating a response. Please try again."
            ) from exc
        except groq.APIConnectionError as exc:
            logger.error("Groq connection error: %s", exc)
            raise LLMConnectionError(
                "Unable to connect to the Groq API. Check your network connection and try again."
            ) from exc
        except groq.NotFoundError as exc:
            logger.error("Configured Groq model '%s' is unavailable: %s", active_model, exc)
            raise LLMModelUnavailableError(
                f"Configured Groq model '{active_model}' is unavailable for this account."
            ) from exc
        except groq.BadRequestError as exc:
            detail = str(exc).lower()
            if "model" in detail and ("not found" in detail or "decommissioned" in detail or "does not exist" in detail or "unavailable" in detail):
                logger.error("Groq model '%s' rejected: %s", active_model, exc)
                raise LLMModelUnavailableError(
                    f"Configured Groq model '{active_model}' is unavailable or unsupported."
                ) from exc
            logger.error("Groq bad request error: %s", exc)
            raise LLMError(f"Groq API rejected the request: {exc}") from exc
        except groq.APIError as exc:
            logger.error("Groq API error: %s", exc)
            raise LLMError(f"Groq API error: {exc}") from exc
        except Exception as exc:
            logger.exception("Unexpected error calling Groq API: %s", exc)
            raise LLMError("An unexpected error occurred while generating the AI response.") from exc

        choices = getattr(completion, "choices", None) or []
        if not choices:
            raise LLMError("Groq API returned no completion choices.")

        raw_content = getattr(choices[0].message, "content", None) or ""
        answer = raw_content.strip()
        if not answer:
            raise LLMError(
                f"Groq model '{active_model}' returned an empty response. "
                "Try increasing GROQ_MAX_TOKENS or checking the prompt."
            )

        usage = getattr(completion, "usage", None)
        if usage is not None:
            logger.info(
                "Groq completion succeeded (prompt_tokens=%s, completion_tokens=%s)",
                getattr(usage, "prompt_tokens", "?"),
                getattr(usage, "completion_tokens", "?"),
            )

        return answer


_SERVICE_LOCK = threading.Lock()
_SERVICE_CACHE: dict[tuple[str, str, float, int, float], GroqLLMService] = {}


def get_llm_service(settings: Settings) -> GroqLLMService:
    """Return a cached GroqLLMService instance configured from Settings."""
    api_key = settings.groq_api_key or ""
    key_digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    cache_key = (
        key_digest,
        settings.groq_model,
        settings.groq_temperature,
        settings.groq_max_tokens,
        settings.groq_timeout_seconds,
    )
    service = _SERVICE_CACHE.get(cache_key)
    if service is not None:
        return service

    with _SERVICE_LOCK:
        service = _SERVICE_CACHE.get(cache_key)
        if service is None:
            service = GroqLLMService(
                api_key=settings.groq_api_key,
                model=settings.groq_model,
                temperature=settings.groq_temperature,
                max_tokens=settings.groq_max_tokens,
                timeout_seconds=settings.groq_timeout_seconds,
            )
            _SERVICE_CACHE[cache_key] = service
        return service
