"""Ollama LLM provider.

The default local backend because it is the least friction for a new user:
one install, ``ollama pull``, done.

Structured output uses Ollama's ``format`` field, which accepts a JSON schema
and is implemented on top of llama.cpp's GBNF grammars. Output is constrained
during sampling, so malformed JSON is not merely unlikely -- it is impossible.
That matters here: the pipeline parses every LLM response, and a stray
markdown fence would otherwise cost a retry.

Ollama's own docs note the schema is *not* injected into the prompt, so the
prompt must still describe the expected shape. :mod:`lisan.pipeline.prompts`
does exactly that.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from lisan.errors import LLMUnavailableError, ModelNotFoundError, ProviderError
from lisan.providers.base import LLMMessage, LLMResponse
from lisan.providers.registry import register

logger = logging.getLogger(__name__)


class OllamaProvider:
    """Talks to an Ollama server over its HTTP API."""

    name = "ollama"
    supports_structured_output = True

    def __init__(
        self,
        model: str = "qwen3:4b-instruct-2507-q4_K_M",
        base_url: str = "http://127.0.0.1:11434",
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_tokens: int = 2048,
        timeout: float = 180.0,
        max_retries: int = 2,
        context_length: int = 8192,
        **_: Any,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.context_length = context_length

    # -- availability -----------------------------------------------------

    def is_available(self) -> tuple[bool, str | None]:
        """Check the server is up *and* the configured model is present."""
        try:
            with httpx.Client(timeout=5.0) as client:
                response = client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                payload = response.json()
        except httpx.ConnectError:
            return False, f"No Ollama server at {self.base_url}. Start it with: ollama serve"
        except Exception as exc:
            return False, f"Could not reach Ollama at {self.base_url}: {exc}"

        installed = {m.get("name", "") for m in payload.get("models", [])}
        if self.model in installed:
            return True, None
        # Ollama treats a bare name as ':latest'.
        if f"{self.model}:latest" in installed or any(
            n.split(":")[0] == self.model.split(":")[0] for n in installed
        ):
            return True, None
        return False, (
            f"Model '{self.model}' is not installed. Get it with:\n"
            f"    ollama pull {self.model}"
        )

    def list_models(self) -> list[str]:
        try:
            with httpx.Client(timeout=5.0) as client:
                response = client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                return [m.get("name", "") for m in response.json().get("models", [])]
        except Exception:
            return []

    # -- generation -------------------------------------------------------

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {
                "temperature": self.temperature if temperature is None else temperature,
                "top_p": self.top_p,
                "num_predict": max_tokens or self.max_tokens,
                "num_ctx": self.context_length,
            },
        }
        if schema is not None:
            # Grammar-constrained decoding: the response cannot violate this.
            payload["format"] = schema

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._request(payload)
            # ConnectError is caught before NetworkError because it is a
            # subclass of it, and it means something different: nothing is
            # listening. Retrying only delays an error the user must fix.
            except httpx.ConnectError as exc:
                raise LLMUnavailableError.ollama(self.base_url, str(exc)) from exc
            except httpx.TimeoutException as exc:
                last_error = exc
                # Timeouts get a single retry, not the full budget. The first
                # request can be slow purely because Ollama was loading the
                # model into RAM, and a retry against a warm model then
                # succeeds. But if a warm model is still too slow, the same
                # request times out again -- so N retries just make the user
                # wait N x timeout to learn the same thing.
                if attempt < min(1, self.max_retries):
                    logger.warning(
                        "Ollama timed out after %.0fs (the model may have been "
                        "loading); retrying once",
                        self.timeout,
                    )
                    continue
                raise ProviderError(
                    f"The language model did not reply within {self.timeout:.0f}s.",
                    remedy=(
                        "CPU inference is slow, and this is usually too little "
                        "time rather than a fault:\n"
                        "  - allow longer:        LISAN_LLM__TIMEOUT=600\n"
                        "  - use a smaller model: ollama pull qwen3:1.7b\n"
                        "  - skip generated content entirely: --no-llm"
                    ),
                    detail=str(exc),
                ) from exc
            except httpx.NetworkError as exc:
                last_error = exc
                if attempt < self.max_retries:
                    delay = 2**attempt
                    logger.warning(
                        "Ollama request failed (%s), retrying in %ds", exc, delay
                    )
                    time.sleep(delay)
                    continue

        raise ProviderError(
            "The connection to the language model kept failing.",
            remedy="Check Ollama is running and responsive:\n    ollama ps",
            detail=str(last_error),
        )

    def _request(self, payload: dict[str, Any]) -> LLMResponse:
        started = time.monotonic()
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(f"{self.base_url}/api/chat", json=payload)

            if response.status_code == 404:
                raise ModelNotFoundError.ollama(self.model, self.base_url)
            if response.status_code >= 400:
                raise ProviderError(
                    f"Ollama returned HTTP {response.status_code}.",
                    remedy="Check the Ollama server logs for details.",
                    detail=response.text[:500],
                )

            data = response.json()

        elapsed = int((time.monotonic() - started) * 1000)
        text = (data.get("message") or {}).get("content", "")

        return LLMResponse(
            text=text,
            model=data.get("model", self.model),
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            latency_ms=elapsed,
        )


@register("llm", "ollama")
def _make_ollama(**kwargs: Any) -> OllamaProvider:
    return OllamaProvider(**kwargs)


__all__ = ["OllamaProvider"]
