"""OpenAI-compatible LLM provider.

Covers a wide range of backends through one interface, because most of the
ecosystem now speaks this protocol:

* ``llama-server`` (llama.cpp's own HTTP server)
* vLLM, LM Studio, LocalAI, text-generation-webui
* Any hosted endpoint with an OpenAI-shaped API

This is what keeps the project from being locked to Ollama, and it is also
how a user *opts in* to a cloud provider -- never the default, and never
silently. An API key is only sent when the user configures one.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import httpx

from lisan.errors import LLMUnavailableError, ProviderError
from lisan.providers.base import LLMMessage, LLMResponse
from lisan.providers.registry import register

logger = logging.getLogger(__name__)


class OpenAICompatibleProvider:
    """Chat-completions client for any OpenAI-compatible server."""

    name = "openai-compatible"
    supports_structured_output = True

    def __init__(
        self,
        model: str = "local-model",
        base_url: str = "http://127.0.0.1:8080/v1",
        api_key: str | None = None,
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_tokens: int = 2048,
        timeout: float = 180.0,
        max_retries: int = 2,
        **_: Any,
    ) -> None:
        self.model = model
        self.base_url = self._normalise(base_url)
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries

    @staticmethod
    def _normalise(base_url: str) -> str:
        """Accept a base URL with or without the ``/v1`` suffix."""
        url = base_url.rstrip("/")
        return url if url.endswith("/v1") else f"{url}/v1"

    @property
    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def is_available(self) -> tuple[bool, str | None]:
        try:
            with httpx.Client(timeout=5.0) as client:
                response = client.get(f"{self.base_url}/models", headers=self._headers)
                if response.status_code == 401:
                    return False, "Authentication failed. Check LISAN_LLM__API_KEY."
                response.raise_for_status()
        except httpx.ConnectError:
            return False, (
                f"No server at {self.base_url}.\n"
                "For llama.cpp, start one with:\n"
                "    llama-server -m model.gguf --port 8080"
            )
        except Exception as exc:
            return False, f"Could not reach {self.base_url}: {exc}"
        return True, None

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
            "temperature": self.temperature if temperature is None else temperature,
            "top_p": self.top_p,
            "max_tokens": max_tokens or self.max_tokens,
            "stream": False,
        }
        if schema is not None:
            # The modern spec; llama.cpp, vLLM and LM Studio all accept it.
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "lisan_response",
                    "schema": schema,
                    "strict": True,
                },
            }

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._request(payload)
            except _SchemaUnsupportedError:
                # Older servers reject json_schema; fall back to plain JSON
                # mode, which still helps and is widely supported.
                logger.info("Server rejected json_schema; falling back to json_object")
                payload["response_format"] = {"type": "json_object"}
                continue
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(2**attempt)
                    continue
            except httpx.ConnectError as exc:
                raise LLMUnavailableError(
                    f"Could not reach the model server at {self.base_url}.",
                    remedy=(
                        "Start your server, or point Lisan at the right address:\n"
                        "    LISAN_LLM__BASE_URL=http://host:port/v1"
                    ),
                    detail=str(exc),
                ) from exc

        raise ProviderError(
            "The language model did not respond.",
            remedy="Check the server is running, or raise LISAN_LLM__TIMEOUT.",
            detail=str(last_error),
        )

    def _request(self, payload: dict[str, Any]) -> LLMResponse:
        started = time.monotonic()
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers,
            )

            if response.status_code == 400 and "response_format" in response.text:
                raise _SchemaUnsupportedError()
            if response.status_code == 401:
                raise ProviderError(
                    "The model server rejected the API key.",
                    remedy="Check LISAN_LLM__API_KEY is correct.",
                )
            if response.status_code == 429:
                raise ProviderError(
                    "The model server is rate-limiting requests.",
                    remedy="Wait a moment, or lower LISAN_LLM__CONCURRENCY.",
                )
            if response.status_code >= 400:
                raise ProviderError(
                    f"The model server returned HTTP {response.status_code}.",
                    detail=response.text[:500],
                )

            data = response.json()

        elapsed = int((time.monotonic() - started) * 1000)
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                "The model server returned an unexpected response shape.",
                detail=json.dumps(data)[:500],
            ) from exc

        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            model=data.get("model", self.model),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_ms=elapsed,
        )


class _SchemaUnsupportedError(Exception):
    """Internal signal that the server does not accept json_schema."""


@register("llm", "openai-compatible")
def _make_openai_compatible(**kwargs: Any) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(**kwargs)


@register("llm", "llamacpp")
def _make_llamacpp(
    base_url: str = "http://127.0.0.1:8080", **kwargs: Any
) -> OpenAICompatibleProvider:
    """llama.cpp's ``llama-server``, which speaks the OpenAI protocol."""
    kwargs.pop("base_url", None)
    provider = OpenAICompatibleProvider(base_url=base_url, **kwargs)
    provider.name = "llamacpp"
    return provider


__all__ = ["OpenAICompatibleProvider"]
