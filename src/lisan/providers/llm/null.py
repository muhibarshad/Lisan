"""Null LLM provider.

Used by ``--no-llm`` and as the automatic fallback when no model server is
reachable. It makes the degradation path explicit: the pipeline still runs,
producing a transcript with rule-based morphology and transliteration, and
every LLM-dependent field is simply absent rather than fabricated.

Returning nothing is the correct behaviour for a language-learning tool. An
invented explanation is worse than a missing one.
"""

from __future__ import annotations

from typing import Any

from lisan.providers.base import LLMMessage, LLMResponse
from lisan.providers.registry import register


class NullLLMProvider:
    """A provider that generates nothing, successfully."""

    name = "null"
    supports_structured_output = False

    def __init__(self, **_: Any) -> None:
        pass

    def is_available(self) -> tuple[bool, str | None]:
        return True, None

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        # An empty JSON object parses cleanly and yields no fields, which is
        # exactly the "no information" signal downstream stages expect.
        return LLMResponse(text="{}" if schema else "", model="null", latency_ms=0)


@register("llm", "null")
def _make_null(**kwargs: Any) -> NullLLMProvider:
    return NullLLMProvider(**kwargs)


__all__ = ["NullLLMProvider"]
