"""LLM-backed translation.

The default translation provider. It reuses the instruction model already
required for contextual explanation, so the standard install needs one model
rather than two -- a real benefit on a CPU-only machine.

Dedicated NMT (Opus-MT, MADLAD-400) remains available for users who want it;
both are Apache-2.0. NLLB-200 is deliberately unsupported as a default: it is
CC-BY-NC, and shipping it would make the project non-commercial by proxy.

Line-level translation lives in the analysis stage, where the LLM produces
literal, natural and contextual readings in a single structured call. This
provider covers the simpler batch case and the ``TranslationProvider``
interface.
"""

from __future__ import annotations

import json
from typing import Any

from lisan.providers.base import LLMMessage, LLMProvider
from lisan.providers.registry import register

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "translations": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["translations"],
}


class LLMTranslationProvider:
    """Batch translation through the configured LLM."""

    name = "llm"

    def __init__(self, llm: LLMProvider | None = None, **_: Any) -> None:
        self.llm = llm

    def is_available(self) -> tuple[bool, str | None]:
        if self.llm is None:
            return False, "No LLM provider is configured."
        return self.llm.is_available()

    def translate(
        self, texts: list[str], source_language: str, target_language: str
    ) -> list[str]:
        if not texts or self.llm is None:
            return ["" for _ in texts]

        numbered = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts))
        messages = [
            LLMMessage(
                role="system",
                content=(
                    "You are a precise translator. Translate each numbered line "
                    f"from {source_language} into {target_language}. Return JSON "
                    'of the form {"translations": ["...", "..."]} with exactly '
                    f"{len(texts)} entries, in the same order. Translate only; "
                    "do not explain or add commentary."
                ),
            ),
            LLMMessage(role="user", content=numbered),
        ]

        response = self.llm.complete(messages, schema=_SCHEMA)
        try:
            payload = json.loads(response.text or "{}")
            out = [str(t) for t in payload.get("translations", [])]
        except (json.JSONDecodeError, TypeError, AttributeError):
            return ["" for _ in texts]

        # Never let a length mismatch misalign translations with their lines.
        if len(out) != len(texts):
            out = (out + [""] * len(texts))[: len(texts)]
        return out


@register("translation", "llm")
def _make_llm_translation(llm: Any = None, **kwargs: Any) -> LLMTranslationProvider:
    return LLMTranslationProvider(llm=llm, **kwargs)


__all__ = ["LLMTranslationProvider"]
