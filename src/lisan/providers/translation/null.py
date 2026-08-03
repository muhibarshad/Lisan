"""Null translation provider: returns nothing rather than guessing."""

from __future__ import annotations

from typing import Any

from lisan.providers.registry import register


class NullTranslationProvider:
    name = "null"

    def __init__(self, **_: Any) -> None:
        pass

    def is_available(self) -> tuple[bool, str | None]:
        return True, None

    def translate(
        self, texts: list[str], source_language: str, target_language: str
    ) -> list[str]:
        return ["" for _ in texts]


@register("translation", "null")
def _make_null_translation(**kwargs: Any) -> NullTranslationProvider:
    return NullTranslationProvider(**kwargs)


__all__ = ["NullTranslationProvider"]
