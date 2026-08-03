"""Urdu processor.

Arabic script with the Urdu letter inventory (ٹ ڈ ڑ ں ے ہ ھ) and its own
punctuation: the full stop is the danda ``۔`` (U+06D4), not ``.``.

Like Persian, Urdu uses ZWNJ inside words and is normally written without
diacritics.
"""

from __future__ import annotations

import re
import unicodedata

from lisan.domain.models import Script
from lisan.languages.arabic import DIACRITICS_RE, TATWEEL_RE
from lisan.languages.base import BaseLanguageProcessor, register_language

ZWNJ = "‌"

#: Fold Arabic letterforms onto Urdu ones for lookup consistency.
_URDU_FOLD = str.maketrans({"ي": "ی", "ك": "ک", "ة": "ہ", "ه": "ہ", "أ": "ا", "إ": "ا"})
_URDU_DIGITS = str.maketrans({chr(0x06F0 + i): str(i) for i in range(10)})

_URDU_WORD_RE = re.compile(r"[ء-ۿ‌]+" r"|[A-Za-z]+" r"|\d+")


@register_language
class UrduProcessor(BaseLanguageProcessor):
    """Processor for Urdu."""

    code = "ur"
    name = "Urdu"
    script = Script.ARABIC
    #: Danda is the primary sentence terminator.
    sentence_terminators = "۔.!?؟…"
    needs_transliteration = True

    _word_re = _URDU_WORD_RE

    def normalize(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text)
        text = DIACRITICS_RE.sub("", text)
        text = TATWEEL_RE.sub("", text)
        text = text.translate(_URDU_FOLD)
        text = text.translate(_URDU_DIGITS)
        text = text.replace(ZWNJ, " ")
        return self.collapse_whitespace(text)

    def normalize_light(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text)
        return self.collapse_whitespace(TATWEEL_RE.sub("", text))

    def split_clauses(self, text: str) -> list[str]:
        parts = re.split(r"\s*[،؛,;:]\s*", text.strip())
        return [p.strip() for p in parts if p.strip()]

    def _timing_key(self, text: str) -> str:
        return self.normalize(text).replace(" ", "")


__all__ = ["UrduProcessor"]
