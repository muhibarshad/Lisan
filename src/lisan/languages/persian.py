"""Persian (Farsi) processor.

Arabic script with Persian-specific conventions:

* Persian yeh (ی) and kaf (ک) differ in codepoint from their Arabic
  counterparts and are folded for lookup.
* Zero-width non-joiner (ZWNJ, U+200C) separates morphemes *inside* an
  orthographic word (e.g. plural می‌روم), so it must not be treated as
  whitespace nor silently deleted.
* Persian rarely writes diacritics, so vocalisation is not assumed.
"""

from __future__ import annotations

import re
import unicodedata

from lisan.domain.models import Script
from lisan.languages.arabic import DIACRITICS_RE, TATWEEL_RE
from lisan.languages.base import BaseLanguageProcessor, register_language

ZWNJ = "‌"

#: Fold Arabic forms onto their Persian equivalents (the reverse of Arabic).
_PERSIAN_FOLD = str.maketrans({"ي": "ی", "ك": "ک", "ة": "ه", "أ": "ا", "إ": "ا", "آ": "ا"})
_PERSIAN_DIGITS = str.maketrans({chr(0x06F0 + i): str(i) for i in range(10)})

#: ZWNJ is kept inside tokens: it is part of the word, not a separator.
_PERSIAN_WORD_RE = re.compile(
    r"[ء-ۿ‌]+" r"|[A-Za-z]+" r"|\d+"
)


@register_language
class PersianProcessor(BaseLanguageProcessor):
    """Processor for Persian/Farsi."""

    code = "fa"
    name = "Persian"
    script = Script.ARABIC
    sentence_terminators = ".!?…؟"
    needs_transliteration = True

    _word_re = _PERSIAN_WORD_RE

    def normalize(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text)
        text = DIACRITICS_RE.sub("", text)
        text = TATWEEL_RE.sub("", text)
        text = text.translate(_PERSIAN_FOLD)
        text = text.translate(_PERSIAN_DIGITS)
        # For matching only, ZWNJ behaves as a space.
        text = text.replace(ZWNJ, " ")
        return self.collapse_whitespace(text)

    def normalize_light(self, text: str) -> str:
        """Display normalisation that keeps ZWNJ intact."""
        text = unicodedata.normalize("NFC", text)
        return self.collapse_whitespace(TATWEEL_RE.sub("", text))

    def split_clauses(self, text: str) -> list[str]:
        parts = re.split(r"\s*[،؛,;:]\s*", text.strip())
        return [p.strip() for p in parts if p.strip()]

    def _timing_key(self, text: str) -> str:
        return self.normalize(text).replace(" ", "")


__all__ = ["ZWNJ", "PersianProcessor"]
