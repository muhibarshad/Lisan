"""Language processor base class and registry.

A :class:`BaseLanguageProcessor` holds everything the pipeline needs to know
about handling a specific language's text. Generic pipeline stages call these
methods; they never contain per-language branching.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

from lisan.domain.models import Line, Script, TimeSpan, Token
from lisan.providers.base import WordTiming


class BaseLanguageProcessor:
    """Default implementations suitable for most space-delimited languages.

    Subclasses override only what genuinely differs. Arabic, for example,
    overrides normalisation and tokenisation but inherits word-timing
    alignment unchanged.
    """

    code: str = "und"
    name: str = "Unknown"
    script: Script = Script.OTHER
    #: Sentence-final punctuation for this language.
    sentence_terminators: str = ".!?…"
    #: Whether romanisation helps a learner of this language.
    needs_transliteration: bool = False

    # -- normalisation ----------------------------------------------------

    def normalize(self, text: str) -> str:
        """Canonical form used for analysis and lookup.

        The original text is always kept on :attr:`Line.text`; this result
        lands on :attr:`Line.normalized_text`.
        """
        text = unicodedata.normalize("NFKC", text)
        return self.collapse_whitespace(text)

    @staticmethod
    def collapse_whitespace(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    # -- tokenisation -----------------------------------------------------

    #: Word characters. Overridden per script.
    _word_re = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*|\d+", re.UNICODE)

    def tokenize(self, text: str) -> list[str]:
        """Split into word tokens, dropping punctuation."""
        return [m.group(0) for m in self._word_re.finditer(text)]

    def is_word(self, token: str) -> bool:
        """Whether a token carries lexical content worth glossing."""
        return bool(token) and any(ch.isalnum() for ch in token)

    # -- segmentation -----------------------------------------------------

    def split_sentences(self, text: str) -> list[str]:
        """Split on this language's sentence terminators, keeping them attached."""
        if not text.strip():
            return []
        pattern = f"(?<=[{re.escape(self.sentence_terminators)}])\\s+"
        parts = re.split(pattern, text.strip())
        return [p.strip() for p in parts if p.strip()]

    def split_clauses(self, text: str) -> list[str]:
        """Sub-sentence break points, used when a line is too long to study."""
        parts = re.split(r"\s*[,;:،؛]\s*", text.strip())
        return [p.strip() for p in parts if p.strip()]

    # -- token construction ----------------------------------------------

    def build_tokens(
        self, line: Line, timings: Iterable[WordTiming] | None = None
    ) -> list[Token]:
        """Build tokens for ``line``, attaching word timings where they match.

        Alignment is positional against the ASR's own word list, restricted to
        the line's time span. When the ASR gave no word timings, or the counts
        disagree, tokens are still produced -- just without timing. Losing
        timestamps must never lose words.
        """
        surfaces = self.tokenize(line.text)
        pool = self._timings_for_line(line, timings)
        aligned = self._align(surfaces, pool)

        tokens: list[Token] = []
        # strict=True: _align always pads to len(surfaces), so any mismatch is
        # a bug in that contract. Truncating silently would drop words.
        for idx, (surface, timing) in enumerate(zip(surfaces, aligned, strict=True)):
            span = None
            if timing is not None and timing.end >= timing.start:
                span = TimeSpan(start=timing.start, end=timing.end)
            tokens.append(
                Token(
                    surface=surface,
                    normalized=self.normalize_word(surface),
                    index=idx,
                    span=span,
                )
            )
        return tokens

    def normalize_word(self, word: str) -> str:
        """Normalise a single token for dictionary lookup."""
        return self.normalize(word)

    def _timings_for_line(
        self, line: Line, timings: Iterable[WordTiming] | None
    ) -> list[WordTiming]:
        """Word timings overlapping this line's span."""
        if timings is None:
            return []
        items = list(timings)
        if line.span is None:
            return items
        # Small tolerance: ASR word boundaries and segment boundaries can
        # disagree by a few milliseconds.
        tol = 0.05
        return [
            w
            for w in items
            if w.end > line.span.start - tol and w.start < line.span.end + tol
        ]

    def _align(
        self, surfaces: list[str], timings: list[WordTiming]
    ) -> list[WordTiming | None]:
        """Match surface forms to ASR word timings.

        Uses exact positional matching when the counts agree, otherwise a
        forgiving text-similarity walk. Unmatched tokens get ``None``.
        """
        if not timings:
            return [None] * len(surfaces)
        if len(timings) == len(surfaces):
            return list(timings)

        result: list[WordTiming | None] = []
        cursor = 0
        for surface in surfaces:
            key = self._timing_key(surface)
            match: WordTiming | None = None
            # Look ahead a short window; ASR may split or merge a word.
            for offset in range(cursor, min(cursor + 3, len(timings))):
                if self._timing_key(timings[offset].text) == key:
                    match = timings[offset]
                    cursor = offset + 1
                    break
            if match is None and cursor < len(timings):
                match = timings[cursor]
                cursor += 1
            result.append(match)
        return result

    def _timing_key(self, text: str) -> str:
        """Comparison key that ignores punctuation and case."""
        return "".join(ch for ch in self.normalize(text).lower() if ch.isalnum())

    # -- presentation -----------------------------------------------------

    @property
    def is_rtl(self) -> bool:
        return self.script.is_rtl

    def describe(self) -> dict[str, object]:
        return {
            "code": self.code,
            "name": self.name,
            "script": self.script.value,
            "rtl": self.is_rtl,
            "needs_transliteration": self.needs_transliteration,
        }


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

_PROCESSORS: dict[str, type[BaseLanguageProcessor]] = {}


def register_language(cls: type[BaseLanguageProcessor]) -> type[BaseLanguageProcessor]:
    """Class decorator registering a processor under its ``code``."""
    _PROCESSORS[cls.code] = cls
    return cls


def get_processor(code: str | None) -> BaseLanguageProcessor:
    """Return a processor for ``code``, falling back to the generic one.

    Never raises: an unknown language degrades to generic handling rather
    than failing the job.
    """
    _ensure_loaded()
    if not code:
        return _PROCESSORS["und"]()
    normalized = code.strip().lower().replace("_", "-").split("-")[0]
    cls = _PROCESSORS.get(normalized)
    if cls is None:
        return _PROCESSORS["und"]()
    return cls()


def supported_languages() -> list[dict[str, object]]:
    """Descriptions of every registered language, for docs and the API."""
    _ensure_loaded()
    return [cls().describe() for code, cls in sorted(_PROCESSORS.items()) if code != "und"]


def has_processor(code: str) -> bool:
    _ensure_loaded()
    return code.strip().lower().split("-")[0] in _PROCESSORS


_LOADED = False


def _ensure_loaded() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    import importlib

    for module in (
        "lisan.languages.generic",
        "lisan.languages.arabic",
        "lisan.languages.persian",
        "lisan.languages.urdu",
    ):
        try:
            importlib.import_module(module)
        except Exception:  # pragma: no cover - defensive
            pass


__all__ = [
    "BaseLanguageProcessor",
    "get_processor",
    "has_processor",
    "register_language",
    "supported_languages",
]
