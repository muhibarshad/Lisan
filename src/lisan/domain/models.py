"""Core domain models for a Lisan learning document.

The hierarchy mirrors the pipeline's units of work::

    LearningDocument
      └── Line          (a meaningful phrase, timestamped)
            └── Token   (a word, timestamped where the ASR allows)

Timestamps flow all the way down and are never discarded. That is what makes
"click a line to hear it" and "click a word to hear it" possible later without
re-running the pipeline.

Language-specific data (Arabic root, Urdu izafat, ...) lives in
:attr:`Token.features` rather than as hard-coded columns, so adding a language
never requires changing this module.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, computed_field, field_validator, model_validator

from lisan.domain.provenance import Attributed, Certainty, Evidence, Source


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _new_id() -> str:
    return uuid4().hex[:12]


class PartOfSpeech(str, Enum):
    """Universal-Dependencies-style tagset.

    Deliberately language-independent. Language-specific subcategories
    (e.g. Arabic ``maSdar``) belong in :attr:`Token.features`.
    """

    NOUN = "noun"
    PROPN = "proper_noun"
    VERB = "verb"
    ADJ = "adjective"
    ADV = "adverb"
    PRON = "pronoun"
    DET = "determiner"
    ADP = "adposition"
    CONJ = "conjunction"
    NUM = "numeral"
    PART = "particle"
    INTJ = "interjection"
    PUNCT = "punctuation"
    UNKNOWN = "unknown"


class Script(str, Enum):
    ARABIC = "arabic"
    LATIN = "latin"
    CYRILLIC = "cyrillic"
    DEVANAGARI = "devanagari"
    OTHER = "other"

    @property
    def is_rtl(self) -> bool:
        return self is Script.ARABIC


class TimeSpan(BaseModel):
    """A half-open interval in seconds from the start of the media."""

    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)

    model_config = {"frozen": True}

    @model_validator(mode="after")
    def _check_order(self) -> TimeSpan:
        if self.end < self.start:
            raise ValueError(f"TimeSpan end ({self.end}) precedes start ({self.start})")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start

    def contains(self, t: float) -> bool:
        return self.start <= t < self.end

    def merged_with(self, other: TimeSpan) -> TimeSpan:
        return TimeSpan(
            start=min(self.start, other.start), end=max(self.end, other.end)
        )

    def to_srt(self) -> tuple[str, str]:
        return _fmt_ts(self.start, ","), _fmt_ts(self.end, ",")

    def to_vtt(self) -> tuple[str, str]:
        return _fmt_ts(self.start, "."), _fmt_ts(self.end, ".")


def _fmt_ts(seconds: float, millis_sep: str) -> str:
    seconds = max(0.0, seconds)
    hours, rem = divmod(int(seconds), 3600)
    minutes, secs = divmod(rem, 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    if millis == 1000:  # rounding spill
        millis, secs = 0, secs + 1
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{millis_sep}{millis:03d}"


class Token(BaseModel):
    """A single word with its linguistic analysis.

    Only :attr:`surface` is mandatory. Every analytical field is optional and
    carries its own provenance, because different languages -- and different
    provider configurations -- fill in different subsets.
    """

    surface: str
    #: Script-normalised form used for lookups and comparison.
    normalized: str | None = None
    #: Dictionary/citation form.
    lemma: Attributed[str] | None = None
    #: Consonantal root, where the language has one (Arabic, Hebrew).
    root: Attributed[str] | None = None
    #: Romanisation for learners who cannot yet read the script.
    transliteration: Attributed[str] | None = None
    #: Out-of-context dictionary sense.
    literal_meaning: Attributed[str] | None = None
    #: Sense as used in *this* line, which often differs from the literal one.
    contextual_meaning: Attributed[str] | None = None
    part_of_speech: Attributed[PartOfSpeech] | None = None
    #: Human-readable morphology summary, e.g. "perfect verb, 3rd masc. sing.".
    morphology: Attributed[str] | None = None
    #: Affixes split off the stem, e.g. Arabic ``wa-`` / ``-nii``.
    clitics: list[str] = Field(default_factory=list)
    #: Language-specific extras that do not deserve a top-level field.
    features: dict[str, Any] = Field(default_factory=dict)
    notes: str | None = None
    #: Word-level timing when the ASR provides it.
    span: TimeSpan | None = None
    #: Index within the parent line.
    index: int = 0

    @field_validator("surface")
    @classmethod
    def _surface_not_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Token.surface must not be blank")
        return v

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_analyzed(self) -> bool:
        """Whether the token carries any meaning information at all."""
        return any(
            f is not None
            for f in (self.lemma, self.literal_meaning, self.contextual_meaning)
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def needs_review(self) -> bool:
        """True when any populated field is flagged uncertain or ambiguous."""
        return any(
            f.evidence.certainty.needs_flag
            for f in (
                self.lemma,
                self.root,
                self.transliteration,
                self.literal_meaning,
                self.contextual_meaning,
                self.part_of_speech,
                self.morphology,
            )
            if f is not None
        )

    @property
    def display_meaning(self) -> str:
        """Best single gloss for a compact table cell.

        Contextual sense wins over the dictionary sense -- it is what the
        learner actually needs to understand this line.
        """
        for field in (self.contextual_meaning, self.literal_meaning):
            if field is not None and str(field.value).strip():
                return str(field.value).strip()
        return "—"


class Translation(BaseModel):
    """The distinct translation layers for one line.

    Keeping these apart is a hard product requirement: conflating a literal
    rendering with an interpretation is precisely what makes machine
    translation useless for language learning.
    """

    #: Follows source word order/structure; may read awkwardly. That is fine.
    literal: Attributed[str] | None = None
    #: Fluent target-language rendering.
    natural: Attributed[str] | None = None
    #: What the speaker *means* -- the mafhoom. Always model-generated.
    context: Attributed[str] | None = None

    @property
    def best(self) -> str | None:
        for field in (self.natural, self.literal):
            if field is not None and str(field.value).strip():
                return str(field.value).strip()
        return None


class Line(BaseModel):
    """One meaningful phrase of the passage: the primary unit of study."""

    id: str = Field(default_factory=_new_id)
    index: int = 0
    #: Verbatim text as transcribed. Never rewritten by later stages.
    text: str
    #: Normalised copy used for analysis; the original is always preserved.
    normalized_text: str | None = None
    span: TimeSpan | None = None
    tokens: list[Token] = Field(default_factory=list)
    translation: Translation = Field(default_factory=Translation)
    transliteration: Attributed[str] | None = None
    #: Grammar/style observations about the line as a whole.
    notes: list[str] = Field(default_factory=list)
    #: ASR confidence for the underlying segment, when available.
    asr_confidence: float | None = None
    #: True when the user edited the transcript before analysis.
    edited: bool = False

    @field_validator("text")
    @classmethod
    def _text_not_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Line.text must not be blank")
        return v

    @computed_field  # type: ignore[prop-decorator]
    @property
    def word_count(self) -> int:
        return len(self.tokens)

    @property
    def needs_review(self) -> bool:
        return any(t.needs_review for t in self.tokens)

    def token_at(self, t: float) -> Token | None:
        """Token playing at time ``t`` -- powers click-to-hear-word."""
        for token in self.tokens:
            if token.span is not None and token.span.contains(t):
                return token
        return None


class VocabularyEntry(BaseModel):
    """A noteworthy word lifted out for study, deduplicated across the passage."""

    term: str
    transliteration: str | None = None
    meaning: str
    part_of_speech: PartOfSpeech | None = None
    root: str | None = None
    #: How often it occurs in the passage.
    frequency: int = 1
    #: Indices of the lines it appears in, for cross-referencing.
    line_indices: list[int] = Field(default_factory=list)
    evidence: Evidence = Field(default_factory=Evidence)


class PassageInsight(BaseModel):
    """Whole-passage interpretation produced after every line is analyzed."""

    summary: Attributed[str] | None = None
    #: The overarching message, beyond a line-by-line reading.
    overall_meaning: Attributed[str] | None = None
    themes: list[str] = Field(default_factory=list)
    #: Grammar patterns worth pointing out to a learner.
    language_notes: list[str] = Field(default_factory=list)
    #: Cultural/religious/historical background needed to understand the text.
    cultural_notes: list[str] = Field(default_factory=list)
    vocabulary: list[VocabularyEntry] = Field(default_factory=list)


class MediaInfo(BaseModel):
    """Provenance of the input media."""

    #: Original URL or local path as supplied by the user.
    origin: str
    title: str | None = None
    uploader: str | None = None
    duration: float | None = None
    #: Which MediaSource handled it, e.g. "yt-dlp" or "local-file".
    source_type: str = "unknown"
    #: Path to extracted audio, relative to the job workspace.
    audio_path: str | None = None
    #: True when the media never left the machine.
    local_only: bool = True
    extra: dict[str, Any] = Field(default_factory=dict)


class LanguageInfo(BaseModel):
    """Detected language of the source material."""

    #: ISO 639-1 where available, else 639-3.
    code: str = "und"
    name: str = "Unknown"
    script: Script = Script.OTHER
    confidence: float | None = None
    #: e.g. "msa", "egyptian", "classical" -- informs which analyzer runs.
    variety: str | None = None
    detector: str | None = None

    @property
    def is_rtl(self) -> bool:
        return self.script.is_rtl


class ProcessingStep(BaseModel):
    """Audit record for one pipeline stage.

    Surfaced in the UI and in the document footer so users can see exactly
    which components produced their result -- and which were skipped.
    """

    name: str
    provider: str | None = None
    status: str = "ok"  # ok | skipped | degraded | failed
    duration_ms: int | None = None
    message: str | None = None


class LearningDocument(BaseModel):
    """The complete artifact: what the whole pipeline exists to produce."""

    id: str = Field(default_factory=_new_id)
    schema_version: int = 1
    created_at: datetime = Field(default_factory=_utcnow)
    title: str = "Untitled"
    media: MediaInfo
    language: LanguageInfo = Field(default_factory=LanguageInfo)
    #: Language the explanations are written in.
    target_language: str = "en"
    lines: list[Line] = Field(default_factory=list)
    insight: PassageInsight = Field(default_factory=PassageInsight)
    steps: list[ProcessingStep] = Field(default_factory=list)
    #: Non-fatal problems worth showing the user.
    warnings: list[str] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def line_count(self) -> int:
        return len(self.lines)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_tokens(self) -> int:
        return sum(len(line.tokens) for line in self.lines)

    @property
    def full_text(self) -> str:
        """The transcript exactly as transcribed, one line per line."""
        return "\n".join(line.text for line in self.lines)

    @property
    def span(self) -> TimeSpan | None:
        spans = [ln.span for ln in self.lines if ln.span is not None]
        if not spans:
            return None
        return TimeSpan(
            start=min(s.start for s in spans), end=max(s.end for s in spans)
        )

    @property
    def has_timing(self) -> bool:
        return any(line.span is not None for line in self.lines)

    def iter_tokens(self) -> Iterator[tuple[Line, Token]]:
        for line in self.lines:
            for token in line.tokens:
                yield line, token

    def line_at(self, t: float) -> Line | None:
        """Line playing at time ``t`` -- powers click-to-hear-line."""
        for line in self.lines:
            if line.span is not None and line.span.contains(t):
                return line
        return None

    def add_step(
        self,
        name: str,
        provider: str | None = None,
        status: str = "ok",
        duration_ms: int | None = None,
        message: str | None = None,
    ) -> None:
        self.steps.append(
            ProcessingStep(
                name=name,
                provider=provider,
                status=status,
                duration_ms=duration_ms,
                message=message,
            )
        )

    @property
    def review_count(self) -> int:
        """How many tokens carry a low-confidence field."""
        return sum(1 for _, tok in self.iter_tokens() if tok.needs_review)


__all__ = [
    "Attributed",
    "Certainty",
    "Evidence",
    "LanguageInfo",
    "LearningDocument",
    "Line",
    "MediaInfo",
    "PartOfSpeech",
    "PassageInsight",
    "ProcessingStep",
    "Script",
    "Source",
    "TimeSpan",
    "Token",
    "Translation",
    "VocabularyEntry",
]
