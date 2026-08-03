"""Provider interfaces.

Every replaceable component implements one of the protocols below. The
pipeline depends only on these protocols, never on a concrete implementation,
which is what makes "swap Whisper for something else" a configuration change
rather than a refactor.

Protocols are ``runtime_checkable`` so the registry can validate a plugin at
registration time and give a clear error instead of an ``AttributeError``
somewhere deep in a stage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from lisan.domain.models import (
    LanguageInfo,
    Line,
    PartOfSpeech,
    TimeSpan,
    Token,
)


# --------------------------------------------------------------------------
# Transport objects
#
# Plain dataclasses rather than Pydantic models: these cross provider
# boundaries on every call and never need validation or serialisation.
# --------------------------------------------------------------------------


@dataclass(slots=True)
class MediaAsset:
    """Media that has been fetched and is ready for audio extraction."""

    #: Path to the downloaded/local file on disk.
    path: Path
    #: Original URL or path the user gave us.
    origin: str
    title: str | None = None
    uploader: str | None = None
    duration: float | None = None
    #: Which source produced this, e.g. "yt-dlp".
    source_type: str = "unknown"
    #: True if the file was already on the machine (nothing was downloaded).
    local_only: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AudioAsset:
    """Normalised audio: 16 kHz mono PCM, ready for the ASR."""

    path: Path
    sample_rate: int
    duration: float
    channels: int = 1


@dataclass(slots=True)
class WordTiming:
    """One ASR word with its timing and confidence."""

    text: str
    start: float
    end: float
    probability: float | None = None


@dataclass(slots=True)
class TranscriptSegment:
    """One ASR segment. Timestamps are preserved verbatim from the model."""

    text: str
    start: float
    end: float
    words: list[WordTiming] = field(default_factory=list)
    #: Mean token log-probability, when the backend reports it.
    avg_logprob: float | None = None
    #: High values indicate silence misread as speech.
    no_speech_prob: float | None = None

    @property
    def span(self) -> TimeSpan:
        return TimeSpan(start=self.start, end=self.end)

    @property
    def confidence(self) -> float | None:
        """Convert mean log-prob into a rough 0..1 confidence."""
        if self.avg_logprob is None:
            return None
        import math

        return max(0.0, min(1.0, math.exp(self.avg_logprob)))


@dataclass(slots=True)
class TranscriptionResult:
    """Full ASR output for one audio file."""

    segments: list[TranscriptSegment]
    language: str
    language_confidence: float | None = None
    duration: float | None = None
    #: Concrete model used, for provenance, e.g. "faster-whisper:small".
    model_id: str = "unknown"

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments if s.text.strip())

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


@dataclass(slots=True)
class MorphologyResult:
    """Deterministic analysis of a single word.

    Anything the analyzer cannot establish must stay ``None``. Returning a
    guess here would defeat the provenance system, because callers treat these
    values as DETERMINISTIC and will not let the LLM override them.
    """

    surface: str
    normalized: str | None = None
    lemma: str | None = None
    root: str | None = None
    part_of_speech: PartOfSpeech | None = None
    #: Human-readable summary, e.g. "perfect verb, 3rd person masculine singular".
    morphology: str | None = None
    #: Affixes separated from the stem.
    clitics: list[str] = field(default_factory=list)
    #: Gloss when the analyzer has a built-in lexicon entry.
    gloss: str | None = None
    #: Competing analyses, rendered as short strings.
    alternatives: list[str] = field(default_factory=list)
    #: Language-specific extras (Arabic pattern, Urdu izafat, ...).
    features: dict[str, Any] = field(default_factory=dict)
    #: 0..1 where the analyzer can express one.
    confidence: float | None = None


@dataclass(slots=True)
class LLMMessage:
    role: str  # system | user | assistant
    content: str


@dataclass(slots=True)
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    #: Wall-clock latency, used by the benchmark harness.
    latency_ms: int | None = None


# --------------------------------------------------------------------------
# Protocols
# --------------------------------------------------------------------------


@runtime_checkable
class Provider(Protocol):
    """Common surface for every provider."""

    #: Registry key, e.g. "faster-whisper".
    name: str

    def is_available(self) -> tuple[bool, str | None]:
        """Check whether this provider can run right now.

        :returns: ``(True, None)`` when usable, else ``(False, reason)`` where
            *reason* is a message suitable for showing to a user.
        """
        ...


@runtime_checkable
class MediaSource(Provider, Protocol):
    """Obtains media from somewhere: a URL, a local path, a future source."""

    def can_handle(self, origin: str) -> bool:
        """Whether this source recognises ``origin``."""
        ...

    def fetch(self, origin: str, workdir: Path) -> MediaAsset:
        """Materialise the media into ``workdir``.

        :raises lisan.errors.MediaError: on any failure to obtain the media.
        """
        ...


@runtime_checkable
class AudioExtractor(Provider, Protocol):
    """Converts arbitrary media into ASR-ready audio."""

    def extract(self, media: MediaAsset, workdir: Path) -> AudioAsset:
        ...


@runtime_checkable
class TranscriptionProvider(Provider, Protocol):
    """Speech recognition."""

    def transcribe(
        self,
        audio: AudioAsset,
        language: str | None = None,
        progress: Any = None,
    ) -> TranscriptionResult:
        """Transcribe ``audio``.

        :param language: ISO code, or ``None`` to auto-detect.
        :param progress: Optional callable ``(fraction, message)`` for UI updates.
        """
        ...


@runtime_checkable
class MorphologyProvider(Provider, Protocol):
    """Deterministic linguistic analysis."""

    #: ISO codes this provider handles.
    languages: tuple[str, ...]

    def analyze(self, tokens: list[str], language: str) -> list[MorphologyResult]:
        """Analyze ``tokens`` in order, returning one result per input token."""
        ...


@runtime_checkable
class TransliterationProvider(Provider, Protocol):
    """Romanisation."""

    languages: tuple[str, ...]

    def transliterate(self, text: str, language: str) -> str:
        ...


@runtime_checkable
class TranslationProvider(Provider, Protocol):
    """Sentence-level machine translation."""

    def translate(
        self, texts: list[str], source_language: str, target_language: str
    ) -> list[str]:
        """Translate a batch, preserving order."""
        ...


@runtime_checkable
class LLMProvider(Provider, Protocol):
    """Instruction-following text generation."""

    #: Whether the backend can constrain output to a JSON schema.
    supports_structured_output: bool

    def complete(
        self,
        messages: list[LLMMessage],
        *,
        schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate a completion.

        When ``schema`` is given and the backend supports it, output is
        grammar-constrained so malformed JSON is impossible. Backends without
        that capability must still honour the schema on a best-effort basis;
        callers validate the result regardless.
        """
        ...


@runtime_checkable
class LanguageProcessor(Protocol):
    """Per-language behaviour: normalisation, tokenisation, segmentation.

    This is the seam that keeps Arabic-specific logic out of generic pipeline
    code. Adding Urdu means adding a processor, not editing the pipeline.
    """

    code: str
    name: str

    def normalize(self, text: str) -> str:
        """Script-level normalisation for analysis. Never mutates the original."""
        ...

    def tokenize(self, text: str) -> list[str]:
        """Split into word tokens."""
        ...

    def split_sentences(self, text: str) -> list[str]:
        """Split into sentence-ish units using this language's punctuation."""
        ...

    def build_tokens(self, line: Line, timings: list[WordTiming]) -> list[Token]:
        """Create :class:`Token` objects, attaching word timings where possible."""
        ...


__all__ = [
    "AudioAsset",
    "AudioExtractor",
    "LLMMessage",
    "LLMProvider",
    "LLMResponse",
    "LanguageProcessor",
    "MediaAsset",
    "MediaSource",
    "MorphologyProvider",
    "MorphologyResult",
    "Provider",
    "TranscriptSegment",
    "TranscriptionProvider",
    "TranscriptionResult",
    "TransliterationProvider",
    "TranslationProvider",
    "WordTiming",
]
