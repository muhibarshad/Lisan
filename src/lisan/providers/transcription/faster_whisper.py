"""Speech recognition via faster-whisper (CTranslate2).

Chosen over whisper.cpp and WhisperX after evaluating the alternatives:

* Same Whisper weights, so accuracy is identical; the difference is runtime.
* int8 quantisation is the fastest CPU tier in the project's target range,
  and needs no compiled binary the user must build themselves.
* Native ``word_timestamps`` via DTW on cross-attention. WhisperX would give
  sharper alignment but requires a Wav2Vec2 phoneme model per language, and
  the Arabic one is the weakest link in that chain -- a second model that can
  disagree with the first.
* MIT licensed (CTranslate2 is MIT, Whisper weights are MIT).

Word timestamps are requested by default and carried through the whole
pipeline. They are what makes click-a-word-to-hear-it possible later.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lisan.errors import (
    DependencyMissingError,
    EmptyTranscriptError,
    TranscriptionError,
)
from lisan.providers.base import (
    AudioAsset,
    TranscriptionResult,
    TranscriptSegment,
    WordTiming,
)
from lisan.providers.registry import register

logger = logging.getLogger(__name__)

#: Whisper hallucinates stock phrases on silence or music. Segments matching
#: these (case-insensitively, ignoring punctuation) are dropped.
HALLUCINATION_PHRASES = frozenset(
    {
        "ترجمة نانسي قنقر",
        "اشتركوا في القناة",
        "شكرا للمشاهدة",
        "لا تنسوا الاشتراك",
        "subtitles by the amara.org community",
        "thanks for watching",
        "thank you for watching",
        "please subscribe",
        "subscribe to my channel",
        "amara.org",
    }
)


class FasterWhisperProvider:
    """CPU-first Whisper transcription."""

    name = "faster-whisper"

    def __init__(
        self,
        model: str = "small",
        device: str = "auto",
        compute_type: str = "auto",
        cpu_threads: int = 0,
        beam_size: int = 5,
        word_timestamps: bool = True,
        vad_filter: bool = True,
        initial_prompt: str | None = None,
        download_root: Path | None = None,
    ) -> None:
        self.model_name = model
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.beam_size = beam_size
        self.word_timestamps = word_timestamps
        self.vad_filter = vad_filter
        self.initial_prompt = initial_prompt
        self.download_root = download_root
        self._model: Any = None

    # -- availability -----------------------------------------------------

    def is_available(self) -> tuple[bool, str | None]:
        try:
            import faster_whisper  # noqa: F401
        except ImportError:
            return (
                False,
                "faster-whisper is not installed. Install with: pip install 'lisan[asr]'",
            )
        return True, None

    @property
    def model_id(self) -> str:
        return f"{self.name}:{self.model_name}"

    # -- model loading ----------------------------------------------------

    def _resolve_device(self) -> tuple[str, str]:
        """Pick a device and quantisation, honouring explicit settings.

        ``auto`` prefers CUDA when it is genuinely usable and silently falls
        back to CPU otherwise -- never an error, since CPU is the supported
        baseline.
        """
        device = self.device
        if device == "auto":
            device = "cuda" if self._cuda_available() else "cpu"

        compute = self.compute_type
        if compute == "auto":
            # int8 is the CPU sweet spot; float16 is right for GPU.
            compute = "float16" if device == "cuda" else "int8"
        return device, compute

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import ctranslate2

            return ctranslate2.get_cuda_device_count() > 0
        except Exception:
            return False

    def _load(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise DependencyMissingError.package("faster-whisper", "asr") from exc

        device, compute_type = self._resolve_device()
        threads = self.cpu_threads or min(os.cpu_count() or 4, 8)

        logger.info(
            "Loading Whisper '%s' on %s (%s, %d threads)",
            self.model_name,
            device,
            compute_type,
            threads,
        )

        try:
            self._model = WhisperModel(
                self.model_name,
                device=device,
                compute_type=compute_type,
                cpu_threads=threads,
                download_root=str(self.download_root) if self.download_root else None,
            )
        except Exception as exc:
            raise self._translate_load_error(exc, device, compute_type) from exc
        return self._model

    def _translate_load_error(
        self, exc: Exception, device: str, compute_type: str
    ) -> TranscriptionError:
        text = str(exc).lower()
        rate_limited = (
            "429" in text
            or "too many requests" in text
            or "rate limit" in text
            or type(exc).__name__ == "LocalEntryNotFoundError"
        )
        if rate_limited or "connection" in text or "resolve" in text or "offline" in text:
            if rate_limited:
                remedy = (
                    "Hugging Face is rate-limiting downloads right now.\n"
                    "Wait a few minutes and retry, or pre-download later with:\n"
                    "    lisan models download\n"
                )
            else:
                remedy = (
                    "The model downloads automatically on first use and needs "
                    "an internet connection once.\n"
                    "After that Lisan runs fully offline.\n"
                    "Pre-download with:  lisan models download\n"
                )
            return TranscriptionError(
                f"Could not download the Whisper '{self.model_name}' model.",
                remedy=remedy,
                detail=str(exc),
            )
        if "cuda" in text or "cublas" in text or "cudnn" in text:
            return TranscriptionError(
                "GPU initialisation failed.",
                remedy=(
                    "Run on CPU instead:\n"
                    "    LISAN_DEVICE=cpu lisan process <input>\n"
                    "CPU is the supported default and needs no extra libraries."
                ),
                detail=str(exc),
            )
        if "no such file" in text or "not found" in text:
            return TranscriptionError(
                f"Whisper model '{self.model_name}' was not found.",
                remedy=(
                    "Valid sizes: tiny, base, small, medium, large-v3, "
                    "distil-large-v3.\n"
                    "Set one with LISAN_TRANSCRIPTION__MODEL."
                ),
                detail=str(exc),
            )
        return TranscriptionError(
            f"Could not load the Whisper '{self.model_name}' model on {device}/{compute_type}.",
            remedy="Try a smaller model, e.g. LISAN_TRANSCRIPTION__MODEL=base",
            detail=str(exc),
        )

    # -- transcription ----------------------------------------------------

    def transcribe(
        self,
        audio: AudioAsset,
        language: str | None = None,
        progress: Callable[[float, str], None] | None = None,
    ) -> TranscriptionResult:
        model = self._load()

        if progress:
            progress(0.0, "Starting transcription")

        try:
            segments_iter, info = model.transcribe(
                str(audio.path),
                language=language,
                beam_size=self.beam_size,
                word_timestamps=self.word_timestamps,
                vad_filter=self.vad_filter,
                initial_prompt=self.initial_prompt,
                # Whisper loops on music; these thresholds curb it.
                condition_on_previous_text=False,
                compression_ratio_threshold=2.4,
                no_speech_threshold=0.6,
            )
        except Exception as exc:
            raise TranscriptionError(
                "Transcription failed.",
                remedy=(
                    "The audio may be corrupt or in an unexpected format.\n"
                    "Try converting it first:  ffmpeg -i input.mp4 -ar 16000 -ac 1 out.wav"
                ),
                detail=str(exc),
            ) from exc

        total = audio.duration or info.duration or 0.0
        segments: list[TranscriptSegment] = []
        dropped = 0

        # faster-whisper streams segments lazily, so progress is real.
        for raw in segments_iter:
            segment = self._convert(raw)
            if segment is None:
                dropped += 1
                continue
            segments.append(segment)
            if progress and total:
                progress(min(segment.end / total, 1.0), "Transcribing audio")

        if dropped:
            logger.info("Dropped %d likely-hallucinated segment(s)", dropped)

        if not segments:
            raise EmptyTranscriptError(
                detail=f"Whisper returned no usable segments for {audio.path.name}"
            )

        if progress:
            progress(1.0, "Transcription complete")

        return TranscriptionResult(
            segments=segments,
            language=info.language or (language or "und"),
            language_confidence=getattr(info, "language_probability", None),
            duration=total or None,
            model_id=self.model_id,
        )

    def _convert(self, raw: Any) -> TranscriptSegment | None:
        """Convert a faster-whisper segment, filtering obvious junk."""
        text = (raw.text or "").strip()
        if not text:
            return None
        if self._is_hallucination(text, raw):
            return None

        words: list[WordTiming] = []
        for word in getattr(raw, "words", None) or []:
            surface = (word.word or "").strip()
            if not surface:
                continue
            words.append(
                WordTiming(
                    text=surface,
                    start=float(word.start),
                    end=float(word.end),
                    probability=getattr(word, "probability", None),
                )
            )

        return TranscriptSegment(
            text=text,
            start=float(raw.start),
            end=float(raw.end),
            words=words,
            avg_logprob=getattr(raw, "avg_logprob", None),
            no_speech_prob=getattr(raw, "no_speech_prob", None),
        )

    @staticmethod
    def _is_hallucination(text: str, raw: Any) -> bool:
        """Detect Whisper's characteristic filler output on non-speech audio.

        Conservative: a false positive silently deletes real content, so only
        clear cases are dropped.
        """
        stripped = text.strip().strip(".!?،؟…\"' ").lower()
        if stripped in HALLUCINATION_PHRASES:
            return True

        no_speech = getattr(raw, "no_speech_prob", None)
        avg_logprob = getattr(raw, "avg_logprob", None)
        # Confident silence plus a poor transcript means the model invented it.
        if (
            no_speech is not None
            and no_speech > 0.85
            and avg_logprob is not None
            and avg_logprob < -1.0
        ):
            return True

        # A single token repeated many times is a decoding loop.
        tokens = stripped.split()
        return len(tokens) >= 6 and len(set(tokens)) == 1

    def unload(self) -> None:
        """Release the model. Useful for long-running servers."""
        self._model = None


@register("transcription", "faster-whisper")
def _make_faster_whisper(**kwargs: Any) -> FasterWhisperProvider:
    return FasterWhisperProvider(**kwargs)


__all__ = ["HALLUCINATION_PHRASES", "FasterWhisperProvider"]
