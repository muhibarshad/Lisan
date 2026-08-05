"""Null transcription provider.

Exists for testing and for the ``--transcript`` path, where the user supplies
text directly and no ASR is needed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from lisan.providers.base import AudioAsset, TranscriptionResult, TranscriptSegment
from lisan.providers.registry import register


class NullTranscriptionProvider:
    """Returns a pre-supplied transcript instead of running an ASR model."""

    name = "null"

    def __init__(self, text: str = "", language: str = "und", **_: Any) -> None:
        self.text = text
        self.language = language

    def is_available(self) -> tuple[bool, str | None]:
        return True, None

    def transcribe(
        self,
        audio: AudioAsset,
        language: str | None = None,
        progress: Callable[[float, str], None] | None = None,
    ) -> TranscriptionResult:
        if progress:
            progress(1.0, "Using supplied transcript")

        segments: list[TranscriptSegment] = []
        if self.text.strip():
            # Without real timings, spread lines evenly across the duration so
            # ordering is still meaningful. Callers can tell these are
            # synthetic because the source is not an ASR model.
            lines = [ln.strip() for ln in self.text.splitlines() if ln.strip()]
            total = audio.duration or float(len(lines))
            step = total / max(len(lines), 1)
            for index, line in enumerate(lines):
                segments.append(
                    TranscriptSegment(
                        text=line,
                        start=index * step,
                        end=(index + 1) * step,
                    )
                )

        return TranscriptionResult(
            segments=segments,
            language=language or self.language,
            duration=audio.duration,
            model_id="null",
        )


@register("transcription", "null")
def _make_null_transcription(**kwargs: Any) -> NullTranscriptionProvider:
    return NullTranscriptionProvider(**kwargs)


__all__ = ["NullTranscriptionProvider"]
