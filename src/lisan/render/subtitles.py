"""Subtitle renderers (SRT and WebVTT).

These exist because the pipeline keeps timestamps end to end. Subtitles are
close to free once you have timed lines, and they let a learner watch the
original with the translation underneath -- one of the highest-value outputs
for the effort involved.

Both formats can carry either the original text, the translation, or both
stacked, chosen with ``mode``.
"""

from __future__ import annotations

from lisan.domain.models import LearningDocument, Line
from lisan.errors import RenderError


class SubtitleRenderer:
    """Base for the two subtitle formats."""

    #: original | translation | both
    def __init__(self, mode: str = "both") -> None:
        if mode not in ("original", "translation", "both"):
            raise ValueError(f"Unknown subtitle mode: {mode}")
        self.mode = mode

    def _cue_text(self, line: Line) -> str | None:
        original = line.text.strip()
        translated = line.translation.best

        if self.mode == "original":
            return original or None
        if self.mode == "translation":
            return translated or original or None
        if translated and translated != original:
            return f"{original}\n{translated}"
        return original or None

    def _timed_lines(self, document: LearningDocument) -> list[Line]:
        lines = [ln for ln in document.lines if ln.span is not None]
        if not lines:
            raise RenderError(
                "This document has no timestamps, so subtitles cannot be built.",
                remedy=(
                    "Subtitles need timed input. Process an audio or video file "
                    "rather than pasting text."
                ),
            )
        return lines


class SRTRenderer(SubtitleRenderer):
    """SubRip (.srt): the most widely supported subtitle format."""

    name = "srt"
    extension = "srt"
    media_type = "application/x-subrip"

    def render(self, document: LearningDocument) -> str:
        blocks: list[str] = []
        index = 1
        for line in self._timed_lines(document):
            text = self._cue_text(line)
            if not text:
                continue
            start, end = line.span.to_srt()
            blocks.append(f"{index}\n{start} --> {end}\n{text}\n")
            index += 1
        return "\n".join(blocks)


class VTTRenderer(SubtitleRenderer):
    """WebVTT (.vtt): the format HTML5 ``<track>`` requires."""

    name = "vtt"
    extension = "vtt"
    media_type = "text/vtt"

    def render(self, document: LearningDocument) -> str:
        blocks = ["WEBVTT", ""]
        for line in self._timed_lines(document):
            text = self._cue_text(line)
            if not text:
                continue
            start, end = line.span.to_vtt()
            blocks.append(f"{start} --> {end}")
            blocks.append(text)
            blocks.append("")
        return "\n".join(blocks)


__all__ = ["SRTRenderer", "SubtitleRenderer", "VTTRenderer"]
