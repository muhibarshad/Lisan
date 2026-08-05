"""Pipeline progress events.

One event vocabulary serves the CLI progress bar, the web UI's SSE stream and
the job store. Each stage reports fractional progress within itself; the
:class:`ProgressReporter` maps that onto an overall percentage using per-stage
weights, so the number the user sees never jumps backwards.

Weights are rough measured shares of wall-clock time on CPU, where
transcription and LLM analysis dominate.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Protocol


class Stage(str, Enum):
    """Pipeline stages, in execution order."""

    QUEUED = "queued"
    FETCHING = "fetching"
    EXTRACTING_AUDIO = "extracting_audio"
    TRANSCRIBING = "transcribing"
    DETECTING_LANGUAGE = "detecting_language"
    NORMALIZING = "normalizing"
    SEGMENTING = "segmenting"
    TOKENIZING = "tokenizing"
    ANALYZING = "analyzing"
    TRANSLATING = "translating"
    CONTEXTUALIZING = "contextualizing"
    SUMMARIZING = "summarizing"
    RENDERING = "rendering"
    COMPLETE = "complete"
    FAILED = "failed"

    @property
    def label(self) -> str:
        """Human-readable description shown in the UI."""
        return _LABELS[self]


_LABELS: dict[Stage, str] = {
    Stage.QUEUED: "Queued",
    Stage.FETCHING: "Fetching media",
    Stage.EXTRACTING_AUDIO: "Extracting audio",
    Stage.TRANSCRIBING: "Transcribing audio",
    Stage.DETECTING_LANGUAGE: "Detecting language",
    Stage.NORMALIZING: "Normalizing text",
    Stage.SEGMENTING: "Segmenting into lines",
    Stage.TOKENIZING: "Tokenizing",
    Stage.ANALYZING: "Analyzing morphology",
    Stage.TRANSLATING: "Generating translations",
    Stage.CONTEXTUALIZING: "Generating contextual explanations",
    Stage.SUMMARIZING: "Interpreting the passage",
    Stage.RENDERING: "Building document",
    Stage.COMPLETE: "Complete",
    Stage.FAILED: "Failed",
}

#: Share of total wall-clock time each stage typically takes on CPU. These
#: only need to be roughly right -- they exist so the progress bar advances
#: smoothly rather than sitting at 10% through the longest stage.
STAGE_WEIGHTS: dict[Stage, float] = {
    Stage.QUEUED: 0.0,
    Stage.FETCHING: 0.05,
    Stage.EXTRACTING_AUDIO: 0.03,
    Stage.TRANSCRIBING: 0.32,
    Stage.DETECTING_LANGUAGE: 0.01,
    Stage.NORMALIZING: 0.01,
    Stage.SEGMENTING: 0.02,
    Stage.TOKENIZING: 0.01,
    Stage.ANALYZING: 0.05,
    Stage.TRANSLATING: 0.25,
    Stage.CONTEXTUALIZING: 0.15,
    Stage.SUMMARIZING: 0.08,
    Stage.RENDERING: 0.02,
    Stage.COMPLETE: 0.0,
    Stage.FAILED: 0.0,
}


@dataclass(slots=True)
class ProgressEvent:
    """A single progress update."""

    stage: Stage
    #: Overall completion, 0..1.
    progress: float
    message: str
    #: Progress within the current stage, 0..1.
    stage_progress: float = 0.0
    timestamp: datetime = field(
        default_factory=lambda: datetime.now(UTC)
    )
    #: Stage-specific extras, e.g. ``{"line": 3, "total": 12}``.
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def percent(self) -> int:
        return int(round(self.progress * 100))

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "label": self.stage.label,
            "progress": round(self.progress, 4),
            "percent": self.percent,
            "stage_progress": round(self.stage_progress, 4),
            "message": self.message,
            "timestamp": self.timestamp.isoformat(),
            "detail": self.detail,
        }


class ProgressCallback(Protocol):
    """Anything that can receive progress updates."""

    def __call__(self, event: ProgressEvent) -> None: ...


class ProgressReporter:
    """Converts per-stage progress into a monotonic overall percentage."""

    def __init__(self, callback: ProgressCallback | Callable[[ProgressEvent], None] | None = None):
        self._callback = callback
        self._stage = Stage.QUEUED
        self._completed_weight = 0.0
        self._last_progress = 0.0
        self.events: list[ProgressEvent] = []

    def start_stage(self, stage: Stage, message: str | None = None) -> None:
        """Mark the previous stage finished and begin a new one."""
        if stage is not self._stage:
            self._completed_weight += STAGE_WEIGHTS.get(self._stage, 0.0)
            self._stage = stage
        self.update(0.0, message or stage.label)

    def update(
        self,
        stage_progress: float,
        message: str | None = None,
        **detail: Any,
    ) -> None:
        """Report progress within the current stage."""
        stage_progress = max(0.0, min(1.0, stage_progress))
        weight = STAGE_WEIGHTS.get(self._stage, 0.0)
        overall = self._completed_weight + weight * stage_progress

        # Never let the displayed number go backwards: it reads as a bug.
        overall = max(overall, self._last_progress)
        self._last_progress = overall

        event = ProgressEvent(
            stage=self._stage,
            progress=min(overall, 1.0),
            stage_progress=stage_progress,
            message=message or self._stage.label,
            detail=detail,
        )
        self.events.append(event)
        if self._callback is not None:
            self._callback(event)

    def complete(self, message: str = "Complete") -> None:
        self._stage = Stage.COMPLETE
        self._completed_weight = 1.0
        self._last_progress = 1.0
        event = ProgressEvent(
            stage=Stage.COMPLETE, progress=1.0, stage_progress=1.0, message=message
        )
        self.events.append(event)
        if self._callback is not None:
            self._callback(event)

    def fail(self, message: str, **detail: Any) -> None:
        event = ProgressEvent(
            stage=Stage.FAILED,
            progress=self._last_progress,
            stage_progress=0.0,
            message=message,
            detail=detail,
        )
        self.events.append(event)
        if self._callback is not None:
            self._callback(event)

    def substage(self, message: str) -> Callable[[float, str], None]:
        """Adapter for providers that expect a ``(fraction, message)`` callback."""

        def report(fraction: float, note: str = "") -> None:
            self.update(fraction, note or message)

        return report


__all__ = [
    "STAGE_WEIGHTS",
    "ProgressCallback",
    "ProgressEvent",
    "ProgressReporter",
    "Stage",
]
