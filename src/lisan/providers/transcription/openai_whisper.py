"""Speech recognition via the original OpenAI Whisper (PyTorch).

Useful when a user already has the stock ``whisper`` CLI installed (and the
``.pt`` weights cached) but cannot download the CTranslate2 variants from
Hugging Face (e.g. because of a 429 rate-limit on the Systran mirror).

Because stock Whisper pulls in PyTorch and we do not want to force that heavy
dependency on every Lisan install, this provider runs the transcription in a
subprocess against whichever Python interpreter already has ``whisper``
available -- typically the one shipped by the uv tool the user installed with
``uv tool install openai-whisper``. That interpreter is auto-detected from the
shebang of the ``whisper`` binary on ``PATH``; an explicit path can also be
given via the ``python_exe`` kwarg / ``LISAN_TRANSCRIPTION__OPENAI_PYTHON``
env-var passthrough.

The on-wire format is a compact JSON blob on stdout so no files need to be
staged beyond the audio asset already produced by the FFmpeg extractor.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lisan.errors import (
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

#: Stock Whisper hallucinations on silence -- same list as the faster-whisper
#: provider so transcript quality is consistent across the two backends.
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

#: Tiny helper script shipped inline so we don't need an extra file on disk.
#: Runs whisper.transcribe() with word timestamps and prints the result as
#: a single JSON document on stdout.
_WORKER_SCRIPT = r"""
import json, os, sys, warnings

warnings.filterwarnings("ignore")

# Redirect everything Whisper might print (detected language, progress, …)
# to stderr so stdout is 100% JSON.
_real_stdout = sys.stdout
sys.stdout = sys.stderr

import whisper

audio_path, model_name, download_root, language, = sys.argv[1:5]
beam_size = int(sys.argv[5]) if len(sys.argv) > 5 else 5

model = whisper.load_model(model_name, download_root=download_root, in_memory=False)

result = model.transcribe(
    audio_path,
    language=(language or None),
    beam_size=beam_size,
    word_timestamps=True,
    condition_on_previous_text=False,
    compression_ratio_threshold=2.4,
    no_speech_threshold=0.6,
    verbose=False,
)

out = {
    "language": result.get("language"),
    "segments": [
        {
            "start": s["start"],
            "end": s["end"],
            "text": s["text"],
            "avg_logprob": s.get("avg_logprob"),
            "no_speech_prob": s.get("no_speech_prob"),
            "words": [
                {
                    "word": w["word"],
                    "start": w["start"],
                    "end": w["end"],
                    "probability": w.get("probability"),
                }
                for w in (s.get("words") or [])
            ],
        }
        for s in result.get("segments") or []
    ],
}
_real_stdout.write(json.dumps(out, ensure_ascii=False))
_real_stdout.flush()
"""


class OpenAIWhisperProvider:
    """Stock ``openai-whisper`` backend, driven through a subprocess."""

    name = "openai-whisper"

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
        python_exe: str | None = None,
    ) -> None:
        self.model_name = model
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.beam_size = beam_size
        self.word_timestamps = word_timestamps
        self.vad_filter = vad_filter
        self.initial_prompt = initial_prompt
        self.download_root = download_root or (Path.home() / ".cache" / "whisper")
        self.python_exe = python_exe

    # -- availability -----------------------------------------------------

    def is_available(self) -> tuple[bool, str | None]:
        exe = self._resolve_python()
        if exe is None:
            return (
                False,
                "No 'whisper' CLI on PATH and no explicit Python set via "
                "LISAN_TRANSCRIPTION__OPENAI_PYTHON. Install with:  "
                "uv tool install openai-whisper",
            )
        try:
            subprocess.run(
                [exe, "-c", "import whisper; print('ok')"],
                check=True,
                capture_output=True,
                timeout=20,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        except Exception as exc:
            return False, f"Whisper runner at {exe} is unusable: {exc}"
        cached = (Path(self.download_root) / f"{self.model_name}.pt").exists()
        if not cached:
            return (
                False,
                f"No cached {self.model_name}.pt under {self.download_root}. "
                f"Run once:  whisper dummy.wav --model {self.model_name}",
            )
        return True, None

    @property
    def model_id(self) -> str:
        return f"{self.name}:{self.model_name}"

    # -- model loading ----------------------------------------------------

    def _resolve_python(self) -> str | None:
        if self.python_exe:
            return self.python_exe
        # Read the shebang of the `whisper` CLI -- that's the interpreter that
        # already has both torch and whisper installed.
        cli = shutil.which("whisper")
        if not cli:
            return None
        try:
            with open(cli, encoding="utf-8") as fh:
                first = fh.readline().rstrip("\n")
        except OSError:
            return None
        if first.startswith("#!"):
            candidate = first[2:].strip().split(" ")[0]
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
        return None

    def _load(self) -> None:
        # Loading is performed inside the worker on each run; nothing to keep
        # resident here. We still expose the method so `lisan models download`
        # and the Pipeline warm-up path don't blow up.
        ok, reason = self.is_available()
        if not ok:
            raise TranscriptionError(
                f"Could not load the Whisper '{self.model_name}' model.",
                remedy=reason or "Run `uv tool install openai-whisper` first.",
            )

    # -- transcription ----------------------------------------------------

    def transcribe(
        self,
        audio: AudioAsset,
        language: str | None = None,
        progress: Callable[[float, str], None] | None = None,
    ) -> TranscriptionResult:
        self._load()

        if progress:
            progress(0.0, "Starting transcription")

        exe = self._resolve_python()
        assert exe is not None  # _load already validated

        cmd = [
            exe,
            "-c",
            _WORKER_SCRIPT,
            str(audio.path),
            self.model_name,
            str(self.download_root),
            language or "",
            str(self.beam_size),
        ]

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        if self.cpu_threads:
            env["OMP_NUM_THREADS"] = str(self.cpu_threads)
            env["MKL_NUM_THREADS"] = str(self.cpu_threads)

        if progress:
            progress(0.02, "Transcribing audio (openai-whisper)")

        try:
            completed = subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
        except FileNotFoundError as exc:
            raise TranscriptionError(
                "Whisper runner disappeared between checks.",
                remedy="Re-run `lisan doctor` to diagnose.",
                detail=str(exc),
            ) from exc
        except subprocess.CalledProcessError as exc:
            tail = (exc.stderr or "").strip()[-600:]
            raise TranscriptionError(
                "Transcription failed.",
                remedy=(
                    "The audio may be corrupt or the Whisper weights invalid.\n"
                    "Try converting it first:  ffmpeg -i input.mp4 -ar 16000 -ac 1 out.wav"
                ),
                detail=tail or str(exc),
            ) from exc

        try:
            payload = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            tail = (completed.stdout or "")[-600:]
            raise TranscriptionError(
                "Whisper produced unparseable output.",
                detail=tail,
            ) from exc

        segments: list[TranscriptSegment] = []
        dropped = 0
        total = audio.duration or 0.0

        for raw in payload.get("segments") or []:
            segment = self._convert(raw)
            if segment is None:
                dropped += 1
                continue
            segments.append(segment)
            if progress and total and segment.end > 0:
                progress(min(segment.end / total, 0.98), "Transcribing audio")

        if dropped:
            logger.info("Dropped %d likely-hallucinated segment(s)", dropped)

        if not segments:
            raise EmptyTranscriptError(
                detail=f"Whisper returned no usable segments for {audio.path.name}"
            )

        if progress:
            progress(1.0, "Transcription complete")

        detected = payload.get("language")
        return TranscriptionResult(
            segments=segments,
            language=(detected or language or "und"),
            language_confidence=None,
            duration=total or None,
            model_id=self.model_id,
        )

    def _convert(self, raw: dict[str, Any]) -> TranscriptSegment | None:
        text = (raw.get("text") or "").strip()
        if not text:
            return None
        if self._is_hallucination(text, raw):
            return None

        words: list[WordTiming] = []
        for word in raw.get("words") or []:
            surface = (word.get("word") or "").strip()
            if not surface:
                continue
            words.append(
                WordTiming(
                    text=surface,
                    start=float(word["start"]),
                    end=float(word["end"]),
                    probability=word.get("probability"),
                )
            )

        return TranscriptSegment(
            text=text,
            start=float(raw["start"]),
            end=float(raw["end"]),
            words=words,
            avg_logprob=raw.get("avg_logprob"),
            no_speech_prob=raw.get("no_speech_prob"),
        )

    @staticmethod
    def _is_hallucination(text: str, raw: dict[str, Any]) -> bool:
        stripped = text.strip().strip(".!?،؟…\"' ").lower()
        if stripped in HALLUCINATION_PHRASES:
            return True

        no_speech = raw.get("no_speech_prob")
        avg_logprob = raw.get("avg_logprob")
        if (
            no_speech is not None
            and no_speech > 0.85
            and avg_logprob is not None
            and avg_logprob < -1.0
        ):
            return True

        tokens = stripped.split()
        return len(tokens) >= 6 and len(set(tokens)) == 1

    def unload(self) -> None:
        """No resident state on the Lisan side -- subprocess is ephemeral."""


@register("transcription", "openai-whisper")
def _make_openai_whisper(**kwargs: Any) -> OpenAIWhisperProvider:
    return OpenAIWhisperProvider(**kwargs)


__all__ = ["HALLUCINATION_PHRASES", "OpenAIWhisperProvider"]
