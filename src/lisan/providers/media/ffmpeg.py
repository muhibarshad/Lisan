"""Audio extraction via FFmpeg.

Produces 16 kHz mono PCM WAV, which is what Whisper expects. Feeding it
anything else forces a resample inside the model and costs accuracy.

FFmpeg is invoked as a subprocess rather than through a binding: it is the one
external binary this project genuinely needs, and shelling out avoids adding a
large compiled dependency for a single conversion.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path

from lisan.errors import FFMPEG_HINT, DependencyMissingError, MediaError
from lisan.providers.base import AudioAsset, MediaAsset
from lisan.providers.registry import register

logger = logging.getLogger(__name__)


class FFmpegExtractor:
    """Converts any FFmpeg-decodable media into ASR-ready audio."""

    name = "ffmpeg"

    def __init__(self, sample_rate: int = 16_000, timeout: float = 600.0) -> None:
        self.sample_rate = sample_rate
        self.timeout = timeout

    def is_available(self) -> tuple[bool, str | None]:
        if shutil.which("ffmpeg") is None:
            return False, "FFmpeg is not installed or not on your PATH."
        return True, None

    def extract(self, media: MediaAsset, workdir: Path) -> AudioAsset:
        self._require_ffmpeg()
        workdir.mkdir(parents=True, exist_ok=True)
        output = workdir / "audio.wav"

        command = [
            "ffmpeg",
            "-nostdin",
            "-loglevel", "error",
            "-y",
            "-i", str(media.path),
            "-vn",  # drop any video stream
            "-ac", "1",  # mono
            "-ar", str(self.sample_rate),
            "-acodec", "pcm_s16le",
            str(output),
        ]

        logger.debug("Running: %s", " ".join(command))
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise MediaError(
                "Audio extraction timed out.",
                remedy="The file may be very large or corrupt. Try a shorter clip.",
            ) from exc
        except FileNotFoundError as exc:
            raise DependencyMissingError.binary("ffmpeg", FFMPEG_HINT) from exc

        if result.returncode != 0:
            raise self._translate_error(result.stderr, media.path)

        if not output.exists() or output.stat().st_size == 0:
            raise MediaError(
                "Audio extraction produced an empty file.",
                remedy=(
                    "The source may have no audio track. Check it plays with sound."
                ),
                detail=result.stderr.strip()[:500],
            )

        duration = self.probe_duration(output) or media.duration or 0.0
        return AudioAsset(
            path=output,
            sample_rate=self.sample_rate,
            duration=duration,
            channels=1,
        )

    def probe_duration(self, path: Path) -> float | None:
        """Read a media file's duration with ffprobe.

        Returns ``None`` rather than raising: duration is useful metadata but
        never essential, so a probe failure must not fail the job.
        """
        if shutil.which("ffprobe") is None:
            return None
        command = [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json",
            str(path),
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=30, check=False
            )
            if result.returncode != 0:
                return None
            payload = json.loads(result.stdout)
            value = payload.get("format", {}).get("duration")
            return float(value) if value is not None else None
        except (subprocess.SubprocessError, json.JSONDecodeError, ValueError, OSError):
            return None

    def has_audio_stream(self, path: Path) -> bool | None:
        """Whether the file contains an audio stream. ``None`` if unknown."""
        if shutil.which("ffprobe") is None:
            return None
        command = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "a",
            "-show_entries", "stream=index",
            "-of", "json",
            str(path),
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=30, check=False
            )
            if result.returncode != 0:
                return None
            return bool(json.loads(result.stdout).get("streams"))
        except (subprocess.SubprocessError, json.JSONDecodeError, OSError):
            return None

    # -- helpers ----------------------------------------------------------

    def _require_ffmpeg(self) -> None:
        if shutil.which("ffmpeg") is None:
            raise DependencyMissingError.binary("ffmpeg", FFMPEG_HINT)

    def _translate_error(self, stderr: str, source: Path) -> MediaError:
        text = stderr.lower()
        if "invalid data found" in text or "moov atom not found" in text:
            return MediaError(
                f"'{source.name}' is not valid media, or the file is truncated.",
                remedy="Check the file plays in a normal media player.",
                detail=stderr.strip()[:500],
            )
        if "no such file" in text:
            return MediaError(
                f"File not found: {source}",
                remedy="Check the path is correct.",
            )
        if "permission denied" in text:
            return MediaError(
                f"Permission denied reading {source}.",
                remedy="Check the file's permissions.",
            )
        if "does not contain any stream" in text:
            return MediaError(
                f"'{source.name}' contains no audio or video streams.",
                remedy="The file may be corrupt or of an unexpected type.",
            )
        return MediaError(
            f"FFmpeg could not process '{source.name}'.",
            remedy="Check the file plays in a normal media player.",
            detail=stderr.strip()[:500],
        )


@register("audio", "ffmpeg")
def _make_ffmpeg(sample_rate: int = 16_000, **_: object) -> FFmpegExtractor:
    return FFmpegExtractor(sample_rate=sample_rate)


__all__ = ["FFmpegExtractor"]
