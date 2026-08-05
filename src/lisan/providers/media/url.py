"""URL media source, backed by yt-dlp.

yt-dlp is used as a *library* rather than a subprocess so errors are typed and
progress is reportable. It is an optional dependency: local files work without
it, and it is never imported until a URL is actually processed.

Legal note: this downloads media the user asks for. Users are responsible for
complying with the source platform's terms of service and with copyright law.
That statement is repeated in the README, the CLI help, and the web UI --
see docs/legal.md.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from lisan.errors import YTDLP_HINT, DependencyMissingError, DownloadError
from lisan.providers.base import MediaAsset
from lisan.providers.registry import register

logger = logging.getLogger(__name__)


class URLSource:
    """Downloads media from any site yt-dlp supports."""

    name = "yt-dlp"

    def __init__(
        self,
        audio_format: str = "bestaudio/best",
        cookies_file: Path | None = None,
        timeout: float = 300.0,
        max_duration: int = 0,
    ) -> None:
        self.audio_format = audio_format
        self.cookies_file = cookies_file
        self.timeout = timeout
        self.max_duration = max_duration

    def is_available(self) -> tuple[bool, str | None]:
        try:
            import yt_dlp  # noqa: F401
        except ImportError:
            return False, "yt-dlp is not installed. Install with: pip install 'lisan[download]'"
        return True, None

    def can_handle(self, origin: str) -> bool:
        parsed = urlparse(origin)
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)

    def fetch(
        self,
        origin: str,
        workdir: Path,
        progress: Callable[[float, str], None] | None = None,
    ) -> MediaAsset:
        ytdl = self._import_ytdlp()

        workdir.mkdir(parents=True, exist_ok=True)
        outtmpl = str(workdir / "source.%(ext)s")

        options: dict[str, Any] = {
            "format": self.audio_format,
            "outtmpl": outtmpl,
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "socket_timeout": self.timeout,
            # Keep the console clean; we surface progress through our own hook.
            "noprogress": True,
            "logger": _YTDLPLogger(),
        }
        if self.cookies_file is not None:
            options["cookiefile"] = str(self.cookies_file)
        if progress is not None:
            options["progress_hooks"] = [_make_hook(progress)]

        try:
            with ytdl.YoutubeDL(options) as downloader:
                info = downloader.extract_info(origin, download=True)
        except Exception as exc:  # yt-dlp raises a wide range of types
            raise self._translate_error(exc, origin) from exc

        if info is None:
            raise DownloadError(
                "The download produced no media.",
                remedy="Check that the URL points at a video or audio post.",
            )

        # A playlist URL that slipped past noplaylist yields an entry list.
        if "entries" in info:
            entries = [e for e in info["entries"] if e]
            if not entries:
                raise DownloadError(
                    "That URL contains no downloadable media.",
                    remedy="Check the link points at a specific video or audio post.",
                )
            info = entries[0]

        duration = info.get("duration")
        self._check_duration(duration)

        path = self._locate(info, workdir)

        return MediaAsset(
            path=path,
            origin=origin,
            title=info.get("title") or path.stem,
            uploader=info.get("uploader") or info.get("channel"),
            duration=float(duration) if duration else None,
            source_type=self.name,
            local_only=False,
            extra={
                "extractor": info.get("extractor_key"),
                "webpage_url": info.get("webpage_url"),
            },
        )

    # -- helpers ----------------------------------------------------------

    def _import_ytdlp(self):
        try:
            import yt_dlp

            return yt_dlp
        except ImportError as exc:
            raise DependencyMissingError(
                "Downloading from a URL requires yt-dlp, which is not installed.",
                remedy=YTDLP_HINT,
            ) from exc

    def _check_duration(self, duration: float | None) -> None:
        if self.max_duration and duration and duration > self.max_duration:
            minutes = self.max_duration // 60
            raise DownloadError(
                f"That media is {duration / 60:.0f} minutes long, over the "
                f"{minutes}-minute limit.",
                remedy=(
                    "Raise the limit with LISAN_MEDIA__MAX_DURATION_SECONDS, "
                    "or use a shorter clip."
                ),
            )

    def _locate(self, info: dict[str, Any], workdir: Path) -> Path:
        """Find the file yt-dlp actually wrote."""
        downloads = info.get("requested_downloads") or []
        for entry in downloads:
            candidate = entry.get("filepath") or entry.get("_filename")
            if candidate and Path(candidate).exists():
                return Path(candidate)

        filename = info.get("_filename")
        if filename and Path(filename).exists():
            return Path(filename)

        # Fall back to scanning the workdir for what we just produced.
        candidates = sorted(
            (p for p in workdir.glob("source.*") if p.is_file()),
            key=lambda p: p.stat().st_size,
            reverse=True,
        )
        if candidates:
            return candidates[0]

        raise DownloadError(
            "The download completed but the file could not be found.",
            remedy="This is unexpected. Please report it with the URL you used.",
            detail=f"Searched in {workdir}",
        )

    def _translate_error(self, exc: Exception, origin: str) -> DownloadError:
        """Turn yt-dlp's messages into something a user can act on."""
        text = str(exc).lower()
        host = urlparse(origin).netloc

        if "private" in text or "login" in text or "sign in" in text:
            return DownloadError(
                f"That {host} post is private or requires you to be logged in.",
                remedy=(
                    "Lisan cannot access private content.\n"
                    "If you have legitimate access, export your browser cookies "
                    "to a cookies.txt file and set LISAN_MEDIA__COOKIES_FILE to it."
                ),
                detail=str(exc),
            )
        if "not available" in text or "removed" in text or "404" in text:
            return DownloadError(
                "That media is unavailable -- it may have been removed or made private.",
                remedy="Check the link opens in your browser.",
                detail=str(exc),
            )
        if "unsupported url" in text or "no suitable extractor" in text:
            return DownloadError(
                f"Lisan does not know how to download from {host}.",
                remedy=(
                    "yt-dlp supports many sites but not all. You can download "
                    "the file manually and pass the local path instead."
                ),
                detail=str(exc),
            )
        if "timed out" in text or "timeout" in text:
            return DownloadError(
                "The download timed out.",
                remedy="Check your connection, or raise LISAN_MEDIA__DOWNLOAD_TIMEOUT.",
                detail=str(exc),
            )
        if "ffmpeg" in text:
            from lisan.errors import FFMPEG_HINT

            return DownloadError(
                "yt-dlp needs FFmpeg to process this media.",
                remedy=FFMPEG_HINT,
                detail=str(exc),
            )
        return DownloadError(
            f"Could not download from {host}.",
            remedy=(
                "Check the URL is correct and publicly accessible.\n"
                "If the site recently changed, updating yt-dlp often fixes it:\n"
                "    pip install -U yt-dlp"
            ),
            detail=str(exc),
        )


class _YTDLPLogger:
    """Routes yt-dlp's chatter into our logger instead of stdout."""

    def debug(self, msg: str) -> None:
        logger.debug("yt-dlp: %s", msg)

    def info(self, msg: str) -> None:
        logger.debug("yt-dlp: %s", msg)

    def warning(self, msg: str) -> None:
        logger.debug("yt-dlp warning: %s", msg)

    def error(self, msg: str) -> None:
        logger.warning("yt-dlp error: %s", msg)


def _make_hook(progress: Callable[[float, str], None]):
    """Adapt yt-dlp's progress dict to our ``(fraction, message)`` callback."""

    def hook(status: dict[str, Any]) -> None:
        if status.get("status") != "downloading":
            return
        total = status.get("total_bytes") or status.get("total_bytes_estimate")
        done = status.get("downloaded_bytes", 0)
        if total:
            progress(min(done / total, 1.0), "Downloading media")

    return hook


@register("media", "url")
def _make_url_source(
    audio_format: str = "bestaudio/best",
    cookies_file: Path | None = None,
    timeout: float = 300.0,
    max_duration: int = 0,
    **_: object,
) -> URLSource:
    return URLSource(
        audio_format=audio_format,
        cookies_file=cookies_file,
        timeout=timeout,
        max_duration=max_duration,
    )


__all__ = ["URLSource"]
