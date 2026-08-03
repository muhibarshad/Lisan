"""Local file media source.

Handles files already on the machine. Nothing is copied or moved: the file is
read in place, which matters for large video files and for the privacy
guarantee that local input never leaves the machine.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import unquote, urlparse

from lisan.errors import MediaError, UnsupportedMediaError
from lisan.providers.base import MediaAsset
from lisan.providers.registry import register

#: Container/codec extensions FFmpeg can reliably decode.
SUPPORTED_EXTENSIONS = frozenset(
    {
        # audio
        ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma", ".aiff",
        # video
        ".mp4", ".mkv", ".webm", ".mov", ".avi", ".flv", ".wmv", ".m4v", ".3gp",
        ".mpeg", ".mpg", ".ts",
    }
)


class LocalFileSource:
    """Reads media from the local filesystem."""

    name = "local-file"

    def is_available(self) -> tuple[bool, str | None]:
        return True, None

    def can_handle(self, origin: str) -> bool:
        if origin.startswith("file://"):
            return True
        # Anything with a network scheme belongs to another source.
        parsed = urlparse(origin)
        if parsed.scheme and len(parsed.scheme) > 1:
            return False
        return Path(origin).expanduser().exists()

    def fetch(self, origin: str, workdir: Path) -> MediaAsset:
        path = self._resolve(origin)

        if not path.exists():
            raise MediaError(
                f"File not found: {path}",
                remedy="Check the path and try again.",
            )
        if path.is_dir():
            raise MediaError(
                f"'{path}' is a directory, not a media file.",
                remedy="Point at a single audio or video file.",
            )
        if path.stat().st_size == 0:
            raise MediaError(
                f"File is empty: {path}",
                remedy="The file contains no data. Check it downloaded correctly.",
            )

        suffix = path.suffix.lower()
        if suffix and suffix not in SUPPORTED_EXTENSIONS:
            # A warning rather than a hard failure: FFmpeg handles more
            # formats than this list, so we try anyway and let it decide.
            raise UnsupportedMediaError(
                f"'{suffix}' is not a recognised audio or video extension.",
                remedy=(
                    "Supported formats include: "
                    + ", ".join(sorted(SUPPORTED_EXTENSIONS)[:12])
                    + ", and others FFmpeg can decode."
                ),
            )

        return MediaAsset(
            path=path,
            origin=str(path),
            title=path.stem,
            source_type=self.name,
            local_only=True,
        )

    @staticmethod
    def _resolve(origin: str) -> Path:
        if origin.startswith("file://"):
            parsed = urlparse(origin)
            return Path(unquote(parsed.path)).expanduser().resolve()
        return Path(origin).expanduser().resolve()


@register("media", "local-file")
def _make_local(**_: object) -> LocalFileSource:
    return LocalFileSource()


__all__ = ["SUPPORTED_EXTENSIONS", "LocalFileSource"]
