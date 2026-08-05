"""User-facing error types.

Every failure a normal user can trigger is represented here with a *remedy*:
a short, concrete instruction telling them how to fix it. The CLI and the API
both render ``LisanError`` without a traceback, so a missing FFmpeg install
produces installation instructions rather than a stack dump.

Internal bugs deliberately do *not* subclass :class:`LisanError` -- they should
surface as ordinary tracebacks so they get reported and fixed.
"""

from __future__ import annotations


class LisanError(Exception):
    """Base class for expected, explainable failures.

    :param message: What went wrong, in plain language.
    :param remedy: How the user can fix it.
    :param detail: Underlying technical detail (logged, shown with ``--verbose``).
    """

    #: Stable machine-readable code, surfaced in API responses.
    code = "lisan_error"
    #: Suggested HTTP status when raised inside the API.
    http_status = 500

    def __init__(
        self,
        message: str,
        remedy: str | None = None,
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.remedy = remedy
        self.detail = detail

    def to_dict(self) -> dict[str, str | None]:
        return {
            "code": self.code,
            "message": self.message,
            "remedy": self.remedy,
            "detail": self.detail,
        }

    def render(self, verbose: bool = False) -> str:
        """Format for terminal display."""
        out = [self.message]
        if self.remedy:
            out.append("")
            out.append(self.remedy)
        if verbose and self.detail:
            out.append("")
            out.append(f"Detail: {self.detail}")
        return "\n".join(out)


class ConfigurationError(LisanError):
    code = "configuration_error"
    http_status = 400


class DependencyMissingError(LisanError):
    """A required external binary or Python package is not installed."""

    code = "dependency_missing"
    http_status = 503

    @classmethod
    def binary(cls, name: str, install_hint: str) -> DependencyMissingError:
        return cls(
            f"Required program '{name}' was not found on your PATH.",
            remedy=install_hint,
        )

    @classmethod
    def package(cls, name: str, extra: str) -> DependencyMissingError:
        return cls(
            f"The Python package '{name}' is required for this provider but is not installed.",
            remedy=f"Install it with:\n    pip install 'lisan[{extra}]'\nor:\n    pip install {name}",
        )


class MediaError(LisanError):
    """Could not obtain or decode the requested media."""

    code = "media_error"
    http_status = 422


class DownloadError(MediaError):
    code = "download_error"
    http_status = 422


class UnsupportedMediaError(MediaError):
    code = "unsupported_media"
    http_status = 415


class TranscriptionError(LisanError):
    code = "transcription_error"
    http_status = 500


class EmptyTranscriptError(TranscriptionError):
    """Audio produced no speech. Common with music-only or silent clips."""

    code = "empty_transcript"
    http_status = 422

    def __init__(self, detail: str | None = None) -> None:
        super().__init__(
            "No speech could be detected in this audio.",
            remedy=(
                "This usually means the clip is silent, music-only, or too noisy.\n"
                "Try a clip with clearer speech, or set TRANSCRIPTION_MODEL to a "
                "larger model such as 'medium' for difficult audio."
            ),
            detail=detail,
        )


class ProviderError(LisanError):
    """A pluggable provider failed at runtime."""

    code = "provider_error"
    http_status = 502


class ProviderNotFoundError(ConfigurationError):
    code = "provider_not_found"
    http_status = 400

    def __init__(self, kind: str, name: str, available: list[str]) -> None:
        options = ", ".join(sorted(available)) or "(none registered)"
        super().__init__(
            f"Unknown {kind} provider: '{name}'.",
            remedy=f"Available {kind} providers: {options}",
        )


class LLMUnavailableError(ProviderError):
    """The local model server is not reachable."""

    code = "llm_unavailable"
    http_status = 503

    @classmethod
    def ollama(cls, base_url: str, detail: str | None = None) -> LLMUnavailableError:
        return cls(
            f"Could not reach the Ollama server at {base_url}.",
            remedy=(
                "Start Ollama and pull the default model:\n"
                "    ollama serve\n"
                "    ollama pull qwen3:4b-instruct-2507-q4_K_M\n\n"
                "If Ollama runs elsewhere, set LISAN_LLM__BASE_URL to its address.\n"
                "To run without an LLM, use --no-llm (you still get the transcript "
                "and rule-based analysis)."
            ),
            detail=detail,
        )


class ModelNotFoundError(ProviderError):
    code = "model_not_found"
    http_status = 503

    @classmethod
    def ollama(cls, model: str, base_url: str) -> ModelNotFoundError:
        return cls(
            f"The model '{model}' is not available on the Ollama server at {base_url}.",
            remedy=f"Download it with:\n    ollama pull {model}",
        )


class AnalysisError(LisanError):
    code = "analysis_error"
    http_status = 500


class UnsupportedLanguageError(LisanError):
    """No dedicated processor exists; the generic path is used instead."""

    code = "unsupported_language"
    http_status = 422


class JobNotFoundError(LisanError):
    code = "job_not_found"
    http_status = 404


class RenderError(LisanError):
    """A document cannot be rendered in the requested format.

    422 rather than 500: naming a format that does not exist, or asking for
    subtitles from a document with no timestamps, is a bad request. The server
    is behaving correctly by refusing, and a 500 would wrongly suggest a bug.
    """

    code = "render_error"
    http_status = 422


# Reusable install hints, kept in one place so messages stay consistent.
FFMPEG_HINT = (
    "Install FFmpeg:\n"
    "    Debian/Ubuntu:  sudo apt install ffmpeg\n"
    "    macOS:          brew install ffmpeg\n"
    "    Fedora:         sudo dnf install ffmpeg\n"
    "    Windows:        winget install Gyan.FFmpeg\n"
    "    Conda:          conda install -c conda-forge ffmpeg"
)

YTDLP_HINT = (
    "Install yt-dlp:\n"
    "    pip install 'lisan[download]'\n"
    "or:\n"
    "    pip install -U yt-dlp"
)


__all__ = [
    "FFMPEG_HINT",
    "YTDLP_HINT",
    "AnalysisError",
    "ConfigurationError",
    "DependencyMissingError",
    "DownloadError",
    "EmptyTranscriptError",
    "JobNotFoundError",
    "LLMUnavailableError",
    "LisanError",
    "MediaError",
    "ModelNotFoundError",
    "ProviderError",
    "ProviderNotFoundError",
    "RenderError",
    "TranscriptionError",
    "UnsupportedLanguageError",
    "UnsupportedMediaError",
]
