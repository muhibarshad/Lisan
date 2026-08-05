"""Renderer lookup.

Keeps format selection in one place so the CLI, the API and the web UI all
agree on what ``--format html`` means.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from lisan.domain.models import LearningDocument
from lisan.errors import RenderError


@runtime_checkable
class Renderer(Protocol):
    name: str
    extension: str
    media_type: str

    def render(self, document: LearningDocument) -> str: ...


def _build(name: str, **kwargs: Any) -> Renderer:
    from lisan.render.exporters import AnkiRenderer, HTMLRenderer, JSONRenderer
    from lisan.render.markdown import MarkdownRenderer
    from lisan.render.subtitles import SRTRenderer, VTTRenderer

    builders = {
        "markdown": MarkdownRenderer,
        "md": MarkdownRenderer,
        "json": JSONRenderer,
        "html": HTMLRenderer,
        "srt": SRTRenderer,
        "vtt": VTTRenderer,
        "anki": AnkiRenderer,
        "csv": AnkiRenderer,
    }
    builder = builders.get(name.lower())
    if builder is None:
        raise RenderError(
            f"Unknown output format: '{name}'.",
            remedy=f"Available formats: {', '.join(FORMATS)}",
        )
    return builder(**kwargs)


#: Canonical format names, in the order they are offered to users.
FORMATS = ("markdown", "json", "html", "srt", "vtt", "anki")


def get_renderer(name: str, **kwargs: Any) -> Renderer:
    """Build a renderer by name."""
    return _build(name, **kwargs)


def render(document: LearningDocument, name: str = "markdown", **kwargs: Any) -> str:
    """Render a document in one call."""
    return get_renderer(name, **kwargs).render(document)


def extension_for(name: str) -> str:
    return get_renderer(name).extension


__all__ = ["FORMATS", "Renderer", "extension_for", "get_renderer", "render"]
