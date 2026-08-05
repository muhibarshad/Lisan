"""Markdown renderer.

The primary output format. It must read well in GitHub, Obsidian, Notion and
a plain text editor, which rules out anything clever -- no HTML wrappers, no
extension-specific syntax.

Right-to-left text is the interesting problem. Arabic inside a Markdown table
renders unpredictably because the pipe characters and the RTL run fight over
direction. The fix used here is the Unicode isolate pair (U+2068 FSI /
U+2069 PDI), which scopes bidirectional resolution to the cell contents and is
respected by every renderer that implements the Unicode bidi algorithm --
unlike ``dir="rtl"`` attributes, which plain-text viewers ignore.
"""

from __future__ import annotations

from lisan.domain.models import (
    LearningDocument,
    Line,
    Source,
    TimeSpan,
    Token,
)

#: Unicode directional isolates. Wrapping RTL text in these keeps it from
#: reordering surrounding punctuation and table pipes.
FSI = "\u2068"  # First Strong Isolate
PDI = "\u2069"  # Pop Directional Isolate

#: Marks a value the reader should not take at face value.
UNCERTAIN_MARK = "⚠"


class MarkdownRenderer:
    """Renders a :class:`LearningDocument` as a study document."""

    name = "markdown"
    extension = "md"
    media_type = "text/markdown"

    def __init__(
        self,
        include_timestamps: bool = True,
        include_word_table: bool = True,
        include_provenance: bool = True,
        include_toc: bool = True,
    ) -> None:
        self.include_timestamps = include_timestamps
        self.include_word_table = include_word_table
        self.include_provenance = include_provenance
        self.include_toc = include_toc

    def render(self, document: LearningDocument) -> str:
        blocks: list[str] = [
            self._header(document),
            self._original_text(document),
        ]
        if self.include_toc and len(document.lines) > 3:
            blocks.append(self._toc(document))

        blocks.append(self._lines(document))

        insight = self._insight(document)
        if insight:
            blocks.append(insight)

        vocabulary = self._vocabulary(document)
        if vocabulary:
            blocks.append(vocabulary)

        if self.include_provenance:
            blocks.append(self._footer(document))

        return "\n\n".join(b for b in blocks if b).rstrip() + "\n"

    # -- sections ---------------------------------------------------------

    def _header(self, document: LearningDocument) -> str:
        lines = [f"# {document.title}", ""]

        rows = [
            ("Language", self._language_label(document)),
            ("Explanations in", document.target_language.upper()),
        ]
        if document.media.origin and document.media.origin != "(text input)":
            rows.append(("Source", f"`{document.media.origin}`"))
        if document.media.uploader:
            rows.append(("Uploader", document.media.uploader))
        if document.media.duration:
            rows.append(("Duration", _duration(document.media.duration)))
        rows.append(("Lines", str(document.line_count)))
        rows.append(("Words", str(document.total_tokens)))

        for label, value in rows:
            lines.append(f"**{label}:** {value}  ")

        if document.warnings:
            lines.append("")
            lines.append("> [!NOTE]")
            lines.append("> Some stages were skipped or degraded:")
            for warning in document.warnings:
                lines.append(f"> - {warning}")

        if document.review_count:
            lines.append("")
            lines.append(
                f"> {UNCERTAIN_MARK} {document.review_count} word(s) are marked "
                "uncertain. Treat those glosses with caution."
            )

        return "\n".join(lines)

    def _language_label(self, document: LearningDocument) -> str:
        language = document.language
        label = language.name
        if language.variety:
            label += f" ({language.variety})"
        if language.confidence is not None:
            label += f" — detected with {language.confidence:.0%} confidence"
        return label

    def _original_text(self, document: LearningDocument) -> str:
        """The unmodified transcript, preserved as required by the brief."""
        rtl = document.language.is_rtl
        body = "\n".join(
            _isolate(line.text) if rtl else line.text for line in document.lines
        )
        return f"---\n\n## Original Text\n\n{body}"

    def _toc(self, document: LearningDocument) -> str:
        entries = ["---", "", "## Contents", ""]
        for line in document.lines:
            preview = _truncate(line.text, 48)
            anchor = f"#line-{line.index + 1}"
            entries.append(f"{line.index + 1}. [{preview}]({anchor})")
        return "\n".join(entries)

    def _lines(self, document: LearningDocument) -> str:
        rtl = document.language.is_rtl
        blocks: list[str] = []
        for line in document.lines:
            blocks.append(self._line(line, document, rtl))
        return "\n\n".join(blocks)

    def _line(self, line: Line, document: LearningDocument, rtl: bool) -> str:
        heading = f"## Line {line.index + 1}"
        if self.include_timestamps and line.span is not None:
            heading += f"  `{_timestamp(line.span)}`"

        parts = ["---", "", heading, ""]

        # The original, always first and always verbatim.
        parts.append(f"### {document.language.name}")
        parts.append("")
        parts.append(_isolate(line.text) if rtl else line.text)
        parts.append("")

        if line.transliteration is not None:
            parts.append(f"*{line.transliteration.value}*")
            parts.append("")

        if self.include_word_table and line.tokens:
            parts.append("### Word by Word")
            parts.append("")
            parts.append(self._word_table(line.tokens, rtl))
            parts.append("")

        translation = line.translation
        if translation.literal is not None:
            parts.append("### Literal Translation")
            parts.append("")
            parts.append(str(translation.literal.value))
            parts.append("")
        if translation.natural is not None:
            parts.append("### Natural Translation")
            parts.append("")
            parts.append(str(translation.natural.value))
            parts.append("")
        if translation.context is not None:
            parts.append("### Context / Mafhoom")
            parts.append("")
            parts.append(str(translation.context.value))
            parts.append("")

        if line.notes:
            parts.append("### Notes")
            parts.append("")
            for note in line.notes:
                parts.append(f"- {note}")
            parts.append("")

        return "\n".join(parts).rstrip()

    def _word_table(self, tokens: list[Token], rtl: bool) -> str:
        """Render the word-by-word table.

        Columns are chosen per line: a transliteration or grammar column is
        only emitted when at least one token has that data, so tables never
        contain a column of dashes.
        """
        has_translit = any(t.transliteration is not None for t in tokens)
        has_grammar = any(
            t.morphology is not None or t.part_of_speech is not None for t in tokens
        )
        has_root = any(t.root is not None for t in tokens)

        headers = ["Word"]
        if has_translit:
            headers.append("Transliteration")
        headers.append("Meaning")
        if has_root:
            headers.append("Root")
        if has_grammar:
            headers.append("Grammar")

        rows = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]

        for token in tokens:
            cells = [_isolate(token.surface) if rtl else token.surface]
            if has_translit:
                cells.append(
                    str(token.transliteration.value)
                    if token.transliteration is not None
                    else "—"
                )
            cells.append(self._meaning_cell(token))
            if has_root:
                cells.append(
                    _isolate(str(token.root.value))
                    if token.root is not None and rtl
                    else (str(token.root.value) if token.root is not None else "—")
                )
            if has_grammar:
                cells.append(self._grammar_cell(token))
            rows.append("| " + " | ".join(_escape_cell(c) for c in cells) + " |")

        return "\n".join(rows)

    def _meaning_cell(self, token: Token) -> str:
        """Show the contextual sense, noting the dictionary sense if different.

        Uncertain values are flagged so a learner knows which glosses to
        double-check -- the visible half of the provenance system.
        """
        contextual = token.contextual_meaning
        literal = token.literal_meaning

        if contextual is None and literal is None:
            return "—"

        if contextual is not None:
            text = str(contextual.value)
            # Surface the dictionary sense too when it adds information.
            if literal is not None:
                literal_text = str(literal.value)
                if _differs(literal_text, text):
                    text = f"{text} *(lit. {literal_text})*"
            if contextual.evidence.certainty.needs_flag:
                text = f"{text} {UNCERTAIN_MARK}"
            return text

        text = str(literal.value)
        if literal.evidence.certainty.needs_flag:
            text = f"{text} {UNCERTAIN_MARK}"
        return text

    def _grammar_cell(self, token: Token) -> str:
        parts: list[str] = []
        if token.morphology is not None:
            parts.append(str(token.morphology.value))
        elif token.part_of_speech is not None:
            parts.append(str(token.part_of_speech.value).replace("_", " "))

        if not parts:
            return "—"

        text = "; ".join(parts)
        evidence = (token.morphology or token.part_of_speech).evidence
        if evidence.alternatives:
            text += f" *(or: {'; '.join(evidence.alternatives[:2])})*"
        return text

    def _insight(self, document: LearningDocument) -> str:
        insight = document.insight
        has_content = any(
            [
                insight.summary,
                insight.overall_meaning,
                insight.themes,
                insight.language_notes,
                insight.cultural_notes,
            ]
        )
        if not has_content:
            return ""

        parts = ["---", ""]

        if insight.summary is not None:
            parts.extend(["## Summary", "", str(insight.summary.value), ""])
        if insight.overall_meaning is not None:
            parts.extend(
                ["## Overall Meaning", "", str(insight.overall_meaning.value), ""]
            )
        if insight.themes:
            parts.extend(["## Themes", ""])
            parts.extend(f"- {t}" for t in insight.themes)
            parts.append("")
        if insight.language_notes:
            parts.extend(["## Language Notes", ""])
            parts.extend(f"- {n}" for n in insight.language_notes)
            parts.append("")
        if insight.cultural_notes:
            parts.extend(["## Cultural / Contextual Notes", ""])
            parts.extend(f"- {n}" for n in insight.cultural_notes)
            parts.append("")

        return "\n".join(parts).rstrip()

    def _vocabulary(self, document: LearningDocument) -> str:
        entries = document.insight.vocabulary
        if not entries:
            return ""

        rtl = document.language.is_rtl
        has_translit = any(e.transliteration for e in entries)
        has_root = any(e.root for e in entries)

        headers = ["Word"]
        if has_translit:
            headers.append("Transliteration")
        headers.append("Meaning")
        if has_root:
            headers.append("Root")
        headers.append("Count")

        rows = [
            "---",
            "",
            "## Important Vocabulary",
            "",
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]

        for entry in entries:
            cells = [_isolate(entry.term) if rtl else entry.term]
            if has_translit:
                cells.append(entry.transliteration or "—")
            cells.append(entry.meaning)
            if has_root:
                cells.append(
                    _isolate(entry.root) if entry.root and rtl else (entry.root or "—")
                )
            cells.append(str(entry.frequency))
            rows.append("| " + " | ".join(_escape_cell(c) for c in cells) + " |")

        return "\n".join(rows)

    def _footer(self, document: LearningDocument) -> str:
        """Disclose how the document was produced.

        Users are entitled to know which parts are deterministic analysis and
        which are model output before they memorise any of it.
        """
        parts = ["---", "", "## How This Was Generated", ""]

        generated = any(
            token.contextual_meaning is not None
            and token.contextual_meaning.evidence.source is Source.MODEL
            for _, token in document.iter_tokens()
        )

        parts.append(
            "| Stage | Provider | Status | Time |",
        )
        parts.append("| --- | --- | --- | --- |")
        for step in document.steps:
            duration = f"{step.duration_ms} ms" if step.duration_ms else "—"
            parts.append(
                f"| {step.name} | {step.provider or '—'} | {step.status} | {duration} |"
            )

        parts.append("")
        parts.append(
            "Word meanings marked in the Grammar column come from a rule-based "
            "morphological analyzer and are deterministic."
        )
        if generated:
            parts.append("")
            parts.append(
                "Contextual meanings, translations and the passage interpretation "
                "were produced by a language model. They are usually reliable but "
                "are not verified — check anything important against a dictionary "
                "or a teacher."
            )
        parts.append("")
        parts.append(f"*Generated by Lisan on {document.created_at:%Y-%m-%d}.*")
        return "\n".join(parts)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _isolate(text: str) -> str:
    """Wrap RTL text so surrounding punctuation does not reorder."""
    return f"{FSI}{text}{PDI}"


def _escape_cell(text: str) -> str:
    """Make a value safe inside a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ")


def _differs(literal: str, contextual: str) -> bool:
    """Whether the dictionary sense adds anything over the contextual one."""
    a = literal.strip().lower().rstrip("!.")
    b = contextual.strip().lower().rstrip("!.")
    return bool(a) and a != b and a not in b


def _truncate(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _timestamp(span: TimeSpan) -> str:
    return f"{_clock(span.start)} – {_clock(span.end)}"


def _clock(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _duration(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


__all__ = ["MarkdownRenderer"]
