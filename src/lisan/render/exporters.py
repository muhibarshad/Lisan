"""JSON, HTML and Anki exporters."""

from __future__ import annotations

import csv
import html
import io

from lisan.domain.models import LearningDocument


class JSONRenderer:
    """Full document as JSON, including all provenance.

    This is the interoperability format: it is lossless, so another tool can
    consume Lisan's analysis without re-running the pipeline, and it is what
    the web UI fetches.
    """

    name = "json"
    extension = "json"
    media_type = "application/json"

    def __init__(self, indent: int | None = 2) -> None:
        self.indent = indent

    def render(self, document: LearningDocument) -> str:
        return document.model_dump_json(indent=self.indent, exclude_none=True)


class AnkiRenderer:
    """Anki-importable CSV of vocabulary.

    Anki's plain-text importer wants one note per row with a stable column
    order. Semicolon-free content is not guaranteed, so this uses proper CSV
    quoting rather than naive joining.
    """

    name = "anki"
    extension = "csv"
    media_type = "text/csv"

    def render(self, document: LearningDocument) -> str:
        buffer = io.StringIO()
        writer = csv.writer(buffer, quoting=csv.QUOTE_MINIMAL)

        # Front, Back, Reading, Grammar, Tags -- a conventional layout that
        # maps onto Anki's Basic note type without custom field setup.
        writer.writerow(["Front", "Back", "Reading", "Grammar", "Tags"])

        for entry in document.insight.vocabulary:
            grammar_parts = []
            if entry.part_of_speech:
                grammar_parts.append(str(entry.part_of_speech))
            if entry.root:
                grammar_parts.append(f"root: {entry.root}")

            tags = ["lisan", document.language.code]
            writer.writerow(
                [
                    entry.term,
                    entry.meaning,
                    entry.transliteration or "",
                    "; ".join(grammar_parts),
                    " ".join(tags),
                ]
            )

        return buffer.getvalue()


class HTMLRenderer:
    """Self-contained HTML page.

    Everything is inlined -- no CDN, no external font, no script -- so the
    file works offline, can be emailed, and prints to PDF from any browser.
    That covers the brief's PDF requirement without adding a PDF toolchain.
    """

    name = "html"
    extension = "html"
    media_type = "text/html"

    def render(self, document: LearningDocument) -> str:
        rtl = document.language.is_rtl
        is_urdu = document.target_language.lower() in ("ur", "urdu")
        lang_attr = "ur" if is_urdu else "en"

        parts: list[str] = [
            "<!DOCTYPE html>",
            f'<html lang="{lang_attr}">',
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f"<title>{html.escape(document.title)}</title>",
            f"<style>{_CSS}</style>",
            "</head>",
            "<body>",
            "<main>",
            f"<h1>{html.escape(document.title)}</h1>",
        ]

        if is_urdu:
            parts.append('<p style="font-size:1.3rem">بسم اللہ ❤️</p>')

        parts.append('<dl class="meta">')
        lang_label = "زبان" if is_urdu else "Language"
        parts.append(
            f"<dt>{lang_label}</dt><dd>{html.escape(document.language.name)}</dd>"
        )
        if document.media.duration:
            dur_label = "دورانیہ" if is_urdu else "Duration"
            parts.append(
                f"<dt>{dur_label}</dt><dd>{document.media.duration:.0f}s</dd>"
            )
        lines_label = "سطریں" if is_urdu else "Lines"
        parts.append(f"<dt>{lines_label}</dt><dd>{document.line_count}</dd>")
        parts.append("</dl>")

        if document.warnings:
            parts.append('<div class="warn"><strong>Notes</strong><ul>')
            for warning in document.warnings:
                parts.append(f"<li>{html.escape(warning)}</li>")
            parts.append("</ul></div>")

        # Original text
        orig_heading = "📜 اصل عبارت" if is_urdu else "Original Text"
        parts.append(f"<h2>{orig_heading}</h2>")
        direction = ' dir="rtl" class="rtl"' if rtl else ""
        parts.append(f"<blockquote{direction}>")
        for line in document.lines:
            parts.append(f"<p>{html.escape(line.text)}</p>")
        parts.append("</blockquote>")

        # Lines
        for line in document.lines:
            parts.append('<section class="line">')
            if is_urdu:
                heading = f"سطر {line.index + 1}"
            else:
                heading = f"Line {line.index + 1}"
            if line.span is not None:
                heading += (
                    f' <span class="ts">{line.span.start:.1f}s–{line.span.end:.1f}s</span>'
                )
            parts.append(f"<h2>{heading}</h2>")
            parts.append(
                f'<p class="orig"{direction}>{html.escape(line.text)}</p>'
            )
            if line.transliteration is not None:
                parts.append(
                    f'<p class="translit">{html.escape(str(line.transliteration.value))}</p>'
                )

            if line.tokens:
                if is_urdu:
                    # Expanded word blocks for Urdu
                    parts.append(f'<h3>① لفظ بہ لفظ</h3>')
                    parts.append('<div class="word-blocks">')
                    for token in line.tokens:
                        cell_dir = ' dir="rtl"' if rtl else ""
                        parts.append(f'<div class="word-block"{cell_dir}>')
                        parts.append(
                            f'<h4 class="w">{html.escape(token.surface)}</h4>'
                        )
                        root_letters = token.features.get("root_letters")
                        if root_letters:
                            parts.append(
                                f'<p><strong>مادہ:</strong> {html.escape(root_letters)}</p>'
                            )
                        elif token.root is not None:
                            parts.append(
                                f'<p><strong>مادہ:</strong> {html.escape(str(token.root.value))}</p>'
                            )
                        if token.transliteration is not None:
                            parts.append(
                                f'<p class="translit">تلفظ: <em>{html.escape(str(token.transliteration.value))}</em></p>'
                            )
                        if token.literal_meaning is not None:
                            parts.append(
                                f'<p><strong>لغوی معنی:</strong> {html.escape(str(token.literal_meaning.value))}</p>'
                            )
                        if token.contextual_meaning is not None:
                            parts.append(
                                f'<p><strong>سیاق و سباق:</strong> {html.escape(str(token.contextual_meaning.value))}</p>'
                            )
                        roman_urdu = token.features.get("roman_urdu")
                        if roman_urdu:
                            parts.append(
                                f'<p><em>Roman Urdu: {html.escape(roman_urdu)}</em></p>'
                            )
                        deep_meaning = token.features.get("deep_meaning")
                        if deep_meaning:
                            parts.append(
                                f'<p class="deep">🌿 {html.escape(deep_meaning)}</p>'
                            )
                        if token.morphology is not None:
                            parts.append(
                                f'<p class="g">صرف و نحو: {html.escape(str(token.morphology.value))}</p>'
                            )
                        if token.needs_review:
                            parts.append('<p class="flag">⚠ غیر یقینی</p>')
                        parts.append("</div>")
                    parts.append("</div>")
                else:
                    # Standard table for non-Urdu
                    parts.append("<table><thead><tr>")
                    parts.append(
                        "<th>Word</th><th>Transliteration</th><th>Meaning</th><th>Grammar</th>"
                    )
                    parts.append("</tr></thead><tbody>")
                    for token in line.tokens:
                        word_cell = html.escape(token.surface)
                        translit = (
                            html.escape(str(token.transliteration.value))
                            if token.transliteration is not None
                            else "—"
                        )
                        meaning = html.escape(token.display_meaning)
                        if token.needs_review:
                            meaning += ' <span class="flag" title="uncertain">⚠</span>'
                        grammar = (
                            html.escape(str(token.morphology.value))
                            if token.morphology is not None
                            else "—"
                        )
                        cell_dir = ' dir="rtl"' if rtl else ""
                        parts.append(
                            f"<tr><td{cell_dir} class='w'>{word_cell}</td>"
                            f"<td><em>{translit}</em></td><td>{meaning}</td>"
                            f"<td class='g'>{grammar}</td></tr>"
                        )
                    parts.append("</tbody></table>")

            # Translations
            if is_urdu:
                for label, field in (
                    ("لفظی ترجمہ", line.translation.literal),
                    ("فصیح ترجمہ", line.translation.natural),
                    ("مفہوم", line.translation.context),
                ):
                    if field is not None:
                        parts.append(
                            f"<h3>{label}</h3><p>{html.escape(str(field.value))}</p>"
                        )
                # Notes (deep meaning + grammar)
                if line.notes:
                    parts.append("<h3>🌿 گہرا مفہوم</h3>")
                    for note in line.notes:
                        parts.append(f"<p>{html.escape(note)}</p>")
            else:
                for label, field in (
                    ("Literal", line.translation.literal),
                    ("Natural", line.translation.natural),
                    ("Context / Mafhoom", line.translation.context),
                ):
                    if field is not None:
                        parts.append(
                            f"<h3>{label}</h3><p>{html.escape(str(field.value))}</p>"
                        )
            parts.append("</section>")

        # Insight
        insight = document.insight
        if is_urdu:
            if insight.overall_meaning is not None:
                parts.append("<h2>مجموعی مفہوم</h2>")
                parts.append(f"<p>{html.escape(str(insight.overall_meaning.value))}</p>")
            if insight.cultural_notes:
                parts.append("<h2>❤️ اصل مفہوم</h2>")
                for note in insight.cultural_notes:
                    parts.append(f"<p>{html.escape(note)}</p>")
            for title, items in (
                ("موضوعات", insight.themes),
                ("📝 لسانی نوٹس", insight.language_notes),
            ):
                if items:
                    parts.append(f"<h2>{title}</h2><ul>")
                    parts.extend(f"<li>{html.escape(i)}</li>" for i in items)
                    parts.append("</ul>")
        else:
            if insight.overall_meaning is not None:
                parts.append("<h2>Overall Meaning</h2>")
                parts.append(f"<p>{html.escape(str(insight.overall_meaning.value))}</p>")
            for title, items in (
                ("Themes", insight.themes),
                ("Language Notes", insight.language_notes),
                ("Cultural Notes", insight.cultural_notes),
            ):
                if items:
                    parts.append(f"<h2>{title}</h2><ul>")
                    parts.extend(f"<li>{html.escape(i)}</li>" for i in items)
                    parts.append("</ul>")

        if insight.vocabulary:
            vocab_h = "📚 اہم الفاظ" if is_urdu else "Vocabulary"
            parts.append(f"<h2>{vocab_h}</h2><table><thead><tr>")
            if is_urdu:
                parts.append("<th>لفظ</th><th>تلفظ</th><th>معنی</th><th>#</th>")
            else:
                parts.append("<th>Word</th><th>Reading</th><th>Meaning</th><th>#</th>")
            parts.append("</tr></thead><tbody>")
            for entry in insight.vocabulary:
                cell_dir = ' dir="rtl"' if rtl else ""
                parts.append(
                    f"<tr><td{cell_dir} class='w'>{html.escape(entry.term)}</td>"
                    f"<td><em>{html.escape(entry.transliteration or '—')}</em></td>"
                    f"<td>{html.escape(entry.meaning)}</td>"
                    f"<td>{entry.frequency}</td></tr>"
                )
            parts.append("</tbody></table>")

        footer_text = ("Lisan سے تیار کیا گیا۔ سیاقی وضاحتیں ماڈل سے تیار شدہ ہیں۔"
                       if is_urdu
                       else "Generated by Lisan. Contextual explanations are model-generated and unverified.")
        parts.append(f'<footer><p>{footer_text}</p></footer>')
        parts.extend(["</main>", "</body>", "</html>"])
        return "\n".join(parts)


_CSS = """
:root { --fg:#1a1a1a; --muted:#666; --line:#e2e2e2; --accent:#0b6; --bg:#fff; }
@media (prefers-color-scheme: dark) {
  :root { --fg:#e8e8e8; --muted:#999; --line:#333; --bg:#141414; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
  font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
main { max-width: 52rem; margin: 0 auto; padding: 2rem 1.25rem 4rem; }
h1 { font-size:1.9rem; margin:0 0 1rem; }
h2 { font-size:1.3rem; margin:2rem 0 .75rem; padding-top:1rem;
  border-top:1px solid var(--line); }
h3 { font-size:1rem; margin:1.25rem 0 .35rem; color:var(--muted);
  text-transform:uppercase; letter-spacing:.04em; }
.meta { display:grid; grid-template-columns:auto 1fr; gap:.2rem 1rem;
  font-size:.9rem; color:var(--muted); margin:0 0 1.5rem; }
.meta dt { font-weight:600; }
.meta dd { margin:0; }
.rtl, [dir="rtl"] { direction:rtl; text-align:right; }
.orig { font-size:1.5rem; line-height:2.1; margin:.5rem 0; }
.translit { color:var(--muted); font-style:italic; margin:.25rem 0 1rem; }
.ts { font-size:.8rem; color:var(--muted); font-weight:400; }
table { width:100%; border-collapse:collapse; margin:.75rem 0 1.25rem;
  font-size:.94rem; }
th, td { text-align:left; padding:.5rem .6rem; border-bottom:1px solid var(--line);
  vertical-align:top; }
th { font-size:.78rem; text-transform:uppercase; letter-spacing:.05em;
  color:var(--muted); }
td.w { font-size:1.2rem; }
td.g { color:var(--muted); font-size:.86rem; }
.flag { color:#c80; cursor:help; }
blockquote { margin:0; padding:1rem 1.25rem; background:rgba(128,128,128,.08);
  border-radius:.5rem; font-size:1.25rem; line-height:2; }
blockquote p { margin:.25rem 0; }
.warn { padding:.75rem 1rem; background:rgba(200,140,0,.12);
  border-left:3px solid #c80; border-radius:.25rem; margin:1rem 0;
  font-size:.9rem; }
.warn ul { margin:.4rem 0 0; padding-left:1.2rem; }
.line { margin-bottom:1rem; }
footer { margin-top:3rem; padding-top:1rem; border-top:1px solid var(--line);
  color:var(--muted); font-size:.85rem; }
@media print {
  body { background:#fff; color:#000; }
  h2 { page-break-after:avoid; }
  .line { page-break-inside:avoid; }
}
@media (max-width:34rem) {
  .orig { font-size:1.3rem; }
  table { font-size:.85rem; }
  th, td { padding:.4rem .35rem; }
}
"""


__all__ = ["AnkiRenderer", "HTMLRenderer", "JSONRenderer"]
