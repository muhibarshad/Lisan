"""LLM prompts and response schemas.

Design rules, all of which follow from the brief:

**No single mega-prompt.** Line analysis, passage insight and vocabulary are
separate calls with separate schemas. One giant prompt produces vague output,
cannot be retried granularly, and makes failures all-or-nothing.

**Deterministic facts are given, not asked.** Where the rule-based analyzer
already knows a word's morphology, that analysis is *included in the prompt*
as established fact. The model is explicitly told not to contradict it. This
is the difference between the LLM assisting analysis and the LLM inventing it.

**Translation layers are elicited separately.** Literal, natural and
contextual readings are distinct schema fields with distinct instructions,
because the brief identifies conflating them as a core failure mode.

**Uncertainty is a first-class output.** The model is asked to flag words it
is unsure about rather than guess, and the schema has a field for it.

Ollama's docs note the schema is not injected into the prompt, so the prompt
restates the expected shape.
"""

from __future__ import annotations

from typing import Any

from lisan.domain.models import Line, Token

# --------------------------------------------------------------------------
# System prompts
# --------------------------------------------------------------------------

LINE_ANALYSIS_SYSTEM = """\
You are a careful language teacher preparing study notes for a learner.

Your job is accuracy, not fluency. A learner will trust what you write, so a
confident wrong answer is much worse than an admission of uncertainty.

Rules you must follow:

1. NEVER contradict the linguistic facts given to you. When a word's
   morphology or root is provided, it comes from a deterministic analyzer and
   is correct. Use it; do not restate it differently.
2. Distinguish clearly between the three translation layers:
   - literal: follows the original word order and structure, even if the
     result reads awkwardly in {target}.
   - natural: how a fluent {target} speaker would actually express it.
   - context: what the speaker MEANS -- the intent, implication or rhetorical
     force behind the words. Not a third translation.
3. If you are unsure of a word's meaning in this context, say so in the
   `uncertain_words` list rather than inventing a gloss.
4. Do not add religious, political or moral commentary that is not present in
   the source text.
5. Write all explanations in {target}.

Respond only with JSON matching the requested structure."""


PASSAGE_INSIGHT_SYSTEM = """\
You are a language teacher summarising a complete passage for a learner.

You have already analysed each line individually. Now explain the passage as a
whole: its message, its themes, and anything a learner needs to know to
understand it properly.

Rules:

1. Base everything on the text provided. Do not speculate about the speaker's
   identity, the occasion, or facts not in the text.
2. If the passage is a well-known text (scripture, a famous poem, a proverb),
   you may note that, but only if you are confident.
3. Language notes should teach a grammatical or stylistic pattern the learner
   can reuse, not restate the translation.
4. Cultural notes should explain references a non-native speaker would miss.
   Omit them if there are none -- do not invent cultural significance.
5. Write in {target}.

Respond only with JSON matching the requested structure."""


# --------------------------------------------------------------------------
# JSON schemas
#
# Constrained by the backend during sampling, so malformed JSON is impossible.
# additionalProperties is left off: llama.cpp defaults to disallowing extras,
# which is what we want.
# --------------------------------------------------------------------------

LINE_ANALYSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "words": {
            "type": "array",
            "description": "One entry per word, in order.",
            "items": {
                "type": "object",
                "properties": {
                    "surface": {
                        "type": "string",
                        "description": "The word exactly as it appears.",
                    },
                    "literal_meaning": {
                        "type": "string",
                        "description": "Dictionary meaning out of context.",
                    },
                    "contextual_meaning": {
                        "type": "string",
                        "description": "Meaning as used in this specific line.",
                    },
                    "notes": {
                        "type": "string",
                        "description": "Optional short note. Empty string if none.",
                    },
                },
                "required": ["surface", "literal_meaning", "contextual_meaning"],
            },
        },
        "literal_translation": {
            "type": "string",
            "description": "Close to the original structure, even if awkward.",
        },
        "natural_translation": {
            "type": "string",
            "description": "Fluent, idiomatic rendering.",
        },
        "context": {
            "type": "string",
            "description": "What the speaker means and why -- the mafhoom.",
        },
        "uncertain_words": {
            "type": "array",
            "description": "Words you could not confidently gloss.",
            "items": {"type": "string"},
        },
        "grammar_notes": {
            "type": "array",
            "description": "Optional grammatical observations about this line.",
            "items": {"type": "string"},
        },
    },
    "required": [
        "words",
        "literal_translation",
        "natural_translation",
        "context",
    ],
}


PASSAGE_INSIGHT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
            "description": "Two or three sentences describing what this passage is.",
        },
        "overall_meaning": {
            "type": "string",
            "description": "The message of the passage as a whole.",
        },
        "themes": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Recurring concepts, a few words each.",
        },
        "language_notes": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Reusable grammar or style patterns.",
        },
        "cultural_notes": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Background a non-native speaker would need. May be empty.",
        },
        "title": {
            "type": "string",
            "description": "A short descriptive title, at most eight words.",
        },
    },
    "required": ["summary", "overall_meaning"],
}


VOCABULARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "vocabulary": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "term": {"type": "string"},
                    "meaning": {"type": "string"},
                    "note": {"type": "string"},
                },
                "required": ["term", "meaning"],
            },
        }
    },
    "required": ["vocabulary"],
}


# --------------------------------------------------------------------------
# Prompt builders
# --------------------------------------------------------------------------


def build_line_prompt(
    line: Line,
    language_name: str,
    target_language: str,
    previous: str | None = None,
    following: str | None = None,
) -> str:
    """Build the user prompt for analyzing one line.

    Known morphology is presented as established fact so the model completes
    the analysis rather than redoing it. Neighbouring lines are supplied as
    context because pronoun reference and rhetorical force often depend on
    them -- but they are clearly marked as context, not as material to
    translate.
    """
    parts: list[str] = [
        f"Language: {language_name}",
        f"Explain in: {target_language}",
        "",
    ]

    if previous:
        parts.append(f"Previous line (context only, do not translate): {previous}")
    if following:
        parts.append(f"Next line (context only, do not translate): {following}")
    if previous or following:
        parts.append("")

    parts.append("LINE TO ANALYSE:")
    parts.append(line.text)
    parts.append("")

    known = _format_known_analysis(line.tokens)
    if known:
        parts.append(
            "ESTABLISHED LINGUISTIC FACTS (from a morphological analyzer -- "
            "treat these as correct and do not contradict them):"
        )
        parts.append(known)
        parts.append("")

    words = [t.surface for t in line.tokens]
    parts.append(
        f"Provide an entry for each of these {len(words)} words, in this exact "
        f"order: {', '.join(words)}"
    )
    parts.append("")
    parts.append(
        "Return JSON with: words (array of {surface, literal_meaning, "
        "contextual_meaning, notes}), literal_translation, natural_translation, "
        "context, uncertain_words, grammar_notes."
    )
    return "\n".join(parts)


def _format_known_analysis(tokens: list[Token]) -> str:
    """Render deterministic analysis as a compact fact list for the prompt."""
    lines: list[str] = []
    for token in tokens:
        facts: list[str] = []
        if token.part_of_speech is not None:
            facts.append(token.part_of_speech.value.replace("_", " "))
        if token.morphology is not None:
            facts.append(str(token.morphology.value))
        if token.root is not None:
            facts.append(f"root {token.root.value}")
        if token.literal_meaning is not None:
            facts.append(f'means "{token.literal_meaning.value}"')
        if facts:
            lines.append(f"  - {token.surface}: {'; '.join(facts)}")
    return "\n".join(lines)


def build_passage_prompt(
    lines: list[Line],
    language_name: str,
    target_language: str,
    max_lines: int = 60,
) -> str:
    """Build the whole-passage interpretation prompt.

    Includes each line's natural translation alongside the original so the
    model reasons over meaning rather than re-translating from scratch.
    """
    parts = [
        f"Language: {language_name}",
        f"Explain in: {target_language}",
        "",
        "FULL PASSAGE:",
    ]

    shown = lines[:max_lines]
    for index, line in enumerate(shown, start=1):
        parts.append(f"{index}. {line.text}")
        natural = line.translation.natural
        if natural is not None:
            parts.append(f"   ({natural.value})")

    if len(lines) > max_lines:
        parts.append(f"... and {len(lines) - max_lines} more lines")

    parts.append("")
    parts.append(
        "Return JSON with: title, summary, overall_meaning, themes, "
        "language_notes, cultural_notes."
    )
    return "\n".join(parts)


def build_vocabulary_prompt(
    terms: list[str], language_name: str, target_language: str
) -> str:
    return (
        f"These are notable words from a {language_name} passage.\n"
        f"Give a concise {target_language} meaning for each, suitable for a "
        f"vocabulary list.\n\n"
        + "\n".join(f"- {t}" for t in terms)
        + '\n\nReturn JSON: {"vocabulary": [{"term": "...", "meaning": "...", '
        '"note": "..."}]}'
    )


__all__ = [
    "LINE_ANALYSIS_SCHEMA",
    "LINE_ANALYSIS_SYSTEM",
    "PASSAGE_INSIGHT_SCHEMA",
    "PASSAGE_INSIGHT_SYSTEM",
    "VOCABULARY_SCHEMA",
    "build_line_prompt",
    "build_passage_prompt",
    "build_vocabulary_prompt",
]
