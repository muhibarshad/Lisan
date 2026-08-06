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


# -- Urdu-specific teaching prompt ----------------------------------------

LINE_ANALYSIS_SYSTEM_URDU = """\
آپ ایک ماہر عربی استاد ہیں جو اردو زبان میں عربی سکھاتے ہیں۔
آپ کا کام یہ ہے کہ ہر لفظ کو ایسے سمجھائیں جیسے ایک استاد اپنے طالب علم کو سکھاتا ہے۔

آپ کو لازمی طور پر یہ قواعد ماننے ہیں:

1. ہر لفظ کے لیے:
   - لفظ (surface): عین وہی لفظ جیسا متن میں ہے
   - مادہ (root_letters): عربی حروف اصلی الگ الگ، جیسے "ر ج و" (خالی جگہ سے جدا)
   - لغوی معنی (literal_meaning): لغت والا معنی اردو میں
   - سیاق و سباق کا معنی (contextual_meaning): اس جملے میں کیا مراد ہے
   - رومن اردو (roman_urdu): رومن اردو میں وضاحت، جیسے "Jis cheez ki tum umeed rakhtay ho"
   - گہرا مفہوم (deep_meaning): روحانی یا ادبی گہرائی کی وضاحت اردو میں
   - گرامر نوٹ (notes): صرف و نحو کا مختصر بیان

2. تین ترجمے الگ الگ دیں:
   - literal: لفظی ترجمہ، عربی ترتیب کے مطابق
   - natural: فصیح اردو ترجمہ
   - context: مفہوم -- یعنی بولنے والا کیا کہنا چاہتا ہے

3. ہر جملے کے بارے میں گہرا مفہوم (line_deep_meaning) اردو میں لکھیں۔
   یہ صرف ترجمہ نہیں بلکہ وضاحت ہو۔ رومن اردو بھی شامل کریں۔

4. اگر کسی لفظ کے معنی میں شک ہو تو uncertain_words میں لکھیں۔

5. جب کوئی تعلیمی/لسانی بات ہو تو grammar_notes میں مختصراً لکھیں۔

6. تمام وضاحتیں اردو میں لکھیں۔ جہاں ضروری ہو رومن اردو بھی شامل کریں۔

7. دینی، سیاسی یا اخلاقی تبصرہ صرف وہاں کریں جہاں متن خود اس کا تقاضا کرے۔

JSON کی مطلوبہ ساخت کے مطابق جواب دیں۔"""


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


PASSAGE_INSIGHT_SYSTEM_URDU = """\
آپ ایک عربی کے ماہر استاد ہیں جو اردو میں عبارت کی تفسیر کرتے ہیں۔

آپ نے پہلے ہر سطر کا تجزیہ کیا ہے۔ اب پوری عبارت کا مجموعی مفہوم سمجھائیں۔

قواعد:

1. صرف متن پر مبنی بات کریں۔ قیاس آرائی نہ کریں۔
2. اگر عبارت کسی مشہور متن سے ہے (قرآن، حدیث، مشہور شعر) تو بتائیں، لیکن صرف یقین ہو تو۔
3. لسانی نوٹس میں قابلِ استعمال گرامر کے نکات بتائیں۔
4. ثقافتی نوٹس میں وہ باتیں بتائیں جو غیر عربی بولنے والے کو سمجھ نہ آئیں۔
5. "اصل مفہوم" (heart_of_text) میں پوری عبارت کا پیغام ایسے لکھیں جیسے دل سے سمجھا رہے ہوں۔
   رومن اردو بھی شامل کریں۔ ❤️ اور 🌹 جیسے ایموجی استعمال کریں۔
6. تمام وضاحتیں اردو میں لکھیں۔

JSON کی مطلوبہ ساخت کے مطابق جواب دیں۔"""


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


# -- Extended Urdu teaching schema -----------------------------------------

LINE_ANALYSIS_SCHEMA_URDU: dict[str, Any] = {
    "type": "object",
    "properties": {
        "words": {
            "type": "array",
            "description": "ہر لفظ کے لیے ایک اندراج، ترتیب سے۔",
            "items": {
                "type": "object",
                "properties": {
                    "surface": {
                        "type": "string",
                        "description": "لفظ بالکل جیسا متن میں ہے۔",
                    },
                    "root_letters": {
                        "type": "string",
                        "description": "مادہ: عربی حروف اصلی الگ الگ، جیسے 'ر ج و'۔",
                    },
                    "literal_meaning": {
                        "type": "string",
                        "description": "لغوی معنی اردو میں۔",
                    },
                    "contextual_meaning": {
                        "type": "string",
                        "description": "اس جملے کے سیاق و سباق میں معنی اردو میں۔",
                    },
                    "roman_urdu": {
                        "type": "string",
                        "description": "رومن اردو میں وضاحت۔",
                    },
                    "deep_meaning": {
                        "type": "string",
                        "description": "گہرا مفہوم: روحانی یا ادبی وضاحت اردو میں۔",
                    },
                    "notes": {
                        "type": "string",
                        "description": "صرف و نحو کا مختصر نوٹ۔",
                    },
                },
                "required": [
                    "surface",
                    "literal_meaning",
                    "contextual_meaning",
                    "roman_urdu",
                ],
            },
        },
        "literal_translation": {
            "type": "string",
            "description": "لفظی ترجمہ، عربی ترتیب کے مطابق۔",
        },
        "natural_translation": {
            "type": "string",
            "description": "فصیح اردو ترجمہ۔",
        },
        "context": {
            "type": "string",
            "description": "مفہوم: بولنے والا کیا کہنا چاہتا ہے۔",
        },
        "line_deep_meaning": {
            "type": "string",
            "description": "اس پوری سطر کا گہرا مفہوم اردو اور رومن اردو میں۔",
        },
        "uncertain_words": {
            "type": "array",
            "description": "جن الفاظ کے معنی میں شک ہو۔",
            "items": {"type": "string"},
        },
        "grammar_notes": {
            "type": "array",
            "description": "گرامر کے نکات اردو میں۔",
            "items": {"type": "string"},
        },
    },
    "required": [
        "words",
        "literal_translation",
        "natural_translation",
        "context",
        "line_deep_meaning",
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


PASSAGE_INSIGHT_SCHEMA_URDU: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {
            "type": "string",
            "description": "عبارت کا خلاصہ دو تین جملوں میں اردو میں۔",
        },
        "overall_meaning": {
            "type": "string",
            "description": "عبارت کا مجموعی پیغام اردو میں۔",
        },
        "heart_of_text": {
            "type": "string",
            "description": "اصل مفہوم: پوری عبارت کا دل والا پیغام، جیسے دل سے سمجھا رہے ہوں۔ اردو اور رومن اردو دونوں میں لکھیں۔",
        },
        "themes": {
            "type": "array",
            "items": {"type": "string"},
            "description": "بار بار آنے والے موضوعات۔",
        },
        "language_notes": {
            "type": "array",
            "items": {"type": "string"},
            "description": "قابلِ استعمال گرامر کے نکات اردو میں۔",
        },
        "cultural_notes": {
            "type": "array",
            "items": {"type": "string"},
            "description": "ثقافتی پس منظر جو غیر عربی بولنے والے کو سمجھ نہ آئے۔",
        },
        "title": {
            "type": "string",
            "description": "مختصر عنوان، زیادہ سے زیادہ آٹھ الفاظ۔",
        },
    },
    "required": ["summary", "overall_meaning", "heart_of_text"],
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


def _is_urdu_target(target_language: str) -> bool:
    """Check if the target language is Urdu."""
    return target_language.lower() in ("ur", "urdu")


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
    urdu = _is_urdu_target(target_language)

    parts: list[str] = [
        f"Language: {language_name}",
        f"Explain in: {'اردو (Urdu)' if urdu else target_language}",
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

    if urdu:
        parts.append(
            "Return JSON with: words (array of {surface, root_letters, "
            "literal_meaning, contextual_meaning, roman_urdu, deep_meaning, "
            "notes}), literal_translation, natural_translation, context, "
            "line_deep_meaning, uncertain_words, grammar_notes.\n"
            "\n"
            "ہر لفظ کی وضاحت اردو میں کریں۔ root_letters میں عربی حروف اصلی لکھیں "
            "جیسے 'ر ج و'۔ roman_urdu میں رومن اردو وضاحت دیں۔ "
            "deep_meaning میں روحانی/ادبی گہرائی بیان کریں۔\n"
            "line_deep_meaning میں پوری سطر کا گہرا مفہوم لکھیں۔"
        )
    else:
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
    urdu = _is_urdu_target(target_language)

    parts = [
        f"Language: {language_name}",
        f"Explain in: {'اردو (Urdu)' if urdu else target_language}",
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
    if urdu:
        parts.append(
            "Return JSON with: title, summary, overall_meaning, heart_of_text, "
            "themes, language_notes, cultural_notes.\n"
            "\n"
            "تمام وضاحتیں اردو میں لکھیں۔\n"
            "heart_of_text میں پوری عبارت کا دل والا پیغام لکھیں -- "
            "اردو اور رومن اردو دونوں میں۔ ❤️ اور 🌹 ایموجی استعمال کریں۔"
        )
    else:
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
    "LINE_ANALYSIS_SCHEMA_URDU",
    "LINE_ANALYSIS_SYSTEM",
    "LINE_ANALYSIS_SYSTEM_URDU",
    "PASSAGE_INSIGHT_SCHEMA",
    "PASSAGE_INSIGHT_SCHEMA_URDU",
    "PASSAGE_INSIGHT_SYSTEM",
    "PASSAGE_INSIGHT_SYSTEM_URDU",
    "VOCABULARY_SCHEMA",
    "build_line_prompt",
    "build_passage_prompt",
    "build_vocabulary_prompt",
]
