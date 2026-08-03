"""A small, hand-curated Arabic lexicon.

This is deliberately *not* a full dictionary. It covers the closed-class words
(particles, pronouns, prepositions) plus high-frequency vocabulary, which is
exactly the set where an LLM gloss is both unnecessary and most likely to be
subtly wrong in context.

Everything here is treated as DETERMINISTIC evidence, so entries must be
correct and uncontroversial. Open-class vocabulary is left to the LLM, which
is marked as MODEL evidence and flagged accordingly.

Keys are undiacritised, normalised forms (see ``ArabicProcessor.normalize``).

Licensing: written for this project from standard reference grammars. No
copied database, so it carries the project's own permissive licence.
"""

from __future__ import annotations

from lisan.domain.models import PartOfSpeech as P

#: form -> (gloss, part of speech, morphology description)
LEXICON: dict[str, tuple[str, P, str]] = {
    # -- pronouns ---------------------------------------------------------
    "انا": ("I", P.PRON, "1st person singular independent pronoun"),
    "نحن": ("we", P.PRON, "1st person plural independent pronoun"),
    "انت": ("you", P.PRON, "2nd person singular independent pronoun"),
    "انتم": ("you (pl.)", P.PRON, "2nd person masculine plural pronoun"),
    "هو": ("he/it", P.PRON, "3rd person masculine singular pronoun"),
    "هي": ("she/it", P.PRON, "3rd person feminine singular pronoun"),
    "هم": ("they (m.)", P.PRON, "3rd person masculine plural pronoun"),
    "هن": ("they (f.)", P.PRON, "3rd person feminine plural pronoun"),
    "هذا": ("this (m.)", P.PRON, "masculine singular demonstrative"),
    "هذه": ("this (f.)", P.PRON, "feminine singular demonstrative"),
    "ذلك": ("that (m.)", P.PRON, "masculine singular far demonstrative"),
    "تلك": ("that (f.)", P.PRON, "feminine singular far demonstrative"),
    "هولاء": ("these", P.PRON, "plural demonstrative"),
    "الذي": ("who/which (m.)", P.PRON, "masculine singular relative pronoun"),
    "التي": ("who/which (f.)", P.PRON, "feminine singular relative pronoun"),
    "الذين": ("those who", P.PRON, "masculine plural relative pronoun"),
    # -- prepositions -----------------------------------------------------
    "في": ("in", P.ADP, "preposition"),
    "من": ("from/of", P.ADP, "preposition"),
    "الي": ("to/towards", P.ADP, "preposition"),
    "علي": ("on/upon", P.ADP, "preposition"),
    "عن": ("about/from", P.ADP, "preposition"),
    "مع": ("with", P.ADP, "preposition"),
    "عند": ("at/with", P.ADP, "preposition of place/possession"),
    "بين": ("between", P.ADP, "preposition"),
    "بعد": ("after", P.ADP, "preposition of time"),
    "قبل": ("before", P.ADP, "preposition of time"),
    "تحت": ("under", P.ADP, "preposition of place"),
    "فوق": ("above", P.ADP, "preposition of place"),
    "حتي": ("until/even", P.ADP, "preposition/particle"),
    "دون": ("without/below", P.ADP, "preposition"),
    "خلال": ("during/through", P.ADP, "preposition"),
    # -- conjunctions -----------------------------------------------------
    "و": ("and", P.CONJ, "coordinating conjunction (proclitic)"),
    "ف": ("so/then", P.CONJ, "sequential conjunction (proclitic)"),
    "ثم": ("then", P.CONJ, "coordinating conjunction"),
    "او": ("or", P.CONJ, "coordinating conjunction"),
    "ام": ("or (in questions)", P.CONJ, "interrogative conjunction"),
    "لكن": ("but", P.CONJ, "adversative conjunction"),
    "بل": ("rather/but", P.CONJ, "corrective conjunction"),
    "ان": ("that", P.CONJ, "subordinating conjunction"),
    "لان": ("because", P.CONJ, "causal conjunction"),
    "اذا": ("if/when", P.CONJ, "conditional particle"),
    "لو": ("if (hypothetical)", P.CONJ, "counterfactual conditional particle"),
    "كي": ("in order to", P.CONJ, "purposive particle"),
    # -- negation and other particles -------------------------------------
    "لا": ("no/not", P.PART, "negation particle"),
    "ما": ("not / what", P.PART, "negation particle or interrogative"),
    "لم": ("did not", P.PART, "jussive negation particle (past meaning)"),
    "لن": ("will not", P.PART, "subjunctive negation particle (future)"),
    "ليس": ("is not", P.VERB, "defective verb of negation"),
    "قد": ("indeed / may", P.PART, "verbal particle: certainty or possibility"),
    "سوف": ("will", P.PART, "future particle"),
    "هل": ("(question)", P.PART, "yes/no interrogative particle"),
    "يا": ("O", P.PART, "vocative particle"),
    "ان_ت": ("indeed", P.PART, "emphatic particle"),
    "كل": ("every/all", P.NOUN, "quantifier"),
    "بعض": ("some", P.NOUN, "quantifier"),
    "غير": ("other than/non-", P.NOUN, "exceptive noun"),
    "الا": ("except", P.PART, "exceptive particle"),
    "ايضا": ("also", P.ADV, "adverb"),
    "فقط": ("only", P.ADV, "adverb"),
    "جدا": ("very", P.ADV, "intensifying adverb"),
    "الان": ("now", P.ADV, "temporal adverb"),
    "هنا": ("here", P.ADV, "locative adverb"),
    "هناك": ("there", P.ADV, "locative adverb"),
    "نعم": ("yes", P.PART, "affirmative particle"),
    "كيف": ("how", P.ADV, "interrogative adverb"),
    "متي": ("when", P.ADV, "interrogative adverb"),
    "اين": ("where", P.ADV, "interrogative adverb"),
    "لماذا": ("why", P.ADV, "interrogative adverb"),
    "ماذا": ("what", P.PRON, "interrogative pronoun"),
    # -- very high-frequency nouns ---------------------------------------
    "الله": ("God (Allah)", P.PROPN, "proper noun, the divine name"),
    "رب": ("lord/master", P.NOUN, "masculine singular noun"),
    "يوم": ("day", P.NOUN, "masculine singular noun"),
    "ليل": ("night", P.NOUN, "masculine collective noun"),
    "سنه": ("year", P.NOUN, "feminine singular noun"),
    "دنيا": ("world/this life", P.NOUN, "feminine noun"),
    "اخره": ("hereafter", P.NOUN, "feminine noun"),
    "قلب": ("heart", P.NOUN, "masculine singular noun"),
    "عين": ("eye/spring", P.NOUN, "feminine singular noun"),
    "يد": ("hand", P.NOUN, "feminine singular noun"),
    "نفس": ("self/soul", P.NOUN, "feminine singular noun"),
    "روح": ("spirit/soul", P.NOUN, "feminine singular noun"),
    "علم": ("knowledge", P.NOUN, "masculine verbal noun (maṣdar)"),
    "عمل": ("work/deed", P.NOUN, "masculine verbal noun"),
    "امر": ("matter/command", P.NOUN, "masculine singular noun"),
    "كتاب": ("book", P.NOUN, "masculine singular noun"),
    "بيت": ("house", P.NOUN, "masculine singular noun"),
    "طريق": ("road/way", P.NOUN, "masculine singular noun"),
    "حب": ("love", P.NOUN, "masculine verbal noun"),
    "خير": ("good/better", P.NOUN, "masculine noun / elative"),
    "حق": ("truth/right", P.NOUN, "masculine singular noun"),
    "نور": ("light", P.NOUN, "masculine singular noun"),
    "وقت": ("time", P.NOUN, "masculine singular noun"),
    "شيء": ("thing", P.NOUN, "masculine singular noun"),
    "انسان": ("human being", P.NOUN, "masculine singular noun"),
    "رجل": ("man", P.NOUN, "masculine singular noun"),
    "امراه": ("woman", P.NOUN, "feminine singular noun"),
    "ولد": ("boy/child", P.NOUN, "masculine singular noun"),
    "طالب": ("student", P.NOUN, "masculine active participle used as noun"),
    "مدرسه": ("school", P.NOUN, "feminine noun of place"),
    "مدينه": ("city", P.NOUN, "feminine singular noun"),
    "كلمه": ("word", P.NOUN, "feminine singular noun"),
    "صوت": ("voice/sound", P.NOUN, "masculine singular noun"),
    "عمر": ("lifetime/age", P.NOUN, "masculine singular noun"),
    "صبر": ("patience", P.NOUN, "masculine verbal noun"),
    "شكر": ("gratitude", P.NOUN, "masculine verbal noun"),
    "رحمه": ("mercy", P.NOUN, "feminine verbal noun"),
    "سلام": ("peace", P.NOUN, "masculine verbal noun"),
    "حياه": ("life", P.NOUN, "feminine noun"),
    "موت": ("death", P.NOUN, "masculine verbal noun"),
    # -- very high-frequency verbs ---------------------------------------
    "كان": ("was/were", P.VERB, "perfect verb, 3rd masc. sing., hollow root"),
    "قال": ("said", P.VERB, "perfect verb, 3rd masc. sing., hollow root"),
    "قل": ("say!", P.VERB, "imperative verb, 2nd masc. sing."),
    "يقول": ("says", P.VERB, "imperfect verb, 3rd masc. sing."),
    "ذهب": ("went", P.VERB, "perfect verb, 3rd masc. sing., form I"),
    "جاء": ("came", P.VERB, "perfect verb, 3rd masc. sing., hollow root"),
    "راي": ("saw", P.VERB, "perfect verb, 3rd masc. sing."),
    "علم": ("knew", P.VERB, "perfect verb, 3rd masc. sing., form I"),
    "عرف": ("knew/recognised", P.VERB, "perfect verb, 3rd masc. sing."),
    "زد": ("increase!", P.VERB, "imperative verb, 2nd masc. sing., form I"),
    "زاد": ("increased", P.VERB, "perfect verb, 3rd masc. sing., hollow root"),
    "احب": ("loved", P.VERB, "perfect verb, form IV"),
    "اراد": ("wanted", P.VERB, "perfect verb, form IV, hollow"),
    "استطاع": ("was able to", P.VERB, "perfect verb, form X"),
    "فعل": ("did", P.VERB, "perfect verb, 3rd masc. sing., form I"),
    "صار": ("became", P.VERB, "perfect verb, hollow root"),
    "بقي": ("remained", P.VERB, "perfect verb, defective root"),
    "وجد": ("found", P.VERB, "perfect verb, assimilated root"),
    "اخذ": ("took", P.VERB, "perfect verb, 3rd masc. sing."),
    "جعل": ("made/rendered", P.VERB, "perfect verb, 3rd masc. sing."),
    # -- adjectives -------------------------------------------------------
    "كبير": ("big/great", P.ADJ, "masculine singular adjective"),
    "صغير": ("small", P.ADJ, "masculine singular adjective"),
    "جميل": ("beautiful", P.ADJ, "masculine singular adjective"),
    "جديد": ("new", P.ADJ, "masculine singular adjective"),
    "قديم": ("old", P.ADJ, "masculine singular adjective"),
    "طويل": ("long/tall", P.ADJ, "masculine singular adjective"),
    "قصير": ("short", P.ADJ, "masculine singular adjective"),
    "سعيد": ("happy", P.ADJ, "masculine singular adjective"),
    "حزين": ("sad", P.ADJ, "masculine singular adjective"),
    "كثير": ("many/much", P.ADJ, "masculine singular adjective"),
    "قليل": ("few/little", P.ADJ, "masculine singular adjective"),
    "عظيم": ("great/mighty", P.ADJ, "masculine singular adjective"),
    "كريم": ("generous/noble", P.ADJ, "masculine singular adjective"),
    "رحيم": ("merciful", P.ADJ, "masculine singular adjective, intensive pattern"),
}

#: Numbers, split out because they follow their own agreement rules.
NUMERALS: dict[str, str] = {
    "واحد": "one",
    "اثنان": "two",
    "ثلاثه": "three",
    "اربعه": "four",
    "خمسه": "five",
    "سته": "six",
    "سبعه": "seven",
    "ثمانيه": "eight",
    "تسعه": "nine",
    "عشره": "ten",
    "مايه": "hundred",
    "الف": "thousand",
}

#: Roots for entries where the triliteral root is unambiguous and useful.
#: Only included where confident -- a wrong root actively misleads a learner.
ROOTS: dict[str, str] = {
    "كتاب": "ك ت ب",
    "مدرسه": "د ر س",
    "طالب": "ط ل ب",
    "علم": "ع ل م",
    "عمل": "ع م ل",
    "قال": "ق و ل",
    "قل": "ق و ل",
    "يقول": "ق و ل",
    "كان": "ك و ن",
    "ذهب": "ذ ه ب",
    "زد": "ز ي د",
    "زاد": "ز ي د",
    "رب": "ر ب ب",
    "رحمه": "ر ح م",
    "رحيم": "ر ح م",
    "سلام": "س ل م",
    "كريم": "ك ر م",
    "عظيم": "ع ظ م",
    "نور": "ن و ر",
    "حياه": "ح ي ي",
    "موت": "م و ت",
    "صبر": "ص ب ر",
    "شكر": "ش ك ر",
    "كبير": "ك ب ر",
    "جميل": "ج م ل",
    "حب": "ح ب ب",
    "قلب": "ق ل ب",
    "نفس": "ن ف س",
    "امر": "ا م ر",
    "خير": "خ ي ر",
    "حق": "ح ق ق",
    "فعل": "ف ع ل",
    "وجد": "و ج د",
    "جعل": "ج ع ل",
    "اخذ": "ا خ ذ",
    "عرف": "ع ر ف",
    "بيت": "ب ي ت",
    "يوم": "ي و م",
}


#: Genuine homographs: undiacritised forms with more than one common reading.
#: Arabic is full of these, and picking one silently is exactly the kind of
#: confident-but-wrong behaviour this project exists to avoid. Entries here
#: are returned with their rivals attached so the analyzer can mark the word
#: AMBIGUOUS and show the alternatives.
#:
#: Order matters: the first entry is the default when nothing disambiguates.
HOMOGRAPHS: dict[str, tuple[tuple[str, P, str], ...]] = {
    "علم": (
        ("knowledge", P.NOUN, "masculine verbal noun (maṣdar)"),
        ("knew/taught", P.VERB, "perfect verb, 3rd masc. sing."),
        ("flag/banner", P.NOUN, "masculine singular noun"),
    ),
    "عمل": (
        ("work/deed", P.NOUN, "masculine verbal noun"),
        ("did/worked", P.VERB, "perfect verb, 3rd masc. sing."),
    ),
    "حب": (
        ("love", P.NOUN, "masculine verbal noun"),
        ("seed/grain", P.NOUN, "masculine collective noun"),
    ),
    "من": (
        ("from/of", P.ADP, "preposition"),
        ("who", P.PRON, "interrogative or relative pronoun"),
    ),
    "ما": (
        ("not", P.PART, "negation particle"),
        ("what", P.PRON, "interrogative or relative pronoun"),
    ),
    "امر": (
        ("matter/affair", P.NOUN, "masculine singular noun"),
        ("ordered/commanded", P.VERB, "perfect verb, 3rd masc. sing."),
    ),
    "قال": (
        ("said", P.VERB, "perfect verb, 3rd masc. sing., hollow root"),
        ("saying", P.NOUN, "verbal noun"),
    ),
    "نفس": (
        ("self/soul", P.NOUN, "feminine singular noun"),
        ("same/very", P.NOUN, "used appositively for emphasis"),
    ),
    "خير": (
        ("good/goodness", P.NOUN, "masculine noun"),
        ("better/best", P.ADJ, "elative (comparative/superlative)"),
    ),
}


def lookup(
    normalized: str, prefer: P | None = None
) -> tuple[str, P, str] | None:
    """Look up a normalised form, returning the best single reading.

    :param prefer: When the form is a homograph, bias towards this part of
        speech. Callers use it to apply syntactic evidence -- for example,
        tanwīn fatḥ is nominal morphology, so a noun reading is preferred.
    :returns: ``(gloss, part_of_speech, morphology)`` or ``None`` if unknown.
    """
    readings = lookup_all(normalized)
    if not readings:
        return None
    if prefer is not None:
        for reading in readings:
            if reading[1] is prefer:
                return reading
    return readings[0]


def lookup_all(normalized: str) -> tuple[tuple[str, P, str], ...]:
    """Every attested reading of a form, best-first.

    Returns an empty tuple for unknown words.
    """
    homograph = HOMOGRAPHS.get(normalized)
    if homograph is not None:
        return homograph
    entry = LEXICON.get(normalized)
    if entry is not None:
        return (entry,)
    numeral = NUMERALS.get(normalized)
    if numeral is not None:
        return ((numeral, P.NUM, "cardinal numeral"),)
    return ()


def is_attested(normalized: str) -> bool:
    """Whether any reading exists for this form."""
    return bool(lookup_all(normalized))


def root_for(normalized: str) -> str | None:
    return ROOTS.get(normalized)


__all__ = [
    "HOMOGRAPHS",
    "LEXICON",
    "NUMERALS",
    "ROOTS",
    "is_attested",
    "lookup",
    "lookup_all",
    "root_for",
]
