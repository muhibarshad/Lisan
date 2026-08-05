"""Arabic script, morphology and transliteration tests.

These encode the behaviour the product depends on. The two worked examples
from the project brief are treated as acceptance tests: if they regress, the
core promise of the tool is broken.
"""

from __future__ import annotations

import pytest

from lisan.domain.models import PartOfSpeech
from lisan.languages.arabic import ArabicProcessor
from lisan.providers.linguistics import arabic_lexicon as lex
from lisan.providers.linguistics.arabic_builtin import BuiltinArabicMorphology
from lisan.providers.linguistics.translit import ArabicTransliterator


@pytest.fixture
def proc() -> ArabicProcessor:
    return ArabicProcessor()


@pytest.fixture
def morph() -> BuiltinArabicMorphology:
    return BuiltinArabicMorphology()


@pytest.fixture
def translit() -> ArabicTransliterator:
    return ArabicTransliterator()


# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------


class TestNormalization:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("الْكِتَابُ", "الكتاب"),  # strips tashkeel
            ("أحمد", "احمد"),  # hamza forms fold to bare alif
            ("إبراهيم", "ابراهيم"),
            ("آمن", "امن"),
            ("مدرسة", "مدرسه"),  # ta marbuta -> ha
            ("على", "علي"),  # alif maqsura -> ya
            ("مـــحـــمـــد", "محمد"),  # tatweel removed
            ("١٢٣", "123"),  # Arabic-Indic digits
            ("زائد", "زايد"),  # hamza-on-ya folds to plain ya
            ("مؤمن", "مومن"),  # hamza-on-waw folds to plain waw
            ("  فراغ   زائد  ", "فراغ زايد"),  # whitespace collapsed
        ],
    )
    def test_normalize(self, proc: ArabicProcessor, raw: str, expected: str) -> None:
        assert proc.normalize(raw) == expected

    def test_normalize_is_idempotent(self, proc: ArabicProcessor) -> None:
        once = proc.normalize("الْمَدْرَسَةِ")
        assert proc.normalize(once) == once

    def test_light_normalization_keeps_diacritics(self, proc: ArabicProcessor) -> None:
        """The learner-facing form must retain tashkeel."""
        assert proc.normalize_light("الْكِتَابُ") == "الْكِتَابُ"

    def test_original_text_is_never_mutated(self, proc: ArabicProcessor) -> None:
        original = "وَقُل رَّبِّ زِدْنِي عِلْمًا"
        proc.normalize(original)
        assert original == "وَقُل رَّبِّ زِدْنِي عِلْمًا"

    def test_tashkeel_detection(self, proc: ArabicProcessor) -> None:
        assert proc.has_tashkeel("كِتَاب")
        assert not proc.has_tashkeel("كتاب")

    def test_tashkeel_ratio(self, proc: ArabicProcessor) -> None:
        assert proc.tashkeel_ratio("كتاب") == 0.0
        assert proc.tashkeel_ratio("كِتَاب") > 0.0
        assert proc.tashkeel_ratio("") == 0.0

    def test_arabic_ratio_mixed_script(self, proc: ArabicProcessor) -> None:
        assert proc.arabic_ratio("كتاب") == 1.0
        assert proc.arabic_ratio("book") == 0.0
        assert 0.0 < proc.arabic_ratio("كتاب book") < 1.0
        assert proc.arabic_ratio("123 !!") == 0.0


# --------------------------------------------------------------------------
# Tokenisation and segmentation
# --------------------------------------------------------------------------


class TestTokenization:
    def test_tokenize_preserves_diacritics(self, proc: ArabicProcessor) -> None:
        assert proc.tokenize("وَقُل رَّبِّ زِدْنِي عِلْمًا") == [
            "وَقُل",
            "رَّبِّ",
            "زِدْنِي",
            "عِلْمًا",
        ]

    def test_tokenize_mixed_arabic_english(self, proc: ArabicProcessor) -> None:
        assert proc.tokenize("هذا book جميل") == ["هذا", "book", "جميل"]

    def test_tokenize_drops_punctuation(self, proc: ArabicProcessor) -> None:
        assert proc.tokenize("مرحبا، كيف حالك؟") == ["مرحبا", "كيف", "حالك"]

    def test_tokenize_empty(self, proc: ArabicProcessor) -> None:
        assert proc.tokenize("") == []
        assert proc.tokenize("؟؟؟ ،،،") == []

    def test_split_sentences_arabic_punctuation(self, proc: ArabicProcessor) -> None:
        assert proc.split_sentences("ذهب الطالب. جاء المعلم؟ نعم!") == [
            "ذهب الطالب.",
            "جاء المعلم؟",
            "نعم!",
        ]

    def test_split_clauses_on_arabic_comma(self, proc: ArabicProcessor) -> None:
        assert proc.split_clauses("ذهب الطالب، ثم عاد") == ["ذهب الطالب", "ثم عاد"]


class TestCliticSegmentation:
    """Clitic splitting must be right or absent -- never wrong.

    A bad split produces a nonsense gloss, which actively misteaches.
    """

    def test_splits_with_lexicon_support(self, proc: ArabicProcessor, morph) -> None:
        pro, stem, enc = proc.segment_clitics("وَقُل", known=morph._attested)
        assert pro == ["و"]
        assert proc.normalize(stem) == "قل"
        assert enc == []

    def test_object_pronoun_suffix(self, proc: ArabicProcessor, morph) -> None:
        _pro, stem, enc = proc.segment_clitics("زِدْنِي", known=morph._attested)
        assert enc == ["ني"], "ني must be preferred over the shorter ي"
        assert proc.normalize(stem) == "زد"

    @pytest.mark.parametrize("word", ["كتاب", "وزن", "بيت", "مدرسة", "كريم", "الله"])
    def test_does_not_oversplit_real_words(
        self, proc: ArabicProcessor, morph, word: str
    ) -> None:
        pro, _stem, enc = proc.segment_clitics(word, known=morph._attested)
        assert (pro, enc) == ([], []), f"{word} must not be split"

    def test_protected_word_survives_proclitic_removal(
        self, proc: ArabicProcessor, morph
    ) -> None:
        """والله is و + الله; the divine name must not lose its final ha."""
        pro, stem, enc = proc.segment_clitics("والله", known=morph._attested)
        assert pro == ["و"]
        assert stem == "الله"
        assert enc == []

    def test_possessive_not_read_as_preposition(
        self, proc: ArabicProcessor, morph
    ) -> None:
        """بَيْتُهُ is "his house", not بِـ + يته."""
        pro, _stem, enc = proc.segment_clitics("بَيْتُهُ", known=morph._attested)
        assert pro == []
        assert enc == ["ه"]

    def test_combined_affixes(self, proc: ArabicProcessor, morph) -> None:
        pro, stem, enc = proc.segment_clitics("وبيتنا", known=morph._attested)
        assert (pro, stem, enc) == (["و"], "بيت", ["نا"])

    def test_article_with_preposition(self, proc: ArabicProcessor, morph) -> None:
        pro, stem, _ = proc.segment_clitics("بالعلم", known=morph._attested)
        assert pro == ["بال"]
        assert stem == "علم"

    def test_short_words_untouched(self, proc: ArabicProcessor, morph) -> None:
        for word in ("في", "من", "لا", "ما"):
            assert proc.segment_clitics(word, known=morph._attested) == ([], word, [])

    def test_without_lexicon_is_conservative(self, proc: ArabicProcessor) -> None:
        """With no lexicon, short stems are left alone rather than guessed."""
        pro, _, _ = proc.segment_clitics("وَقُل")
        assert pro == []


# --------------------------------------------------------------------------
# Morphology
# --------------------------------------------------------------------------


class TestMorphology:
    def test_lexicon_keys_are_normalized(self, proc: ArabicProcessor) -> None:
        """Guards against lookups that can never match.

        A key not in normalised form is silently unreachable, so this
        invariant is enforced rather than assumed.
        """
        keys = [*lex.LEXICON, *lex.NUMERALS, *lex.ROOTS, *lex.HOMOGRAPHS]
        unreachable = [k for k in keys if proc.normalize(k) != k]
        assert unreachable == [], f"non-normalised lexicon keys: {unreachable}"

    def test_no_duplicate_keys_in_any_table(self) -> None:
        """A repeated dict literal key silently discards the earlier entry.

        Python accepts it without complaint, so the loss is invisible at
        runtime and only the source can reveal it.
        """
        import ast
        from pathlib import Path

        source = Path(lex.__file__).read_text(encoding="utf-8")
        duplicates: dict[str, set[str]] = {}
        for node in ast.parse(source).body:
            if isinstance(node, ast.AnnAssign):
                target = node.target
            elif isinstance(node, ast.Assign):
                target = node.targets[0]
            else:
                continue
            if not isinstance(target, ast.Name) or not isinstance(node.value, ast.Dict):
                continue
            keys = [k.value for k in node.value.keys if isinstance(k, ast.Constant)]
            repeated = {k for k in keys if keys.count(k) > 1}
            if repeated:
                duplicates[target.id] = repeated

        assert duplicates == {}, f"duplicate keys: {duplicates}"

    def test_homographs_do_not_shadow_lexicon_entries(self) -> None:
        """HOMOGRAPHS wins in lookup_all, so an overlap makes LEXICON dead.

        Worse, the two can disagree: the LEXICON entry looks authoritative
        while never actually being consulted.
        """
        overlap = set(lex.HOMOGRAPHS) & set(lex.LEXICON)
        assert overlap == set(), f"unreachable LEXICON entries: {sorted(overlap)}"

    def test_ambiguous_word_keeps_its_rival_readings(
        self, morph: BuiltinArabicMorphology
    ) -> None:
        """Bare علم is genuinely ambiguous and must be presented as such."""
        result = morph.analyze_word("علم")
        assert result.alternatives
        assert result.confidence is not None and result.confidence <= 0.6

    def test_tanween_resolves_that_ambiguity(
        self, morph: BuiltinArabicMorphology
    ) -> None:
        """عِلْمًا carries nominal inflection, so the noun reading is settled."""
        result = morph.analyze_word("عِلْمًا")
        assert result.gloss == "knowledge"
        assert result.alternatives == []

    def test_known_word(self, morph: BuiltinArabicMorphology) -> None:
        result = morph.analyze_word("كِتَاب")
        assert result.gloss == "book"
        assert result.part_of_speech is PartOfSpeech.NOUN
        assert result.root == "ك ت ب"

    def test_definite_article_in_gloss(self, morph: BuiltinArabicMorphology) -> None:
        result = morph.analyze_word("الْمَدْرَسَةِ")
        assert result.gloss == "the school"
        assert result.root == "د ر س"

    def test_tanween_stripped_for_lookup(self, morph: BuiltinArabicMorphology) -> None:
        result = morph.analyze_word("عِلْمًا")
        assert result.gloss == "knowledge"
        assert "tanwīn" in (result.morphology or "")

    def test_tanween_prefers_nominal_reading(
        self, morph: BuiltinArabicMorphology
    ) -> None:
        """Tanwin is nominal inflection, so علما is the noun, not the verb."""
        result = morph.analyze_word("عِلْمًا")
        assert result.part_of_speech is PartOfSpeech.NOUN

    def test_homograph_records_alternatives(
        self, morph: BuiltinArabicMorphology
    ) -> None:
        """Ambiguity is surfaced, never silently resolved."""
        result = morph.analyze_word("علم")
        assert result.alternatives, "homograph must expose rival readings"
        assert result.confidence is not None and result.confidence <= 0.6

    def test_unknown_word_invents_nothing(
        self, morph: BuiltinArabicMorphology
    ) -> None:
        """The critical hallucination guard: no gloss unless it is known."""
        result = morph.analyze_word("زقنبوت")
        assert result.gloss is None
        assert result.root is None

    def test_non_arabic_passes_through(self, morph: BuiltinArabicMorphology) -> None:
        result = morph.analyze_word("hello")
        assert result.surface == "hello"
        assert result.gloss is None

    def test_digits(self, morph: BuiltinArabicMorphology) -> None:
        assert morph.analyze_word("42").part_of_speech is PartOfSpeech.NUM

    def test_unvocalized_lowers_confidence(
        self, morph: BuiltinArabicMorphology
    ) -> None:
        vocalized = morph.analyze_word("كِتَاب")
        bare = morph.analyze_word("كتاب")
        assert bare.features["vocalized"] is False
        assert vocalized.features["vocalized"] is True
        assert (bare.confidence or 0) <= (vocalized.confidence or 0)

    def test_batch_preserves_order_and_length(
        self, morph: BuiltinArabicMorphology
    ) -> None:
        words = ["كتاب", "hello", "مدرسة"]
        results = morph.analyze(words, "ar")
        assert [r.surface for r in results] == words

    def test_empty_and_whitespace(self, morph: BuiltinArabicMorphology) -> None:
        assert morph.analyze_word("   ").gloss is None

    def test_is_available(self, morph: BuiltinArabicMorphology) -> None:
        ok, reason = morph.is_available()
        assert ok and reason is None


# --------------------------------------------------------------------------
# Transliteration
# --------------------------------------------------------------------------


class TestTransliteration:
    @pytest.mark.parametrize(
        ("arabic", "expected"),
        [
            ("رَّبِّ", "rabbi"),
            ("زِدْنِي", "zidnī"),
            ("عِلْمًا", "ʿilman"),
            ("ذَهَبَ", "ḏahaba"),
            ("إِلَى", "ʾilā"),
            ("بِسْمِ", "bismi"),
            ("كِتَاب", "kitāb"),
            ("مُسْلِم", "muslim"),
            ("يَوْم", "yawm"),  # diphthong
            ("بَيْت", "bayt"),  # diphthong
            ("مَكْتُوب", "maktūb"),  # long u
            ("قَمَر", "qamar"),
        ],
    )
    def test_din31635(
        self, translit: ArabicTransliterator, arabic: str, expected: str
    ) -> None:
        assert translit.transliterate(arabic) == expected

    @pytest.mark.parametrize(
        ("arabic", "expected"),
        [
            ("الْكِتَابُ", "al-kitābu"),  # moon letter keeps the lam
            ("الطَّالِبُ", "aṭ-ṭālibu"),  # sun letter assimilates
            ("الشَّمْس", "aš-šams"),
            ("الرَّحِيمِ", "ar-raḥīmi"),
        ],
    )
    def test_definite_article_assimilation(
        self, translit: ArabicTransliterator, arabic: str, expected: str
    ) -> None:
        assert translit.transliterate(arabic) == expected

    def test_ta_marbuta_pausal_vs_construct(
        self, translit: ArabicTransliterator
    ) -> None:
        assert translit.transliterate("مَدْرَسَة") == "madrasa"
        assert translit.transliterate("الْمَدْرَسَةِ") == "al-madrasati"

    def test_irregular_divine_name(self, translit: ArabicTransliterator) -> None:
        """الله has an unwritten dagger alif no rule can recover."""
        assert translit.transliterate("اللَّهِ") == "allāh"

    def test_non_arabic_passes_through(self, translit: ArabicTransliterator) -> None:
        assert translit.transliterate("hello") == "hello"

    def test_empty(self, translit: ArabicTransliterator) -> None:
        assert translit.transliterate("") == ""

    def test_buckwalter_roundtrip_is_reversible(self) -> None:
        bw = ArabicTransliterator(scheme="buckwalter")
        assert bw.transliterate("كتاب") == "ktAb"

    def test_segmented_particle_is_separate_word(
        self, translit: ArabicTransliterator
    ) -> None:
        """Scholarly convention writes proclitics separately: wa qul."""
        assert translit.transliterate_segments(["و"], "قُل", []) == "wa qul"

    def test_segmented_suffix_stays_attached(
        self, translit: ArabicTransliterator
    ) -> None:
        assert translit.transliterate_segments([], "زِدْ", ["نِي"]) == "zidnī"


# --------------------------------------------------------------------------
# Acceptance: the worked examples from the project brief
# --------------------------------------------------------------------------


class TestBriefExamples:
    """End-to-end checks on the two examples the tool is specified against."""

    def test_wa_qul_rabbi_zidni_ilman(
        self,
        proc: ArabicProcessor,
        morph: BuiltinArabicMorphology,
        translit: ArabicTransliterator,
    ) -> None:
        expected = {
            "وَقُل": ("wa qul", "and say!"),
            "رَّبِّ": ("rabbi", "lord/master"),
            "زِدْنِي": ("zidnī", "increase! (me)"),
            "عِلْمًا": ("ʿilman", "knowledge"),
        }
        tokens = proc.tokenize("وَقُل رَّبِّ زِدْنِي عِلْمًا")
        assert len(tokens) == 4

        for token in tokens:
            pro, stem, enc = proc.segment_clitics(token, known=morph._attested)
            romanised = translit.transliterate_segments(pro, stem, enc)
            analysis = morph.analyze_word(token)
            want_translit, want_gloss = expected[token]
            assert romanised == want_translit, f"{token}: {romanised}"
            assert analysis.gloss == want_gloss, f"{token}: {analysis.gloss}"

    def test_dhahaba_al_talib(
        self, proc: ArabicProcessor, morph: BuiltinArabicMorphology
    ) -> None:
        expected = ["went", "the student", "to/towards", "the school"]
        tokens = proc.tokenize("ذَهَبَ الطَّالِبُ إِلَى الْمَدْرَسَةِ")
        assert [morph.analyze_word(t).gloss for t in tokens] == expected
