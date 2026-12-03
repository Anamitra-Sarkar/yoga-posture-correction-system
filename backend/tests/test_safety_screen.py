"""Stage-3 safety screen (correction.py): English list, plus Hindi and Bengali lists reviewed by the team's native speaker and shipped
(docs/SAFETY_SCREEN_HI_BN_REVIEW.md); the later additions marked in correction.py (transliterations, "strain") are not yet reviewed.
Also proves that EVERY reviewed template, default cue and escalation sentence passes the screen -- otherwise a paraphrase that merely
repeated the template would be rejected and the fallback would be doing needless work."""
import pytest

from app.services import correction as c


def test_english_behaviour_is_unchanged():
    for bad in ("Push deeper into the pose.", "Do not force it, it may hurt.", "You will feel pain.", "Stretch more.", "Reach further."):
        assert c.violates_safety_screen(bad, "en")
    for ok in ("Bend your left knee more to bring it directly over your ankle.", "Pose alignment correct. Keep breathing steadily."):
        assert not c.violates_safety_screen(ok, "en")


@pytest.mark.parametrize("word", c.FORBIDDEN_HI)
def test_every_hindi_word_is_caught_inside_a_sentence(word):
    assert c.violates_safety_screen(f"अपने घुटने को सीधा रखें, {word} न करें।", "hi")


@pytest.mark.parametrize("word", c.FORBIDDEN_BN)
def test_every_bengali_word_is_caught_inside_a_sentence(word):
    assert c.violates_safety_screen(f"আপনার হাঁটু সোজা রাখুন, {word} করবেন না।", "bn")


def test_hindi_nukta_spellings_are_treated_alike():
    assert c.violates_safety_screen("ज़ोर लगाएँ", "hi") and c.violates_safety_screen("जोर लगाएँ", "hi")


def test_english_word_inside_a_hindi_or_bengali_answer_is_still_caught():
    assert c.violates_safety_screen("घुटने को push करें", "hi") and c.violates_safety_screen("হাঁটু force করুন", "bn")


def test_zero_width_characters_cannot_hide_a_forbidden_word():
    assert c.violates_safety_screen("ব্য\u200dথা হলে থামুন", "bn")      # ZWJ inside the Bengali pain word
    assert c.violates_safety_screen("दर्\u200cद हो तो रुकें", "hi")       # ZWNJ inside the Hindi pain word
    assert c.violates_safety_screen("\ufeffPu\u200bsh into it", "en")   # BOM and ZWSP around an English word


def test_zero_width_characters_alone_do_not_trigger_the_screen():
    for lang, text in c.DEFAULT_CORRECTIONS.items():
        assert not c.violates_safety_screen(text.replace(" ", " \u200c", 1) + "\u200d", lang)


def test_transliterated_and_added_words_are_caught():
    for text in ("घुटने को पुश करें", "पैरों को स्ट्रेच करें", "कमर पर फोर्स न डालें"):
        assert c.violates_safety_screen(text, "hi")
    for text in ("হাঁটু পুশ করুন", "পা স্ট্রেচ করুন", "পেইন হলে থামুন"):
        assert c.violates_safety_screen(text, "bn")
    assert c.violates_safety_screen("Strain a little harder.", "en")


def _all_reviewed_sentences():
    for pose, joints in c.BIOMECHANICAL_TEMPLATES.items():
        for joint, kinds in joints.items():
            for kind, langs in kinds.items():
                for lang, text in langs.items():
                    yield f"template:{pose}/{joint}/{kind}/{lang}", lang, text
    for lang, text in c.DEFAULT_CORRECTIONS.items():
        yield f"default:{lang}", lang, text
    for tier, langs in c._ESCALATION.items():
        for lang, text in langs.items():
            yield f"escalation:{tier}/{lang}", lang, text.format(base="", deg=24)


def test_every_reviewed_sentence_passes_the_screen():
    bad = [(k, t) for k, lang, t in _all_reviewed_sentences() if c.violates_safety_screen(t, lang)]
    assert not bad, bad
