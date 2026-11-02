import pytest

from feedback_analytics.processing.text_checks import (
    check_text,
    has_usable_text,
    strip_markup,
)

LONG_TEXT = "this sentence has well over twenty letters"


def detects(language, confidence=1.0):
    return lambda text: (language, confidence)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        ".",
        "10/10",
        "👍",
        ":)",
        "‎",
        "⣿⣿⣿⣿⣿⣿⣿⣿",
        "wow ⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿",
        "┈┏━╮╭━┓┈╭━━━━╮",
        "á̂̃",
    ],
)
def test_text_without_usable_words(text):
    assert not has_usable_text(text)


@pytest.mark.parametrize(
    "text",
    [
        "gg",
        "SHOUTING WITH PUNCTUATION!!!!!!!!!!!!!!!!!!",
        "10/10 would buy again",
        "すごい",
        "great game ⣿⣿⣿",
        "s̶o̶ ̶b̶a̶d̶",  # struck through
    ],
)
def test_text_with_usable_words(text):
    assert has_usable_text(text)


def test_strip_markup_removes_steam_tags_only():
    text = "[h1]Title[/h1]\n[url=https://x.y]link[/url] [table noborder=1][*]a [1] [x]"
    assert strip_markup(text) == "Title link a [1] [x]"


def test_only_markup_is_not_usable_text():
    result = check_text("[h1][/h1]", "english", detects("en"))
    assert result["no_usable_text"]


def test_detector_gets_text_without_markup():
    seen = []

    def detect(text):
        seen.append(text)
        return "en", 1.0

    check_text("[b]hello[/b]\nworld", "english", detect)
    assert seen == ["hello world"]


def test_no_usable_text_is_not_sent_to_the_detector():
    def detect(text):
        raise AssertionError("should not be called")

    result = check_text("10/10", "english", detect)
    assert result == {
        "no_usable_text": True,
        "detected_language": None,
        "language_confidence": None,
        "language_mismatch": False,
    }


def test_confident_detection_of_another_language_is_a_mismatch():
    result = check_text(LONG_TEXT, "english", detects("de", 0.9))
    assert result["language_mismatch"]
    assert result["detected_language"] == "de"
    assert result["language_confidence"] == 0.9


def test_matching_language_is_not_a_mismatch():
    assert not check_text(LONG_TEXT, "english", detects("en"))["language_mismatch"]


def test_low_confidence_is_not_a_mismatch():
    result = check_text(LONG_TEXT, "english", detects("de", 0.79))
    assert not result["language_mismatch"]
    assert result["detected_language"] == "de"


def test_short_text_is_not_a_mismatch():
    assert not check_text("sehr gut", "english", detects("de"))["language_mismatch"]


@pytest.mark.parametrize("declared", ["spanish", "latam"])
def test_both_steam_spanish_languages_match_es(declared):
    assert not check_text(LONG_TEXT, declared, detects("es"))["language_mismatch"]
