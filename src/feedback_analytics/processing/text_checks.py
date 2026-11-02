"""Checks on a review's text: is there any, and is it the declared language?

The cutoffs were chosen by reading samples of real reviews. Detection is
unreliable on short or sloppy text ("gud", "RAHHHHH"), so a mismatch needs both
enough letters and high confidence.
"""

import re
import unicodedata
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

from fast_langdetect import LangDetectConfig, LangDetector

MODEL_DIR = Path("models/fasttext")
MIN_LETTERS_TO_COMPARE = 20
MIN_CONFIDENCE_TO_COMPARE = 0.8

# Steam's language names (https://partner.steamgames.com/doc/store/localization/languages)
# as the ISO 639-1 codes the detector returns.
STEAM_LANGUAGE_CODES = {
    "arabic": "ar",
    "brazilian": "pt",
    "bulgarian": "bg",
    "czech": "cs",
    "danish": "da",
    "dutch": "nl",
    "english": "en",
    "finnish": "fi",
    "french": "fr",
    "german": "de",
    "greek": "el",
    "hungarian": "hu",
    "indonesian": "id",
    "italian": "it",
    "japanese": "ja",
    "koreana": "ko",
    "latam": "es",
    "norwegian": "no",
    "polish": "pl",
    "portuguese": "pt",
    "romanian": "ro",
    "russian": "ru",
    "schinese": "zh",
    "spanish": "es",
    "swedish": "sv",
    "tchinese": "zh",
    "thai": "th",
    "turkish": "tr",
    "ukrainian": "uk",
    "vietnamese": "vi",
}

# Steam's formatting tags, listed so that ordinary text in brackets survives.
_MARKUP = re.compile(
    r"\[/?(?:h[1-3]|b|i|u|strike|spoiler|noparse|hr|url|olist|list|quote|code"
    r"|table|tr|th|td|\*)(?:[ =][^\]]*)?\]",
    re.IGNORECASE,
)

Detector = Callable[[str], tuple[str, float]]


def strip_markup(text: str) -> str:
    """The text without Steam's formatting tags, on one line."""
    return " ".join(_MARKUP.sub(" ", text).split())


def has_usable_text(text: str) -> bool:
    """False if the text has no letters, or is mostly decoration.

    "10/10" and emoji have no words to analyse. Decoration is text art (box and
    Braille characters) and piled-up combining marks ("Zalgo" text). The factor
    of 2 spares struck-through text, which has about one mark per letter.
    """
    letters = _count_letters(text)
    decoration = sum(_is_decoration(char) for char in text)
    return letters > 0 and decoration <= 2 * letters


def _count_letters(text: str) -> int:
    return sum(char.isalpha() for char in text)


def _is_decoration(char: str) -> bool:
    is_box_or_block = "─" <= char <= "▟"
    is_braille = "⠀" <= char <= "⣿"
    return is_box_or_block or is_braille or unicodedata.category(char) == "Mn"


@cache
def _detector() -> LangDetector:
    # The library's default reads only the first 80 characters and caches the
    # model in the temp folder, which would mean a new download after a reboot.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return LangDetector(
        LangDetectConfig(cache_dir=str(MODEL_DIR), max_input_length=None)
    )


def detect_language(text: str) -> tuple[str, float]:
    """The most likely language of a text (ISO 639-1) and the model's confidence.

    The first call downloads the model (125 MB, once) into MODEL_DIR.
    """
    best = _detector().detect(text, model="full")[0]
    return best["lang"], best["score"]


def check_text(text: str, declared_language: str, detect: Detector) -> dict[str, Any]:
    """The text-check columns of one review."""
    plain = strip_markup(text)
    if not has_usable_text(plain):
        return {
            "no_usable_text": True,
            "detected_language": None,
            "language_confidence": None,
            "language_mismatch": False,
        }
    language, confidence = detect(plain)
    return {
        "no_usable_text": False,
        "detected_language": language,
        "language_confidence": confidence,
        "language_mismatch": (
            language != STEAM_LANGUAGE_CODES[declared_language]
            and _count_letters(plain) >= MIN_LETTERS_TO_COMPARE
            and confidence >= MIN_CONFIDENCE_TO_COMPARE
        ),
    }
