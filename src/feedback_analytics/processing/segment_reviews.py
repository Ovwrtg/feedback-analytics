"""Split stage: cut each review into sentences (D3).

Reads ``<processed_root>/<app_id>/reviews.parquet`` and writes
``<interim_root>/<app_id>/sentences.parquet``, one row per sentence, with its
counts in ``sentences.summary.json``.

The method was chosen by comparing splitters in notebook 03: cut at line breaks
first (lists of pros and cons depend on them), strip Steam's markup and any list
marker from each line, drop lines with an unticked box, then let spaCy's parser
find the sentences in each line. Pieces with no letters ("10/10", decoration)
are dropped. Commas never cut. Reviews with no usable text are left out: they
have nothing to split.
"""

import logging
import re
import time
from collections.abc import Iterable, Iterator
from functools import cache
from pathlib import Path

import pandas as pd
import spacy
from spacy.language import Language
from spacy.tokens import Doc

from feedback_analytics.processing.text_checks import strip_markup
from feedback_analytics.summary import write_with_summary

MODEL = "en_core_web_sm"
# The parser finds sentence ends without the rest of the pipeline.
UNUSED_PIPES = ["ner", "lemmatizer", "attribute_ruler", "tagger"]
# The model is English, so any other language is refused instead of split badly.
LANGUAGE = "english"
# Bullets at the start of a line: "+ great combat", "-bad servers", "• co-op",
# and the ticked box of a checklist ("☑ Beautiful"). Only before a space or a
# letter, so "-5 fps" keeps its minus.
_LIST_MARKER = re.compile(r"^(?:[-+*•·–—☑]+(?=\s|[^\W\d_])\s*)+")
# An unticked box at the start of a line, also written "[☐]".
_UNTICKED = re.compile(r"^\[?☐")

logger = logging.getLogger(__name__)


@cache
def load_splitter() -> Language:
    """spaCy's English model with only what sentence splitting needs."""
    return spacy.load(MODEL, exclude=UNUSED_PIPES)


def clean_lines(review: str) -> list[str]:
    """A review's lines without Steam's markup or list markers; empty ones left out.

    A marker carries no meaning, and spaCy's parser handles it inconsistently:
    sometimes a piece of its own, sometimes stuck to the start of the sentence.
    """
    lines = (_LIST_MARKER.sub("", strip_markup(line)) for line in review.splitlines())
    return [line for line in lines if line]


def is_unticked(line: str) -> bool:
    """True for a checklist option the reviewer didn't pick ("☐ Bad").

    Steam's checklist templates list several grades per topic and tick one. An
    unticked line isn't a statement ("☐ Good" next to "☑ Beautiful" doesn't mean
    "not good"), and read as one it would be an opinion nobody gave.
    """
    return bool(_UNTICKED.match(line))


def review_lines(review: str) -> list[str]:
    """The lines of a review that go to the parser."""
    return [line for line in clean_lines(review) if not is_unticked(line)]


def sentences_in(doc: Doc) -> Iterator[str | None]:
    """The sentences spaCy found in one line; None for a piece with no letters."""
    for span in doc.sents:
        text = span.text.strip()
        yield text if any(char.isalpha() for char in text) else None


def split_review(review: str, nlp: Language | None = None) -> list[str]:
    """One review's sentences, in order. For looking at single reviews."""
    nlp = nlp or load_splitter()
    return [
        sentence
        for doc in nlp.pipe(review_lines(review))
        for sentence in sentences_in(doc)
        if sentence is not None
    ]


def build_sentences(
    reviews: pd.DataFrame, nlp: Language, *, batch_size: int = 256
) -> tuple[pd.DataFrame, dict[str, int]]:
    """The sentences table of a reviews table, and what was dropped on the way.

    Reviews marked ``no_usable_text`` are left out. All lines of all reviews go
    through spaCy as one stream, which is much faster than one review at a
    time. ``sentence_index`` counts from 0 within each review, after the pieces
    with no letters are dropped.
    """
    other = sorted(set(reviews["language"]) - {LANGUAGE})
    if other:
        raise ValueError(f"the splitter is for {LANGUAGE} only, found {other}")
    kept = reviews[~reviews["no_usable_text"]]

    dropped = {"unticked_box_lines": 0, "pieces_without_letters": 0}

    def lines() -> Iterable[tuple[str, int]]:
        for position, review in enumerate(kept["review"]):
            for line in clean_lines(review):
                if is_unticked(line):
                    dropped["unticked_box_lines"] += 1
                else:
                    yield line, position

    rows: list[tuple[int, int, str]] = []
    next_index = [0] * len(kept)
    for doc, position in nlp.pipe(lines(), as_tuples=True, batch_size=batch_size):
        for sentence in sentences_in(doc):
            if sentence is None:
                dropped["pieces_without_letters"] += 1
                continue
            rows.append((position, next_index[position], sentence))
            next_index[position] += 1

    positions = [row[0] for row in rows]
    sentences = pd.DataFrame(
        {
            "app_id": kept["app_id"].to_numpy()[positions],
            "recommendationid": kept["recommendationid"].to_numpy()[positions],
            "sentence_index": pd.array([row[1] for row in rows], dtype="int64"),
            "sentence": pd.array([row[2] for row in rows], dtype="str"),
        }
    )
    return sentences, dropped


def segment_reviews(
    app_id: int,
    processed_root: Path,
    interim_root: Path,
    *,
    nlp: Language | None = None,
) -> Path:
    """Split one game's cleaned reviews into sentences; return the table's path."""
    start = time.perf_counter()
    source = processed_root / str(app_id) / "reviews.parquet"
    reviews = pd.read_parquet(source)
    nlp = nlp or load_splitter()
    sentences, dropped = build_sentences(reviews, nlp)
    n_skipped = int(reviews["no_usable_text"].sum())
    n_split = len(reviews) - n_skipped
    n_with_sentences = sentences["recommendationid"].nunique()
    summary = {
        "app_id": app_id,
        "input": str(source),
        "reviews": len(reviews),
        "skipped_no_usable_text": n_skipped,
        "reviews_split": n_split,
        "reviews_without_sentences": n_split - n_with_sentences,
        "sentences": len(sentences),
        **dropped,
        "splitter": f"spacy {spacy.__version__}, "
        f"{nlp.meta['lang']}_{nlp.meta['name']} {nlp.meta['version']}",
        "duration_seconds": round(time.perf_counter() - start),
    }
    logger.info(
        "%d reviews, %d skipped with no usable text; %d sentences from %d reviews; "
        "dropped %d unticked box lines and %d pieces without letters",
        summary["reviews"],
        summary["skipped_no_usable_text"],
        summary["sentences"],
        n_with_sentences,
        summary["unticked_box_lines"],
        summary["pieces_without_letters"],
    )
    output = interim_root / str(app_id) / "sentences.parquet"
    return write_with_summary(sentences, output, summary)
