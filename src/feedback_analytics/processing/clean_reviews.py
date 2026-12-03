"""Clean stage: turn a game's newest download into one table (D5, D16).

Reads the newest complete run in ``<raw_root>/<app_id>/reviews/`` and writes
``<processed_root>/<app_id>/reviews.parquet``, one row per review, with its
counts in ``reviews.summary.json``. Every run is a full download, so the newest
one holds every review that still exists; older runs are not read. Raw files are
only read, so this stage can always be rerun.
"""

import json
import logging
import time
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pandas as pd

from feedback_analytics.processing.text_checks import (
    Detector,
    check_text,
    detect_language,
)
from feedback_analytics.summary import write_with_summary

Review = dict[str, Any]

logger = logging.getLogger(__name__)


def newest_complete_run(raw_root: Path, app_id: int) -> Path | None:
    """A game's newest finished run folder, or None if it has none.

    The manifest is written last, so a folder without one is an unfinished run.
    Folder names are UTC start times, so the last one in order is the newest.
    """
    runs_dir = raw_root / str(app_id) / "reviews"
    if not runs_dir.is_dir():
        return None
    complete = sorted(
        run
        for run in runs_dir.iterdir()
        if (run / "manifest.json").is_file()
        and json.loads((run / "manifest.json").read_text()).get("complete")
    )
    return complete[-1] if complete else None


def read_reviews(run: Path) -> list[Review]:
    """The reviews of one run, each once.

    Steam's paging isn't guaranteed to return every review exactly once, and a
    sentence is identified by its review's ID, so a review that comes back keeps
    only its latest edit (on a tie, the later copy).
    """
    latest: dict[str, Review] = {}
    with open(run / "reviews.jsonl", encoding="utf-8") as f:
        for line in f:
            review = json.loads(line)
            kept = latest.get(review["recommendationid"])
            if kept is None or review["timestamp_updated"] >= kept["timestamp_updated"]:
                latest[review["recommendationid"]] = review
    return list(latest.values())


def flatten(app_id: int, review: Review) -> dict[str, Any]:
    """One table row from Steam's nested JSON, with only the fields we keep.

    The raw download keeps every field, so one left out here can come back by
    adding it and rerunning this stage.
    """
    author = review["author"]
    return {
        "app_id": app_id,
        "recommendationid": review["recommendationid"],
        "language": review["language"],
        "review": review["review"],
        "voted_up": review["voted_up"],
        "timestamp_created": review["timestamp_created"],
        "timestamp_updated": review["timestamp_updated"],
        "votes_up": review["votes_up"],
        "weighted_vote_score": review["weighted_vote_score"],
        # Missing in some reviews from before 2019; empty then.
        "playtime_at_review": author.get("playtime_at_review"),
        "playtime_forever": author["playtime_forever"],
        "steam_purchase": review["steam_purchase"],
        "refunded": review["refunded"],
        "written_during_early_access": review["written_during_early_access"],
        # Steam sends 0 or nothing when the developer hasn't replied.
        "timestamp_dev_responded": review.get("timestamp_dev_responded") or None,
    }


def build_table(
    app_id: int, reviews: Sequence[Review], languages: Sequence[str]
) -> pd.DataFrame:
    """The table of a game's reviews in the wanted languages, in a fixed order.

    The language filter runs after ``read_reviews`` keeps each review's latest
    edit: a review now in another language must not fall back to an older copy.
    """
    rows = [
        flatten(app_id, review) for review in reviews if review["language"] in languages
    ]
    if not rows:
        raise ValueError(f"no reviews of app_id {app_id} in {list(languages)}")
    table = pd.DataFrame(rows)
    for column in ("timestamp_created", "timestamp_updated", "timestamp_dev_responded"):
        table[column] = pd.to_datetime(table[column], unit="s", utc=True)
    # Whole minutes with room for gaps, so the type is the same with or without.
    table["playtime_at_review"] = table["playtime_at_review"].astype("Int64")
    # Sorted so that the same input always gives the same file.
    return table.sort_values(
        ["timestamp_created", "recommendationid"], ignore_index=True
    )


def apply_text_checks(
    table: pd.DataFrame, detect: Detector
) -> tuple[pd.DataFrame, int]:
    """Mark reviews with no usable text; leave out language mismatches (D16).

    See ``text_checks``. A review with no usable text stays: it skips the aspect
    steps but still counts in "recommended" through ``voted_up``. A review whose
    text is clearly in another language is left out; how many is returned too.
    """
    checks = pd.DataFrame(
        [
            check_text(text, language, detect)
            for text, language in zip(table["review"], table["language"], strict=True)
        ],
        index=table.index,
    )
    table = table.assign(no_usable_text=checks["no_usable_text"].astype(bool))
    mismatch = checks["language_mismatch"].astype(bool)
    return table[~mismatch].reset_index(drop=True), int(mismatch.sum())


def clean_reviews(
    app_id: int,
    languages: Sequence[str],
    raw_root: Path,
    processed_root: Path,
    *,
    detect: Detector = detect_language,
) -> Path:
    """Build one game's reviews table from its newest download; return its path."""
    start = time.perf_counter()
    run = newest_complete_run(raw_root, app_id)
    if run is None:
        raise FileNotFoundError(f"no complete review run for app_id {app_id}")
    reviews = read_reviews(run)
    table, n_mismatches = apply_text_checks(
        build_table(app_id, reviews, languages), detect
    )
    summary = {
        "app_id": app_id,
        "download": str(run),
        "languages": list(languages),
        "reviews_in_download": len(reviews),
        "reviews_in_languages": len(table) + n_mismatches,
        "language_mismatches": n_mismatches,
        "reviews": len(table),
        "no_usable_text": int(table["no_usable_text"].sum()),
        "language_detector": f"fast-langdetect {version('fast-langdetect')}, full",
        "duration_seconds": round(time.perf_counter() - start),
    }
    logger.info(
        "Run %s: %d reviews, %d in %s; %d left out as language mismatches, "
        "%d kept with no usable text",
        run.name,
        summary["reviews_in_download"],
        summary["reviews_in_languages"],
        summary["languages"],
        summary["language_mismatches"],
        summary["no_usable_text"],
    )
    output = processed_root / str(app_id) / "reviews.parquet"
    return write_with_summary(table, output, summary)
