"""Clean stage: merge a game's raw review runs into one table (D5).

Reads every complete run in ``<raw_root>/<app_id>/reviews/`` and writes
``<processed_root>/<app_id>/reviews.parquet``, with one row per review in its
latest version. Raw files are only read, so this stage can always be rerun.
"""

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

Review = dict[str, Any]

# Columns that are missing on most reviews. Without an explicit type, a column
# that happens to be all missing would get a different Parquet type.
NULLABLE_DTYPES = {
    "developer_response": "str",
    "hardware_os": "str",
    "hardware_cpu": "str",
    "hardware_gpu": "str",
    "hardware_ram": "str",
    "hardware_vram": "Int64",
}

logger = logging.getLogger(__name__)


def complete_runs(raw_root: Path, app_id: int) -> list[Path]:
    """A game's finished run folders, oldest first.

    The manifest is written last, so a folder without one is an unfinished run.
    Folder names are UTC start times, so sorting them sorts by time.
    """
    runs_dir = raw_root / str(app_id) / "reviews"
    if not runs_dir.is_dir():
        return []
    return sorted(
        run
        for run in runs_dir.iterdir()
        if (run / "manifest.json").is_file()
        and json.loads((run / "manifest.json").read_text()).get("complete")
    )


def latest_versions(runs: Sequence[Path]) -> dict[str, tuple[str, Review]]:
    """Each review's latest version and the run it came from, by review ID.

    The latest ``timestamp_updated`` wins. On a tie the newer run wins: the text
    is the same, but vote counts and playtime change without updating the
    timestamp, so the newer copy is fresher. Runs must be sorted oldest first.
    """
    latest: dict[str, tuple[str, Review]] = {}
    for run in runs:
        with open(run / "reviews.jsonl", encoding="utf-8") as f:
            for line in f:
                review = json.loads(line)
                kept = latest.get(review["recommendationid"])
                if (
                    kept is None
                    or review["timestamp_updated"] >= kept[1]["timestamp_updated"]
                ):
                    latest[review["recommendationid"]] = (run.name, review)
    return latest


def flatten(app_id: int, source_run: str, review: Review) -> dict[str, Any]:
    """One table row from Steam's nested JSON. Optional fields become None."""
    author = review["author"]
    hardware = review.get("hardware") or {}
    return {
        "app_id": app_id,
        "recommendationid": review["recommendationid"],
        "source_run": source_run,
        "language": review["language"],
        "review": review["review"],
        "voted_up": review["voted_up"],
        "timestamp_created": review["timestamp_created"],
        "timestamp_updated": review["timestamp_updated"],
        "votes_up": review["votes_up"],
        "weighted_vote_score": review["weighted_vote_score"],
        "playtime_at_review": author["playtime_at_review"],
        "playtime_forever": author["playtime_forever"],
        "steam_purchase": review["steam_purchase"],
        "received_for_free": review["received_for_free"],
        "refunded": review["refunded"],
        "primarily_steam_deck": review["primarily_steam_deck"],
        "written_during_early_access": review["written_during_early_access"],
        "developer_response": review.get("developer_response"),
        # Steam sends 0 or nothing when the developer hasn't replied.
        "timestamp_dev_responded": review.get("timestamp_dev_responded") or None,
        "hardware_os": hardware.get("os"),
        "hardware_cpu": hardware.get("cpu_name"),
        "hardware_gpu": hardware.get("adapter_description"),
        "hardware_ram": hardware.get("system_ram"),
        "hardware_vram": hardware.get("vram_size"),
    }


def build_table(
    app_id: int,
    latest: dict[str, tuple[str, Review]],
    languages: Sequence[str],
) -> pd.DataFrame:
    """The table of a game's reviews in the wanted languages.

    The language filter runs after deduplication: a review whose latest version
    changed language must not fall back to an older version that still matches.
    """
    rows = [
        flatten(app_id, source_run, review)
        for source_run, review in latest.values()
        if review["language"] in languages
    ]
    if not rows:
        raise ValueError(f"no reviews of app_id {app_id} in {list(languages)}")
    table = pd.DataFrame(rows).astype(NULLABLE_DTYPES)
    for column in ("timestamp_created", "timestamp_updated", "timestamp_dev_responded"):
        table[column] = pd.to_datetime(table[column], unit="s", utc=True)
    # Sorted so that the same input always gives the same file.
    return table.sort_values(
        ["timestamp_created", "recommendationid"], ignore_index=True
    )


def clean_reviews(
    app_id: int,
    languages: Sequence[str],
    raw_root: Path,
    processed_root: Path,
) -> Path:
    """Build one game's reviews table from its raw runs; return the file path."""
    runs = complete_runs(raw_root, app_id)
    if not runs:
        raise FileNotFoundError(f"no complete review run for app_id {app_id}")
    latest = latest_versions(runs)
    table = build_table(app_id, latest, languages)
    logger.info(
        "%d complete runs, %d unique reviews, %d in %s",
        len(runs),
        len(latest),
        len(table),
        list(languages),
    )
    output = processed_root / str(app_id) / "reviews.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(output, index=False)
    return output
