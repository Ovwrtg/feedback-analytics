"""The data the website prototype shows (``dashboard/prototype/``).

Collects each counted game's numbers into one file, ``data.js``, which the
prototype's pages load: per aspect, the share of reviews mentioning it and,
once scored, the average score and the share of reviews at each level; and
facts about the reviews themselves (``review_stats``). It
holds counts only, never review text (D14). It's a script rather than JSON
because browsers don't let a page opened from disk fetch a JSON file next to
it.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from feedback_analytics.analysis.counting import LEVELS
from feedback_analytics.analysis.review_stats import review_stats
from feedback_analytics.aspects.aspect_list import Aspect
from feedback_analytics.config import Game
from feedback_analytics.summary import read_summary

PROTOTYPE_DATA = Path("dashboard/prototype/data.js")
# The cleaned table's columns that ``review_stats`` reads.
STATS_COLUMNS = [
    "review",
    "voted_up",
    "timestamp_created",
    "playtime_at_review",
    "playtime_forever",
    "steam_purchase",
    "refunded",
    "written_during_early_access",
    "no_usable_text",
]


def feelings(row: pd.Series) -> dict[str, Any]:
    """An aspect's average score and the share of its reviews at each level,
    Hated to Loved; nothing when the game has no scores or nobody mentions it."""
    if "average_score" not in row or pd.isna(row["average_score"]):
        return {}
    return {
        "average": round(float(row["average_score"]), 2),
        "levels": [round(float(row[f"share_{v}"]), 4) for v in LEVELS],
        "mixed": round(float(row["share_mixed"]), 4),
    }


def game_entry(game: Game, aspects: list[Aspect], aspects_file: Path) -> dict[str, Any]:
    """One game: its review counts, and each big aspect with its sub-aspects."""
    summary = read_summary(aspects_file)
    table = pd.read_parquet(aspects_file).set_index("aspect")
    tree = []
    for aspect in aspects:
        row = table.loc[aspect.id]
        entry = {
            "id": aspect.id,
            "name": aspect.name,
            "rate": round(row["mention_rate"], 4),
            "reviews": int(row["reviews"]),
        } | feelings(row)
        if aspect.is_sub_aspect:
            tree[-1]["subs"].append(entry)
        else:
            tree.append(entry | {"subs": []})
    entry = {
        "app_id": game.app_id,
        "name": game.name,
        "reviews": summary["reviews"],
        "mentioning_any": summary["reviews_mentioning_any"],
        "recommended": summary["recommended_share"],
        "aspects": tree,
    }
    reviews_file = aspects_file.parent / "reviews.parquet"
    if reviews_file.exists():
        entry["about"] = review_stats(
            pd.read_parquet(reviews_file, columns=STATS_COLUMNS)
        )
    return entry


def write_prototype_data(
    games: list[Game],
    aspects: list[Aspect],
    processed_root: Path,
    output: Path = PROTOTYPE_DATA,
) -> Path:
    """Write every counted game's entry to ``data.js``; games not counted yet
    are left out."""
    entries = [
        game_entry(game, aspects, path)
        for game in games
        if (path := processed_root / str(game.app_id) / "aspects.parquet").exists()
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"games": entries}, indent=1, ensure_ascii=False)
    output.write_text(
        "// Written by `feedback-analytics export-prototype`; don't edit.\n"
        f"const DATA = {text};\n"
    )
    return output
