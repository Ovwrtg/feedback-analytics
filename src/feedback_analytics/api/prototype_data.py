"""The data the website prototype shows (``dashboard/prototype/``).

Collects each counted game's numbers into one file, ``data.js``, which the
prototype's pages load. It holds counts only, never review text (D14). It's a
script rather than JSON because browsers don't let a page opened from disk
fetch a JSON file next to it.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from feedback_analytics.aspects.aspect_list import Aspect
from feedback_analytics.config import Game
from feedback_analytics.summary import read_summary

PROTOTYPE_DATA = Path("dashboard/prototype/data.js")


def game_entry(game: Game, aspects: list[Aspect], aspects_file: Path) -> dict[str, Any]:
    """One game: its review counts, and each big aspect with its sub-aspects."""
    summary = read_summary(aspects_file)
    rate = pd.read_parquet(aspects_file).set_index("aspect")["mention_rate"]
    tree = []
    for aspect in aspects:
        entry = {
            "id": aspect.id,
            "name": aspect.name,
            "rate": round(rate[aspect.id], 4),
        }
        if aspect.is_sub_aspect:
            tree[-1]["subs"].append(entry)
        else:
            tree.append(entry | {"subs": []})
    return {
        "app_id": game.app_id,
        "name": game.name,
        "reviews": summary["reviews"],
        "mentioning_any": summary["reviews_mentioning_any"],
        "recommended": summary["recommended_share"],
        "aspects": tree,
    }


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
