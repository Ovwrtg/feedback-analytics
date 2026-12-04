"""Count stage, first half: how often each aspect is mentioned (step 7, D3, D7).

Reads ``<interim_root>/<app_id>/tags.parquet`` and the cleaned reviews in
``<processed_root>/<app_id>/reviews.parquet``. Writes, next to the reviews:

- ``review_aspects.parquet``: one row per review and aspect it mentions, with
  how many of its sentences are on it (``sentences``, D7's intensity, never an
  extra vote). A big aspect gets a row when the review mentions it or any of its
  sub-aspects (D8). Aspects a review doesn't mention get no row.
- ``aspects.parquet``: one row per aspect of the list: how many reviews mention
  it and their share of all reviews (the mention rate).

"All reviews" are those with usable text: a review without any can't mention
an aspect. Tags whose keyword means something else in this game (flagged by the
word-sense check) are left out unless `keep_doubtful` is set. Scores (step 6)
are added to these tables once they exist.
"""

import logging
import time
from pathlib import Path

import pandas as pd

from feedback_analytics.aspects.aspect_list import Aspect
from feedback_analytics.summary import read_summary, write_with_summary

logger = logging.getLogger(__name__)


def review_aspects(tags: pd.DataFrame, aspects: list[Aspect]) -> pd.DataFrame:
    """One row per (review, aspect): sub-aspects as tagged, big aspects from
    their own tags and their sub-aspects' together."""
    keys = ["app_id", "recommendationid"]
    sentence = keys + ["sentence_index"]
    sub_ids = {aspect.id for aspect in aspects if aspect.is_sub_aspect}
    subs = (
        tags[tags["aspect"].isin(sub_ids)]
        .drop_duplicates(sentence + ["aspect"])
        .groupby(keys + ["aspect", "big_aspect"], as_index=False)
        .size()
    )
    bigs = (
        tags.drop_duplicates(sentence + ["big_aspect"])
        .groupby(keys + ["big_aspect"], as_index=False)
        .size()
        .assign(aspect=lambda d: d["big_aspect"])
    )
    rows = pd.concat([bigs, subs], ignore_index=True).rename(
        columns={"size": "sentences"}
    )
    rows["level"] = rows["aspect"].map(lambda a: "sub" if a in sub_ids else "big")
    columns = keys + ["aspect", "big_aspect", "level", "sentences"]
    return rows[columns].sort_values(keys + ["aspect"], ignore_index=True)


def mention_rates(
    per_review: pd.DataFrame, aspects: list[Aspect], n_reviews: int
) -> pd.DataFrame:
    """Per aspect of the list, in its order: reviews mentioning it and their
    share of all reviews. Aspects nobody mentions get 0."""
    counts = per_review["aspect"].value_counts()
    return pd.DataFrame(
        {
            "aspect": [aspect.id for aspect in aspects],
            "big_aspect": [aspect.big_aspect for aspect in aspects],
            "level": ["sub" if aspect.is_sub_aspect else "big" for aspect in aspects],
            "reviews": [int(counts.get(aspect.id, 0)) for aspect in aspects],
        }
    ).assign(mention_rate=lambda d: d["reviews"] / max(n_reviews, 1))


def count_aspects(
    app_id: int,
    aspects: list[Aspect],
    interim_root: Path,
    processed_root: Path,
    *,
    keep_doubtful: bool = False,
) -> Path | None:
    """Count one game's aspect mentions; return the aspects table's path, or
    None if the game hasn't been tagged yet."""
    start = time.perf_counter()
    tags_file = interim_root / str(app_id) / "tags.parquet"
    if not tags_file.exists():
        logger.warning("No tags for %d, skipped", app_id)
        return None
    tags = pd.read_parquet(tags_file)
    doubtful = tags["doubtful_sense"] if "doubtful_sense" in tags else None
    n_doubtful = 0 if doubtful is None else int(doubtful.sum())
    if doubtful is not None and not keep_doubtful:
        tags = tags[~doubtful]
    reviews = pd.read_parquet(
        processed_root / str(app_id) / "reviews.parquet",
        columns=["recommendationid", "voted_up", "no_usable_text"],
    )
    reviews = reviews[~reviews["no_usable_text"]]
    per_review = review_aspects(tags, aspects)
    rates = mention_rates(per_review, aspects, len(reviews))
    game_dir = processed_root / str(app_id)
    common = {
        "app_id": app_id,
        "reviews": len(reviews),
        "tagger": read_summary(tags_file)["tagger"],
        "doubtful_tags": n_doubtful,
        "doubtful_tags_kept": keep_doubtful,
    }
    write_with_summary(
        per_review,
        game_dir / "review_aspects.parquet",
        common | {"rows": len(per_review)},
    )
    summary = common | {
        "reviews_mentioning_any": int(per_review["recommendationid"].nunique()),
        "recommended_share": round(float(reviews["voted_up"].mean()), 4),
        "duration_seconds": round(time.perf_counter() - start),
    }
    logger.info(
        "%d reviews, %d mention an aspect",
        summary["reviews"],
        summary["reviews_mentioning_any"],
    )
    return write_with_summary(rates, game_dir / "aspects.parquet", summary)
