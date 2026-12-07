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
word-sense check) are left out unless `keep_doubtful` is set.

With step 6's scores (``scores.parquet`` beside the tags, made from the same
tags), each review and aspect also gets (D7):

- ``score``: the average of the review's tag scores on that aspect, rounded
  half away from zero (+0.5 is +1, -0.5 is -1), so -2 to +2. A big aspect
  averages the tags of all its sub-aspects and its own.
- ``mixed``: the review says both good and bad things about it.

and each aspect of the game: ``average_score``, the mean of those review scores,
and the share of its reviews at each level (``share_-2`` … ``share_2``) and
mixed. A review counts once, whatever its length (D3).
"""

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from feedback_analytics.aspects.aspect_list import Aspect
from feedback_analytics.summary import read_summary, summary_path, write_with_summary

logger = logging.getLogger(__name__)


LEVELS = (-2, -1, 0, 1, 2)


def round_half_away(values: pd.Series) -> pd.Series:
    """Round to the nearest whole number, halves away from zero (numpy's own
    rounding sends +0.5 and -0.5 both to 0)."""
    return (np.sign(values) * np.floor(np.abs(values) + 0.5)).astype("int8")


def review_aspects(tags: pd.DataFrame, aspects: list[Aspect]) -> pd.DataFrame:
    """One row per (review, aspect): sub-aspects as tagged, big aspects from
    their own tags and their sub-aspects' together. With a ``score`` column
    in `tags`, each row also gets the review's score and whether it is mixed."""
    keys = ["app_id", "recommendationid"]
    sentence = keys + ["sentence_index"]
    sub_ids = {aspect.id for aspect in aspects if aspect.is_sub_aspect}
    scored = "score" in tags.columns
    subs = tags[tags["aspect"].isin(sub_ids)].drop_duplicates(sentence + ["aspect"])
    bigs = tags.assign(aspect=tags["big_aspect"])
    parts = []
    for table in (bigs, subs):
        groups = table.groupby(keys + ["aspect", "big_aspect"])
        rows = groups["sentence_index"].nunique().rename("sentences").to_frame()
        if scored:
            rows["score"] = round_half_away(groups["score"].mean())
            rows["mixed"] = groups["score"].max().gt(0) & groups["score"].min().lt(0)
        parts.append(rows.reset_index())
    rows = pd.concat(parts, ignore_index=True)
    rows["level"] = rows["aspect"].map(lambda a: "sub" if a in sub_ids else "big")
    columns = keys + ["aspect", "big_aspect", "level", "sentences"]
    if scored:
        columns += ["score", "mixed"]
    return rows[columns].sort_values(keys + ["aspect"], ignore_index=True)


def mention_rates(
    per_review: pd.DataFrame, aspects: list[Aspect], n_reviews: int
) -> pd.DataFrame:
    """Per aspect of the list, in its order: reviews mentioning it and their
    share of all reviews. Aspects nobody mentions get 0."""
    counts = per_review["aspect"].value_counts()
    rates = pd.DataFrame(
        {
            "aspect": [aspect.id for aspect in aspects],
            "big_aspect": [aspect.big_aspect for aspect in aspects],
            "level": ["sub" if aspect.is_sub_aspect else "big" for aspect in aspects],
            "reviews": [int(counts.get(aspect.id, 0)) for aspect in aspects],
        }
    ).assign(mention_rate=lambda d: d["reviews"] / max(n_reviews, 1))
    if "score" not in per_review.columns:
        return rates
    by_aspect = per_review.groupby("aspect")
    feelings = pd.DataFrame({"average_score": by_aspect["score"].mean()})
    shares = pd.crosstab(per_review["aspect"], per_review["score"], normalize="index")
    for level in LEVELS:
        feelings[f"share_{level}"] = shares.get(level, 0.0)
    feelings["share_mixed"] = by_aspect["mixed"].mean()
    # Aspects nobody mentions have no feelings: NaN, never 0 (D7).
    return rates.join(feelings, on="aspect")


def current_scores(tags_file: Path) -> Path | None:
    """The scores beside a tags table, if they were made from these tags."""
    scores_file = tags_file.with_name("scores.parquet")
    if not summary_path(scores_file).exists():
        logger.warning("No scores yet: mentions counted, feelings left out")
        return None
    made_from = read_summary(scores_file).get("tags_finished_at")
    if made_from != read_summary(tags_file).get("finished_at"):
        logger.warning("Scores are from older tags: run score-tags again")
        return None
    return scores_file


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
    scores_file = current_scores(tags_file)
    if scores_file is not None:
        # The same rows as the tags, with a score each.
        tags = pd.read_parquet(scores_file)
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
        "scores": None if scores_file is None else str(scores_file),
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
