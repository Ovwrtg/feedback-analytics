"""Facts about a game's reviews themselves, for the "About the reviews" section
of its page: how many, who recommends, how long they are, how long people had
played, and when they were written.

Uses the same reviews as the aspect counts (step 7): the cleaned table without
the ones with no usable text, so every number on a game's page comes from one
set of reviews. Counts only, never review text (D14).
"""

from typing import Any

import pandas as pd

# Upper bounds of each bucket; the last bucket has no upper bound.
WORD_BUCKETS = [5, 20, 50, 150, 400]
HOUR_BUCKETS = [2, 10, 50, 200]
# How far back "lately" goes, counted from the newest review.
RECENT_DAYS = 90


def bucket_labels(bounds: list[int], unit: str = "") -> list[str]:
    """Readable names for buckets: "1–5", "6–20", ..., "400+" for whole numbers
    (words), "under 2 h", "2–10 h", ..., "200+ h" for hours."""
    if unit:
        first = [f"under {bounds[0]}{unit}"]
        middle = [f"{a}–{b}{unit}" for a, b in zip(bounds, bounds[1:], strict=False)]
    else:
        first = [f"1–{bounds[0]}"]
        middle = [f"{a + 1}–{b}" for a, b in zip(bounds, bounds[1:], strict=False)]
    return first + middle + [f"{bounds[-1]}+{unit}"]


def share(mask: pd.Series) -> float:
    """The share of True values, 0 for an empty series."""
    return round(float(mask.mean()), 4) if len(mask) else 0.0


def word_counts(text: pd.Series) -> pd.Series:
    """Words per review, counted as runs of non-space characters."""
    return text.str.split().str.len().fillna(0).astype(int)


def histogram(values: pd.Series, bounds: list[int], labels: list[str]) -> pd.Series:
    """Which bucket each value falls in; a bucket includes its upper bound."""
    edges = [-float("inf"), *bounds, float("inf")]
    return pd.cut(values, edges, labels=labels, right=True)


def recent(table: pd.DataFrame, days: int = RECENT_DAYS) -> dict[str, Any]:
    """The reviews of the last ``days`` days before the newest one: how many,
    and the share recommending, to compare with the share of all time."""
    if not len(table):
        return {"days": days, "reviews": 0, "recommended": None}
    since = table["timestamp_created"].max() - pd.Timedelta(days=days)
    last = table[table["timestamp_created"] > since]
    return {"days": days, "reviews": len(last), "recommended": share(last["voted_up"])}


def review_stats(reviews: pd.DataFrame) -> dict[str, Any]:
    """The facts shown in a game's "About the reviews" section.

    ``reviews`` is the cleaned table (step 2); reviews flagged
    ``no_usable_text`` are left out here.
    """
    table = reviews[~reviews["no_usable_text"]]
    n = len(table)
    up = table["voted_up"]

    words = word_counts(table["review"])
    word_labels = bucket_labels(WORD_BUCKETS)
    word_bins = histogram(words, WORD_BUCKETS, word_labels)
    word_shares = word_bins.value_counts(normalize=True).reindex(
        word_labels, fill_value=0
    )

    # Some reviews from before 2019 don't have hours at review: left out here.
    hours = table["playtime_at_review"].astype("Float64") / 60
    known = hours.notna()
    hour_labels = bucket_labels(HOUR_BUCKETS, " h")
    hour_bins = histogram(hours[known].astype(float), HOUR_BUCKETS, hour_labels)
    by_hours = pd.DataFrame({"bin": hour_bins, "up": up[known]}).groupby(
        "bin", observed=False
    )["up"]
    hour_counts, hour_up = by_hours.size(), by_hours.mean()

    month = table["timestamp_created"].dt.strftime("%Y-%m")
    by_month = pd.DataFrame({"month": month, "up": up}).groupby("month")["up"]
    months = by_month.size()
    if len(months):
        every = pd.period_range(months.index.min(), months.index.max(), freq="M")
        months = months.reindex(every.strftime("%Y-%m"), fill_value=0)
    month_up = by_month.mean()

    def median_hours(mask: pd.Series) -> float | None:
        values = hours[known & mask]
        return round(float(values.median()), 1) if len(values) else None

    return {
        "reviews": n,
        "recommended": share(up),
        "refunded": share(table["refunded"]),
        "bought_on_steam": share(table["steam_purchase"]),
        "early_access": share(table["written_during_early_access"]),
        "recent": recent(table),
        "words": {
            "median": int(words.median()) if n else 0,
            "mean": round(float(words.mean()), 1) if n else 0.0,
            "buckets": [
                {"label": label, "share": round(float(word_shares[label]), 4)}
                for label in word_labels
            ],
        },
        "hours": {
            "median_at_review": median_hours(pd.Series(True, index=table.index)),
            "median_now": round(float((table["playtime_forever"] / 60).median()), 1)
            if n
            else None,
            "median_recommending": median_hours(up),
            "median_not_recommending": median_hours(~up),
            "buckets": [
                {
                    "label": label,
                    "share": round(float(hour_counts[label] / max(known.sum(), 1)), 4),
                    "recommended": None
                    if pd.isna(hour_up[label])
                    else round(float(hour_up[label]), 4),
                }
                for label in hour_labels
            ],
        },
        "months": [
            {
                "month": key,
                "reviews": int(count),
                "recommended": round(float(month_up[key]), 4) if count else None,
            }
            for key, count in months.items()
        ],
    }
