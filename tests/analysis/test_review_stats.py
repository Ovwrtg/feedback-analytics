import pandas as pd

from feedback_analytics.analysis.review_stats import (
    HOUR_BUCKETS,
    WORD_BUCKETS,
    bucket_labels,
    review_stats,
)


def reviews(rows: list[dict]) -> pd.DataFrame:
    """A cleaned table with only the columns review_stats reads."""
    base = {
        "review": "good game",
        "voted_up": True,
        "timestamp_created": "2025-01-10",
        "playtime_at_review": 600,
        "playtime_forever": 1200,
        "steam_purchase": True,
        "refunded": False,
        "written_during_early_access": False,
        "no_usable_text": False,
    }
    table = pd.DataFrame([base | row for row in rows])
    table["timestamp_created"] = pd.to_datetime(table["timestamp_created"], utc=True)
    table["playtime_at_review"] = table["playtime_at_review"].astype("Int64")
    return table


def test_bucket_labels_read_naturally():
    assert bucket_labels(WORD_BUCKETS) == [
        "1–5", "6–20", "21–50", "51–150", "151–400", "400+"
    ]  # fmt: skip
    assert bucket_labels(HOUR_BUCKETS, " h") == [
        "under 2 h", "2–10 h", "10–50 h", "50–200 h", "200+ h"
    ]  # fmt: skip


def test_reviews_without_usable_text_are_left_out():
    stats = review_stats(
        reviews([{}, {"no_usable_text": True, "voted_up": False, "review": ""}])
    )
    assert stats["reviews"] == 1
    assert stats["recommended"] == 1.0


def test_shares_of_the_key_facts():
    stats = review_stats(
        reviews(
            [
                {"refunded": True, "steam_purchase": False},
                {},
                {"written_during_early_access": True, "voted_up": False},
                {},
            ]
        )
    )
    assert stats["recommended"] == 0.75
    assert stats["refunded"] == 0.25
    assert stats["bought_on_steam"] == 0.75
    assert stats["early_access"] == 0.25


def test_words_median_mean_and_buckets_including_the_upper_bound():
    stats = review_stats(
        reviews([{"review": "one two three four five"}, {"review": "word " * 6}])
    )
    assert stats["words"]["median"] == 5
    assert stats["words"]["mean"] == 5.5
    shares = {b["label"]: b["share"] for b in stats["words"]["buckets"]}
    assert shares["1–5"] == 0.5
    assert shares["6–20"] == 0.5
    assert shares["400+"] == 0


def test_hours_by_bucket_with_the_share_recommending_and_missing_hours_left_out():
    stats = review_stats(
        reviews(
            [
                {"playtime_at_review": 60, "voted_up": False},  # 1 h
                {"playtime_at_review": 60 * 30},  # 30 h
                {"playtime_at_review": 60 * 40, "voted_up": False},  # 40 h
                {"playtime_at_review": None},
            ]
        )
    )
    hours = stats["hours"]
    assert hours["median_at_review"] == 30.0
    assert hours["median_recommending"] == 30.0
    assert hours["median_not_recommending"] == 20.5
    buckets = {b["label"]: b for b in hours["buckets"]}
    assert buckets["under 2 h"] == {
        "label": "under 2 h",
        "share": 0.3333,
        "recommended": 0.0,
    }
    assert buckets["10–50 h"]["recommended"] == 0.5
    assert buckets["200+ h"]["recommended"] is None


def test_every_month_from_first_to_last_review_even_without_reviews():
    stats = review_stats(
        reviews(
            [
                {"timestamp_created": "2025-01-05"},
                {"timestamp_created": "2025-03-20", "voted_up": False},
            ]
        )
    )
    assert stats["months"] == [
        {"month": "2025-01", "reviews": 1, "recommended": 1.0},
        {"month": "2025-02", "reviews": 0, "recommended": None},
        {"month": "2025-03", "reviews": 1, "recommended": 0.0},
    ]


def test_recent_reviews_are_the_last_90_days_before_the_newest():
    stats = review_stats(
        reviews(
            [
                {"timestamp_created": "2025-01-01"},
                {"timestamp_created": "2025-05-01", "voted_up": False},
                {"timestamp_created": "2025-06-01"},
            ]
        )
    )
    assert stats["recent"] == {"days": 90, "reviews": 2, "recommended": 0.5}
