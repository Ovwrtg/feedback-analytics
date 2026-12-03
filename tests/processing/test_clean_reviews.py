import json

import pandas as pd
import pytest

from feedback_analytics.processing.clean_reviews import (
    clean_reviews,
    newest_complete_run,
)
from feedback_analytics.summary import read_summary

APP_ID = 1

# Everything else Steam sends is left out of the table (it stays in the raw run).
COLUMNS = [
    "app_id",
    "recommendationid",
    "language",
    "review",
    "voted_up",
    "timestamp_created",
    "timestamp_updated",
    "votes_up",
    "weighted_vote_score",
    "playtime_at_review",
    "playtime_forever",
    "steam_purchase",
    "refunded",
    "written_during_early_access",
    "timestamp_dev_responded",
    "no_usable_text",
]


def make_review(review_id, *, updated=100, language="english", **fields):
    return {
        "recommendationid": review_id,
        "language": language,
        "review": "text",
        "voted_up": True,
        "timestamp_created": 50,
        "timestamp_updated": updated,
        "votes_up": 0,
        "weighted_vote_score": 0.5,
        "author": {"playtime_at_review": 10, "playtime_forever": 20, "steamid": "7"},
        "steam_purchase": True,
        "received_for_free": False,
        "refunded": False,
        "primarily_steam_deck": False,
        "written_during_early_access": False,
    } | fields


def write_run(raw_root, name, reviews, *, complete=True):
    run = raw_root / str(APP_ID) / "reviews" / name
    run.mkdir(parents=True)
    with open(run / "reviews.jsonl", "w", encoding="utf-8") as f:
        for review in reviews:
            f.write(json.dumps(review) + "\n")
    if complete:
        (run / "manifest.json").write_text(json.dumps({"complete": True}))
    return run


def clean(tmp_path, languages=("english",), detect=lambda text: ("en", 1.0)):
    # A fake detector: the real one downloads a 125 MB model on first use.
    path = clean_reviews(
        APP_ID, languages, tmp_path / "raw", tmp_path / "processed", detect=detect
    )
    return pd.read_parquet(path)


def ids(table):
    return list(table["recommendationid"])


def test_writes_one_table_per_game(tmp_path):
    write_run(tmp_path / "raw", "2026-01-01T000000Z", [make_review("1")])
    clean(tmp_path)
    assert (tmp_path / "processed" / str(APP_ID) / "reviews.parquet").is_file()


def test_reads_only_the_newest_complete_run(tmp_path):
    # Review 1 was deleted after the first download: it's simply not there.
    raw = tmp_path / "raw"
    write_run(raw, "2026-01-01T000000Z", [make_review("1"), make_review("2")])
    write_run(raw, "2026-01-02T000000Z", [make_review("2")])
    assert ids(clean(tmp_path)) == ["2"]


def test_unfinished_runs_are_ignored(tmp_path):
    raw = tmp_path / "raw"
    done = write_run(raw, "2026-01-01T000000Z", [make_review("1")])
    write_run(raw, "2026-01-02T000000Z", [make_review("2")], complete=False)
    assert newest_complete_run(raw, APP_ID) == done
    assert ids(clean(tmp_path)) == ["1"]


def test_no_complete_run_is_an_error(tmp_path):
    write_run(tmp_path / "raw", "2026-01-01T000000Z", [], complete=False)
    with pytest.raises(FileNotFoundError):
        clean(tmp_path)


def test_a_review_listed_twice_keeps_its_latest_edit(tmp_path):
    reviews = [
        make_review("1", updated=200, review="new"),
        make_review("1", updated=100, review="old"),
    ]
    write_run(tmp_path / "raw", "2026-01-01T000000Z", reviews)
    assert list(clean(tmp_path)["review"]) == ["new"]


def test_keeps_only_the_game_languages(tmp_path):
    reviews = [make_review("1"), make_review("2", language="spanish")]
    write_run(tmp_path / "raw", "2026-01-01T000000Z", reviews)
    assert ids(clean(tmp_path)) == ["1"]


def test_language_filter_uses_the_latest_edit(tmp_path):
    # An older English copy must not stand in for a review now in Spanish.
    reviews = [
        make_review("1", updated=100),
        make_review("1", updated=200, language="spanish"),
        make_review("2"),
    ]
    write_run(tmp_path / "raw", "2026-01-01T000000Z", reviews)
    assert ids(clean(tmp_path)) == ["2"]


def test_no_review_in_the_game_languages_is_an_error(tmp_path):
    reviews = [make_review("1", language="spanish")]
    write_run(tmp_path / "raw", "2026-01-01T000000Z", reviews)
    with pytest.raises(ValueError):
        clean(tmp_path)


def test_keeps_only_the_chosen_columns(tmp_path):
    hardware = {"os": "Linux", "system_ram": "32 GB", "vram_size": 8192}
    review = make_review("1", hardware=hardware, developer_response="Thanks!")
    write_run(tmp_path / "raw", "2026-01-01T000000Z", [review])
    assert list(clean(tmp_path).columns) == COLUMNS


def test_flattens_nested_fields(tmp_path):
    reviews = [
        make_review("1", timestamp_dev_responded=300),
        make_review("2", timestamp_dev_responded=0),
    ]
    write_run(tmp_path / "raw", "2026-01-01T000000Z", reviews)
    replied, not_replied = clean(tmp_path).to_dict("records")
    assert replied["app_id"] == APP_ID
    assert replied["playtime_at_review"] == 10
    assert replied["playtime_forever"] == 20
    assert replied["timestamp_dev_responded"] == pd.Timestamp(300, unit="s", tz="UTC")
    assert pd.isna(not_replied["timestamp_dev_responded"])


def test_keeps_old_reviews_without_playtime_at_review(tmp_path):
    # Some reviews from before 2019 have no playtime_at_review at all.
    old = make_review("1", author={"playtime_forever": 20, "steamid": "7"})
    write_run(tmp_path / "raw", "2026-01-01T000000Z", [old, make_review("2")])
    table = clean(tmp_path)
    assert pd.isna(table.loc[0, "playtime_at_review"])
    assert table.loc[1, "playtime_at_review"] == 10
    assert table["playtime_at_review"].dtype == "Int64"


def test_reply_time_is_a_datetime_even_when_nobody_got_a_reply(tmp_path):
    # Otherwise an all-empty column would get a different type in the file.
    write_run(tmp_path / "raw", "2026-01-01T000000Z", [make_review("1")])
    column = clean(tmp_path)["timestamp_dev_responded"]
    assert isinstance(column.dtype, pd.DatetimeTZDtype)


def test_timestamps_are_utc_datetimes(tmp_path):
    write_run(tmp_path / "raw", "2026-01-01T000000Z", [make_review("1")])
    created = clean(tmp_path)["timestamp_created"].iloc[0]
    assert created == pd.Timestamp(50, unit="s", tz="UTC")


def test_same_input_gives_the_same_order(tmp_path):
    reviews = [
        make_review("2", timestamp_created=60),
        make_review("3", timestamp_created=50),
        make_review("1", timestamp_created=50),
    ]
    write_run(tmp_path / "raw", "2026-01-01T000000Z", reviews)
    assert ids(clean(tmp_path)) == ["1", "3", "2"]


def test_marks_unusable_text_and_leaves_out_language_mismatches(tmp_path):
    reviews = [
        make_review("art", review="10/10"),
        make_review("german", review="dieses spiel macht wirklich sehr viel spass"),
        make_review("ok", review="this game is really a lot of good fun"),
    ]
    write_run(tmp_path / "raw", "2026-01-01T000000Z", reviews)
    table = clean(
        tmp_path, detect=lambda text: ("de", 0.9) if "spiel" in text else ("en", 1.0)
    ).set_index("recommendationid")
    assert table.loc["art", "no_usable_text"]
    assert "german" not in table.index
    assert not table.loc["ok", "no_usable_text"]


def test_writes_a_summary_with_the_counts(tmp_path):
    reviews = [
        make_review("1", review="10/10"),
        make_review("2", review="dieses spiel macht wirklich sehr viel spass"),
        make_review("3", review="this game is really a lot of good fun"),
        make_review("3", updated=50),
        make_review("4", language="spanish"),
    ]
    write_run(tmp_path / "raw", "2026-01-01T000000Z", reviews)
    clean(tmp_path, detect=lambda text: ("de", 0.9) if "spiel" in text else ("en", 1.0))
    summary = read_summary(tmp_path / "processed" / str(APP_ID) / "reviews.parquet")
    assert summary["reviews_in_download"] == 4
    assert summary["reviews_in_languages"] == 3
    assert summary["language_mismatches"] == 1
    assert summary["reviews"] == 2
    assert summary["no_usable_text"] == 1
