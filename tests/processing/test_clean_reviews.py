import json

import pandas as pd
import pytest

from feedback_analytics.processing.clean_reviews import clean_reviews, complete_runs

APP_ID = 1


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


def write_run(
    raw_root,
    name,
    reviews,
    *,
    complete=True,
    languages=("english", "spanish"),
    filtered_pass_start=None,
    filtered_ids=(),
):
    """A raw run folder; `filtered_pass_start` (in seconds) means that pass ran."""
    run = raw_root / str(APP_ID) / "reviews" / name
    run.mkdir(parents=True)
    with open(run / "reviews.jsonl", "w", encoding="utf-8") as f:
        for review in reviews:
            f.write(json.dumps(review) + "\n")
    filtered_pass = {"status": "skipped"}
    if filtered_pass_start is not None:
        started = pd.Timestamp(filtered_pass_start, unit="s", tz="UTC")
        filtered_pass = {"status": "done", "started_at": started.isoformat()}
        (run / "filtered_ids.txt").write_text("".join(f"{i}\n" for i in filtered_ids))
    if complete:
        manifest = {
            "complete": True,
            "languages": list(languages),
            "filtered_pass": filtered_pass,
        }
        (run / "manifest.json").write_text(json.dumps(manifest))
    return run


def clean(tmp_path, languages=("english",), detect=lambda text: ("en", 1.0)):
    # A fake detector: the real one downloads a 125 MB model on first use.
    path = clean_reviews(
        APP_ID, languages, tmp_path / "raw", tmp_path / "processed", detect=detect
    )
    return pd.read_parquet(path)


def test_writes_one_table_per_game(tmp_path):
    write_run(tmp_path / "raw", "2026-01-01T000000Z", [make_review("1")])
    clean(tmp_path)
    assert (tmp_path / "processed" / str(APP_ID) / "reviews.parquet").is_file()


def test_runs_without_a_complete_manifest_are_ignored(tmp_path):
    raw = tmp_path / "raw"
    done = write_run(raw, "2026-01-01T000000Z", [make_review("1")])
    write_run(raw, "2026-01-02T000000Z", [make_review("2")], complete=False)
    assert complete_runs(raw, APP_ID) == [done]
    assert list(clean(tmp_path)["recommendationid"]) == ["1"]


def test_no_complete_run_is_an_error(tmp_path):
    write_run(tmp_path / "raw", "2026-01-01T000000Z", [], complete=False)
    with pytest.raises(FileNotFoundError):
        clean(tmp_path)


def test_keeps_the_latest_edit_whichever_run_it_is_in(tmp_path):
    raw = tmp_path / "raw"
    write_run(raw, "2026-01-01T000000Z", [make_review("1", updated=200, review="new")])
    write_run(raw, "2026-01-02T000000Z", [make_review("1", updated=100, review="old")])
    table = clean(tmp_path)
    assert list(table["review"]) == ["new"]
    assert list(table["source_run"]) == ["2026-01-01T000000Z"]


def test_same_timestamp_keeps_the_newer_run(tmp_path):
    # Vote counts change without touching timestamp_updated.
    raw = tmp_path / "raw"
    write_run(raw, "2026-01-01T000000Z", [make_review("1", votes_up=1)])
    write_run(raw, "2026-01-02T000000Z", [make_review("1", votes_up=9)])
    assert list(clean(tmp_path)["votes_up"]) == [9]


def test_keeps_only_the_game_languages(tmp_path):
    reviews = [make_review("1"), make_review("2", language="spanish")]
    write_run(tmp_path / "raw", "2026-01-01T000000Z", reviews)
    assert list(clean(tmp_path)["recommendationid"]) == ["1"]


def test_language_filter_uses_the_latest_version(tmp_path):
    # An outdated English version must not stand in for a review now in Spanish.
    raw = tmp_path / "raw"
    write_run(raw, "2026-01-01T000000Z", [make_review("1", updated=100)])
    newer = [make_review("1", updated=200, language="spanish"), make_review("2")]
    write_run(raw, "2026-01-02T000000Z", newer)
    assert list(clean(tmp_path)["recommendationid"]) == ["2"]


def test_no_review_in_the_game_languages_is_an_error(tmp_path):
    reviews = [make_review("1", language="spanish")]
    write_run(tmp_path / "raw", "2026-01-01T000000Z", reviews)
    with pytest.raises(ValueError):
        clean(tmp_path)


def test_flattens_nested_fields(tmp_path):
    hardware = {
        "os": "Linux",
        "cpu_name": "Ryzen",
        "adapter_description": "RTX",
        "system_ram": "32 GB",
        "vram_size": 8192,
    }
    reviews = [
        make_review("1", hardware=hardware, timestamp_dev_responded=300),
        make_review("2", timestamp_dev_responded=0),
    ]
    write_run(tmp_path / "raw", "2026-01-01T000000Z", reviews)
    with_all, with_none = clean(tmp_path).to_dict("records")
    assert with_all["app_id"] == APP_ID
    assert with_all["playtime_at_review"] == 10
    assert with_all["hardware_gpu"] == "RTX"
    assert with_all["hardware_vram"] == 8192
    assert with_all["timestamp_dev_responded"] == pd.Timestamp(300, unit="s", tz="UTC")
    assert pd.isna(with_none["hardware_vram"])
    assert pd.isna(with_none["developer_response"])
    assert pd.isna(with_none["timestamp_dev_responded"])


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
    assert list(clean(tmp_path)["recommendationid"]) == ["1", "3", "2"]


def test_author_id_is_not_kept(tmp_path):
    write_run(tmp_path / "raw", "2026-01-01T000000Z", [make_review("1")])
    assert "steamid" not in clean(tmp_path).columns


def flags(tmp_path, column, languages=("english",)):
    table = clean(tmp_path, languages)
    return dict(zip(table["recommendationid"], table[column], strict=True))


def test_review_missing_from_the_latest_run_is_flagged_not_removed(tmp_path):
    raw = tmp_path / "raw"
    write_run(raw, "2026-01-01T000000Z", [make_review("1"), make_review("2")])
    write_run(raw, "2026-01-02T000000Z", [make_review("1")])
    assert flags(tmp_path, "deleted") == {"1": False, "2": True}


def test_review_that_comes_back_is_no_longer_deleted(tmp_path):
    raw = tmp_path / "raw"
    write_run(raw, "2026-01-01T000000Z", [make_review("1")])
    write_run(raw, "2026-01-02T000000Z", [make_review("2")])
    write_run(raw, "2026-01-03T000000Z", [make_review("1"), make_review("2")])
    assert flags(tmp_path, "deleted") == {"1": False, "2": False}


def test_review_in_the_latest_run_is_not_deleted_if_an_older_copy_won(tmp_path):
    raw = tmp_path / "raw"
    write_run(raw, "2026-01-01T000000Z", [make_review("1", updated=200)])
    write_run(raw, "2026-01-02T000000Z", [make_review("1", updated=100)])
    assert flags(tmp_path, "deleted") == {"1": False}


def test_language_the_latest_run_did_not_ask_for_is_not_deleted(tmp_path):
    raw = tmp_path / "raw"
    spanish = make_review("1", language="spanish")
    write_run(raw, "2026-01-01T000000Z", [spanish, make_review("2")])
    write_run(raw, "2026-01-02T000000Z", [make_review("2")], languages=["english"])
    result = flags(tmp_path, "deleted", languages=("english", "spanish"))
    assert result == {"1": False, "2": False}


def test_unfinished_run_does_not_mark_reviews_deleted(tmp_path):
    raw = tmp_path / "raw"
    write_run(raw, "2026-01-01T000000Z", [make_review("1")])
    write_run(raw, "2026-01-02T000000Z", [], complete=False)
    assert flags(tmp_path, "deleted") == {"1": False}


def test_nothing_is_offtopic_when_the_filtered_pass_was_skipped(tmp_path):
    write_run(tmp_path / "raw", "2026-01-01T000000Z", [make_review("1")])
    assert flags(tmp_path, "offtopic_period") == {"1": False}


def test_review_hidden_by_the_filter_is_offtopic(tmp_path):
    reviews = [make_review("shown"), make_review("hidden")]
    write_run(
        tmp_path / "raw",
        "2026-01-01T000000Z",
        reviews,
        filtered_pass_start=150,
        filtered_ids=["shown"],
    )
    assert flags(tmp_path, "offtopic_period") == {"shown": False, "hidden": True}


def test_review_edited_between_the_passes_is_not_offtopic(tmp_path):
    # Updated after the filtered pass started: it may have changed place in the
    # sort and been missed, so its absence from that pass proves nothing.
    reviews = [make_review("edited", updated=200), make_review("at_start", updated=150)]
    write_run(
        tmp_path / "raw",
        "2026-01-01T000000Z",
        reviews,
        filtered_pass_start=150,
    )
    assert flags(tmp_path, "offtopic_period") == {"edited": False, "at_start": False}


def test_offtopic_comes_from_the_most_recent_check(tmp_path):
    # Steam stopped hiding the period, so the old check no longer counts.
    raw = tmp_path / "raw"
    write_run(raw, "2026-01-01T000000Z", [make_review("1")], filtered_pass_start=150)
    write_run(raw, "2026-01-02T000000Z", [make_review("1")])
    assert flags(tmp_path, "offtopic_period") == {"1": False}


def test_steam_can_flag_a_period_after_the_fact(tmp_path):
    raw = tmp_path / "raw"
    write_run(raw, "2026-01-01T000000Z", [make_review("1")])
    write_run(raw, "2026-01-02T000000Z", [make_review("1")], filtered_pass_start=150)
    assert flags(tmp_path, "offtopic_period") == {"1": True}


def test_review_only_in_an_older_run_is_deleted_not_offtopic(tmp_path):
    raw = tmp_path / "raw"
    write_run(raw, "2026-01-01T000000Z", [make_review("1"), make_review("2")])
    write_run(
        raw,
        "2026-01-02T000000Z",
        [make_review("1")],
        filtered_pass_start=150,
        filtered_ids=["1"],
    )
    assert flags(tmp_path, "offtopic_period") == {"1": False, "2": False}
    assert flags(tmp_path, "deleted") == {"1": False, "2": True}


def test_text_checks_flag_rows_without_removing_them(tmp_path):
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
    assert pd.isna(table.loc["art", "detected_language"])
    assert pd.isna(table.loc["art", "language_confidence"])
    assert table.loc["german", "language_mismatch"]
    assert table.loc["german", "detected_language"] == "de"
    assert not table.loc["ok", "no_usable_text"]
    assert not table.loc["ok", "language_mismatch"]
