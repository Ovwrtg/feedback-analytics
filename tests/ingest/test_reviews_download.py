import itertools
import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from feedback_analytics.ingest.reviews_download import download_reviews

# Pages keyed by (off-topic filter on?, cursor). Review 2 is hidden by the filter.
PAGES = {
    (False, "*"): {
        "reviews": [{"recommendationid": "1"}, {"recommendationid": "2"}],
        "cursor": "a",
    },
    (False, "a"): {"reviews": [{"recommendationid": "3"}], "cursor": "b"},
    (True, "*"): {"reviews": [{"recommendationid": "1"}], "cursor": "a"},
    (True, "a"): {"reviews": [{"recommendationid": "3"}], "cursor": "b"},
}


def fake_steam(totals, requests=None, fail_on=None):
    """A client serving PAGES, reporting `totals[filter on?]` as total_matching.

    Every request's (filter on?, cursor) is appended to `requests`; the one equal
    to `fail_on` gets a 404.
    """

    def handler(request):
        key = (
            request.url.params["filter_offtopic_activity"] == "1",
            request.url.params["cursor"],
        )
        if requests is not None:
            requests.append(key)
        if key == fail_on:
            return httpx.Response(404)
        page = PAGES.get(key, {"reviews": []}) | {"total_matching": totals[key[0]]}
        return httpx.Response(200, json={"response": page})

    return httpx.Client(transport=httpx.MockTransport(handler))


def ticking_clock():
    """A clock that moves one minute forward each time it's read."""
    minutes = itertools.count()
    start = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)
    return lambda: start + timedelta(minutes=next(minutes))


def download(client, raw_root, clock=None):
    return download_reviews(
        client,
        42,
        ["english"],
        raw_root,
        delay=0,
        sleep=lambda s: None,
        clock=clock or ticking_clock(),
    )


def read_manifest(run_dir):
    return json.loads((run_dir / "manifest.json").read_text())


def test_writes_reviews_and_manifest_into_timestamped_folder(tmp_path):
    run_dir = download(fake_steam({True: 3, False: 3}), tmp_path)

    assert run_dir == tmp_path / "42" / "reviews" / "2026-11-01T120000Z"
    lines = (run_dir / "reviews.jsonl").read_text().splitlines()
    assert [json.loads(line)["recommendationid"] for line in lines] == ["1", "2", "3"]
    manifest = read_manifest(run_dir)
    assert manifest["complete"] is True
    assert manifest["unfiltered_pass"]["n_reviews"] == 3
    assert manifest["unfiltered_pass"]["params"]["filter_offtopic_activity"] == 0


def test_skips_filtered_pass_when_totals_match(tmp_path):
    run_dir = download(fake_steam({True: 3, False: 4}), tmp_path)

    assert read_manifest(run_dir)["filtered_pass"]["status"] == "skipped"
    assert not (run_dir / "filtered_ids.txt").exists()


def test_filtered_pass_runs_first_and_stores_ids(tmp_path):
    requests = []
    run_dir = download(fake_steam({True: 100, False: 200}, requests), tmp_path)

    paging = requests[2:]  # the first two requests only read the totals
    assert paging == [
        (True, "*"),
        (True, "a"),
        (True, "b"),
        (False, "*"),
        (False, "a"),
        (False, "b"),
    ]
    assert (run_dir / "filtered_ids.txt").read_text() == "1\n3\n"
    manifest = read_manifest(run_dir)
    assert manifest["filtered_pass"]["status"] == "done"
    assert (
        manifest["filtered_pass"]["started_at"]
        < manifest["unfiltered_pass"]["started_at"]
    )


def test_crashed_run_has_no_manifest(tmp_path):
    client = fake_steam({True: 3, False: 3}, fail_on=(False, "a"))
    with pytest.raises(httpx.HTTPStatusError):
        download(client, tmp_path)

    run_dir = tmp_path / "42" / "reviews" / "2026-11-01T120000Z"
    assert (run_dir / "reviews.jsonl").exists()
    assert not (run_dir / "manifest.json").exists()


def test_never_overwrites_an_existing_run(tmp_path):
    def frozen_clock():
        return datetime(2026, 11, 1, 12, 0, tzinfo=UTC)

    download(fake_steam({True: 3, False: 3}), tmp_path, frozen_clock)
    with pytest.raises(FileExistsError):
        download(fake_steam({True: 3, False: 3}), tmp_path, frozen_clock)
