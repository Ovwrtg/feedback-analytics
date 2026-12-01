import itertools
import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from feedback_analytics.ingest.reviews_download import download_reviews

# Pages keyed by cursor. Only the first page reports the total, as on Steam.
PAGES = {
    "*": {
        "reviews": [{"recommendationid": "1"}, {"recommendationid": "2"}],
        "cursor": "a",
        "total_matching": 3,
    },
    "a": {"reviews": [{"recommendationid": "3"}], "cursor": "b"},
}


def fake_steam(requests=None, fail_on=None):
    """A client serving PAGES by cursor; any other cursor gets an empty page.

    Every request's parameters are appended to `requests`; the request whose
    cursor equals `fail_on` gets a 404.
    """

    def handler(request):
        params = dict(request.url.params)
        if requests is not None:
            requests.append(params)
        if params["cursor"] == fail_on:
            return httpx.Response(404)
        page = PAGES.get(params["cursor"], {"reviews": []})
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
    run_dir = download(fake_steam(), tmp_path)

    assert run_dir == tmp_path / "42" / "reviews" / "2026-11-01T120000Z"
    lines = (run_dir / "reviews.jsonl").read_text().splitlines()
    assert [json.loads(line)["recommendationid"] for line in lines] == ["1", "2", "3"]
    manifest = read_manifest(run_dir)
    assert manifest["complete"] is True
    assert manifest["total_matching"] == 3
    assert manifest["n_pages"] == 2
    assert manifest["n_reviews"] == 3
    assert "cursor" not in manifest["params"]


def test_every_request_leaves_out_review_bombs_and_keeps_all_purchases(tmp_path):
    requests = []
    download(fake_steam(requests), tmp_path)

    assert [r["cursor"] for r in requests] == ["*", "a", "b"]
    assert all(r["filter_offtopic_activity"] == "1" for r in requests)  # D11
    assert all(r["purchase_type"] == "1" for r in requests)  # D16


def test_crashed_run_has_no_manifest(tmp_path):
    with pytest.raises(httpx.HTTPStatusError):
        download(fake_steam(fail_on="a"), tmp_path)

    run_dir = tmp_path / "42" / "reviews" / "2026-11-01T120000Z"
    assert (run_dir / "reviews.jsonl").exists()
    assert not (run_dir / "manifest.json").exists()


def test_never_overwrites_an_existing_run(tmp_path):
    def frozen_clock():
        return datetime(2026, 11, 1, 12, 0, tzinfo=UTC)

    download(fake_steam(), tmp_path, frozen_clock)
    with pytest.raises(FileExistsError):
        download(fake_steam(), tmp_path, frozen_clock)
