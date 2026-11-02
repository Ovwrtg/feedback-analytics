"""Download all reviews of one game into a new run folder (D5, D11).

One run lives in ``<raw_root>/<app_id>/reviews/<start time, UTC>/``:

- ``reviews.jsonl``: every review with the off-topic filter off, one per line,
  exactly as Steam sent it.
- ``filtered_ids.txt``: IDs of the reviews Steam still shows with the filter
  on. Only written when Steam hides some reviews (see below).
- ``manifest.json``: what was asked, when, and what came back. Written last,
  so a folder without it is an unfinished run and must be ignored.
"""

import json
import logging
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx

from feedback_analytics.ingest.steam_reviews import build_params, get_page, iter_pages

# Totals with the filter on and off can differ by a review or two from caching
# alone; a real flagged period hides far more than that.
OFFTOPIC_TOLERANCE = 5
PROGRESS_EVERY = 100  # pages between progress log lines

logger = logging.getLogger(__name__)


def count_matching(
    client: httpx.Client,
    app_id: int,
    languages: Sequence[str],
    *,
    filter_offtopic: bool,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """How many reviews Steam reports for a query, from its first page."""
    params = build_params(app_id, languages, "*", filter_offtopic=filter_offtopic)
    return get_page(client, params, sleep=sleep)["total_matching"]


def download_reviews(
    client: httpx.Client,
    app_id: int,
    languages: Sequence[str],
    raw_root: Path,
    *,
    delay: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Path:
    """Download every review of one game into a new run folder; return it."""
    started = clock()
    run_dir = raw_root / str(app_id) / "reviews" / started.strftime("%Y-%m-%dT%H%M%SZ")
    run_dir.mkdir(parents=True)  # fails if it exists: raw runs are never overwritten

    totals = {
        "offtopic_filter_on": count_matching(
            client, app_id, languages, filter_offtopic=True, sleep=sleep
        ),
        "offtopic_filter_off": count_matching(
            client, app_id, languages, filter_offtopic=False, sleep=sleep
        ),
    }
    hidden = totals["offtopic_filter_off"] - totals["offtopic_filter_on"]
    logger.info("Totals: %s", totals)

    if abs(hidden) <= OFFTOPIC_TOLERANCE:
        filtered_pass = {
            "status": "skipped",
            "reason": f"totals differ by {hidden}, within {OFFTOPIC_TOLERANCE}: "
            "Steam hides no off-topic period",
        }
    else:
        # Filter on first: a review created or edited after this pass started
        # can then only be missing from it, never wrongly present, and the
        # cleaning stage uses this start time to avoid flagging such reviews.
        logger.info("Steam hides %d reviews: running the filtered pass", hidden)
        filtered_started = clock()
        n_ids = 0
        with open(run_dir / "filtered_ids.txt", "w") as f:
            pages = iter_pages(
                client,
                app_id,
                languages,
                filter_offtopic=True,
                delay=delay,
                sleep=sleep,
            )
            for n_pages, page in enumerate(pages, start=1):
                for review in page["reviews"]:
                    f.write(review["recommendationid"] + "\n")
                    n_ids += 1
                if n_pages % PROGRESS_EVERY == 0:
                    logger.info("Filtered pass: %d pages, %d IDs", n_pages, n_ids)
        filtered_pass = {
            "status": "done",
            "started_at": filtered_started.isoformat(),
            "params": _query(app_id, languages, filter_offtopic=True),
            "n_ids": n_ids,
        }

    unfiltered_started = clock()
    n_pages = n_reviews = 0
    with open(run_dir / "reviews.jsonl", "w", encoding="utf-8") as f:
        for page in iter_pages(
            client, app_id, languages, filter_offtopic=False, delay=delay, sleep=sleep
        ):
            n_pages += 1
            for review in page["reviews"]:
                f.write(json.dumps(review, ensure_ascii=False) + "\n")
                n_reviews += 1
            if n_pages % PROGRESS_EVERY == 0:
                logger.info(
                    "%d pages, %d of ~%d reviews",
                    n_pages,
                    n_reviews,
                    totals["offtopic_filter_off"],
                )

    finished = clock()
    manifest = {
        "app_id": app_id,
        "languages": list(languages),
        "mode": "full",
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "duration_seconds": round((finished - started).total_seconds()),
        "total_matching": totals,
        "filtered_pass": filtered_pass,
        "unfiltered_pass": {
            "started_at": unfiltered_started.isoformat(),
            "params": _query(app_id, languages, filter_offtopic=False),
            "n_pages": n_pages,
            "n_reviews": n_reviews,
        },
        "complete": True,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return run_dir


def _query(
    app_id: int, languages: Sequence[str], *, filter_offtopic: bool
) -> dict[str, str | int]:
    """The parameters sent on every page of a pass (all but the cursor)."""
    params = build_params(app_id, languages, "*", filter_offtopic=filter_offtopic)
    del params["cursor"]
    return params
