"""Download all reviews of one game into a new run folder (D5, D11).

One run lives in ``<raw_root>/<app_id>/reviews/<start time, UTC>/``:

- ``reviews.jsonl``: every review, one per line, exactly as Steam sent it.
  Review bombs are left out, as on Steam's store page.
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

from feedback_analytics.ingest.steam_reviews import build_params, iter_pages

PROGRESS_EVERY = 100  # pages between progress log lines

logger = logging.getLogger(__name__)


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

    total_matching = None
    n_pages = n_reviews = 0
    with open(run_dir / "reviews.jsonl", "w", encoding="utf-8") as f:
        for page in iter_pages(client, app_id, languages, delay=delay, sleep=sleep):
            n_pages += 1
            if n_pages == 1:
                # Only the first page says how many reviews match the query.
                total_matching = page.get("total_matching")
            for review in page["reviews"]:
                f.write(json.dumps(review, ensure_ascii=False) + "\n")
                n_reviews += 1
            if n_pages % PROGRESS_EVERY == 0:
                logger.info(
                    "%d pages, %d of ~%s reviews", n_pages, n_reviews, total_matching
                )

    finished = clock()
    params = build_params(app_id, languages, "*")
    del params["cursor"]  # the only parameter that changes from page to page
    manifest = {
        "app_id": app_id,
        "languages": list(languages),
        "params": params,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "duration_seconds": round((finished - started).total_seconds()),
        "total_matching": total_matching,
        "n_pages": n_pages,
        "n_reviews": n_reviews,
        "complete": True,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return run_dir
