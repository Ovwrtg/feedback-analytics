"""Client for Steam's user-reviews API (IUserReviewsService/GetAppReviews).

The endpoint is backed by Steam's internal protobuf messages, so enum parameters
are integers and list parameters are indexed (``languages[0]=english``). The
old string values (``filter=updated``, ``language=spanish``) are silently
ignored: Steam then falls back to its defaults (helpful sort, last 30 days,
English, Steam purchases only) without any error.
"""

import time
from collections.abc import Callable, Iterator, Sequence
from enum import IntEnum
from typing import Any

import httpx

URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
PAGE_SIZE = 100  # the API's maximum
RETRY_STATUSES = {429, 500, 502, 503, 504}

Page = dict[str, Any]


class ReviewSort(IntEnum):
    HELPFUL = 0
    RECENT = 1  # by timestamp_created, newest first
    UPDATED = 2  # by timestamp_updated, newest first


class PurchaseType(IntEnum):
    STEAM = 0
    ALL = 1
    NON_STEAM = 2


def build_params(
    app_id: int,
    languages: Sequence[str],
    cursor: str,
    *,
    filter_offtopic: bool,
    sort: ReviewSort = ReviewSort.UPDATED,
    purchase_type: PurchaseType = PurchaseType.ALL,
) -> dict[str, str | int]:
    """Query parameters for one page of reviews."""
    params: dict[str, str | int] = {
        "appid": app_id,
        "cursor": cursor,
        "num_per_page": PAGE_SIZE,
        "filter": int(sort),
        "purchase_type": int(purchase_type),
        # Always sent, as 0/1: httpx would turn a bool into "true", which Steam
        # ignores. With the filter on (Steam's default), whole review-bomb
        # periods are hidden (D11).
        "filter_offtopic_activity": int(filter_offtopic),
    }
    for i, language in enumerate(languages):
        params[f"languages[{i}]"] = language
    return params


def get_page(
    client: httpx.Client,
    params: dict[str, str | int],
    *,
    max_retries: int = 5,
    backoff: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Page:
    """GET one page, retrying on rate limits, server errors and network errors.

    Waits ``backoff * 2**attempt`` seconds between tries (2, 4, 8, ...), or the
    server's Retry-After header if it sends one. Other errors (e.g. 404) are
    raised at once, since retrying can't fix them.
    """
    for attempt in range(max_retries + 1):
        last_try = attempt == max_retries
        try:
            response = client.get(URL, params=params)
        except httpx.TransportError:
            if last_try:
                raise
            sleep(backoff * 2**attempt)
            continue
        if response.status_code in RETRY_STATUSES and not last_try:
            sleep(_retry_after(response) or backoff * 2**attempt)
            continue
        response.raise_for_status()
        return response.json()["response"]
    raise AssertionError("unreachable: the last try returns or raises")


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After", "")
    return float(value) if value.isdigit() else None


def iter_pages(
    client: httpx.Client,
    app_id: int,
    languages: Sequence[str],
    *,
    filter_offtopic: bool,
    delay: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[Page]:
    """Yield every page of reviews for one app, following the cursor.

    A page shorter than PAGE_SIZE is not the end (Steam drops some reviews
    after paging); only an empty page or a cursor that stops changing is.
    ``delay`` is a polite pause between requests.
    """
    cursor = "*"
    while True:
        params = build_params(
            app_id, languages, cursor, filter_offtopic=filter_offtopic
        )
        page = get_page(client, params, sleep=sleep)
        if not page.get("reviews"):
            return
        yield page
        next_cursor = page.get("cursor")
        if not next_cursor or next_cursor == cursor:
            return
        cursor = next_cursor
        sleep(delay)
