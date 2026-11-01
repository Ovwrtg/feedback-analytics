import httpx
import pytest

from feedback_analytics.ingest.steam_reviews import build_params, get_page, iter_pages


def client_for(handler):
    """An httpx client whose requests go to `handler` instead of the network."""
    return httpx.Client(transport=httpx.MockTransport(handler))


def ok(page):
    return httpx.Response(200, json={"response": page})


def reviews(*ids):
    return [{"recommendationid": i} for i in ids]


# build_params


def test_params_use_numeric_enums_and_indexed_languages():
    params = build_params(42, ["english", "spanish"], "*", filter_offtopic=False)
    assert params["filter"] == 2  # updated
    assert params["purchase_type"] == 1  # all (D16)
    assert params["filter_offtopic_activity"] == 0
    assert params["languages[0]"] == "english"
    assert params["languages[1]"] == "spanish"
    assert "language" not in params and "languages" not in params


def test_offtopic_filter_is_sent_as_1_not_true():
    params = build_params(42, ["english"], "*", filter_offtopic=True)
    assert params["filter_offtopic_activity"] == 1


# get_page


def test_retries_rate_limit_with_exponential_backoff():
    statuses = iter([429, 503, 200])

    def handler(request):
        status = next(statuses)
        return ok({"reviews": []}) if status == 200 else httpx.Response(status)

    sleeps = []
    page = get_page(client_for(handler), {}, sleep=sleeps.append)
    assert page == {"reviews": []}
    assert sleeps == [2.0, 4.0]


def test_honours_retry_after_header():
    statuses = iter([429, 200])

    def handler(request):
        if next(statuses) == 429:
            return httpx.Response(429, headers={"Retry-After": "30"})
        return ok({})

    sleeps = []
    get_page(client_for(handler), {}, sleep=sleeps.append)
    assert sleeps == [30.0]


def test_retries_network_errors():
    calls = iter([httpx.ConnectError("down"), None])

    def handler(request):
        if (error := next(calls)) is not None:
            raise error
        return ok({})

    assert get_page(client_for(handler), {}, sleep=lambda s: None) == {}


def test_gives_up_after_max_retries():
    sleeps = []
    with pytest.raises(httpx.HTTPStatusError):
        get_page(
            client_for(lambda r: httpx.Response(503)),
            {},
            max_retries=3,
            sleep=sleeps.append,
        )
    assert len(sleeps) == 3


def test_does_not_retry_client_errors():
    sleeps = []
    with pytest.raises(httpx.HTTPStatusError):
        get_page(client_for(lambda r: httpx.Response(404)), {}, sleep=sleeps.append)
    assert sleeps == []


# iter_pages


def fake_steam(pages_by_cursor):
    """A client serving pre-made pages, looked up by the request's cursor."""

    def handler(request):
        return ok(pages_by_cursor[request.url.params["cursor"]])

    return client_for(handler)


def collect_ids(client):
    pages = iter_pages(
        client, 42, ["english"], filter_offtopic=False, delay=0, sleep=lambda s: None
    )
    return [r["recommendationid"] for page in pages for r in page["reviews"]]


def test_follows_cursor_until_empty_page():
    client = fake_steam(
        {
            "*": {"reviews": reviews("1", "2"), "cursor": "a"},
            "a": {"reviews": reviews("3"), "cursor": "b"},  # short page: not the end
            "b": {"reviews": [], "cursor": "c"},
        }
    )
    assert collect_ids(client) == ["1", "2", "3"]


def test_stops_when_cursor_repeats():
    client = fake_steam(
        {
            "*": {"reviews": reviews("1"), "cursor": "a"},
            "a": {"reviews": reviews("2"), "cursor": "a"},
        }
    )
    assert collect_ids(client) == ["1", "2"]
