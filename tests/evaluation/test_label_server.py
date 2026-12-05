import json
import threading
import urllib.error
import urllib.request

import pytest

from feedback_analytics.evaluation.label_server import (
    answer_path,
    client_allowed,
    serve,
    store,
)


@pytest.mark.parametrize(
    ("address", "allowed"),
    [
        ("192.168.1.20", True),
        ("10.0.0.5", True),
        ("127.0.0.1", True),
        ("::ffff:192.168.1.20", True),
        ("100.101.102.103", False),  # Tailscale
        ("172.18.0.4", False),  # a Docker container
        ("8.8.8.8", False),
    ],
)
def test_only_the_home_network_is_answered(address, allowed):
    assert client_allowed(address) is allowed


def test_file_names_keep_only_safe_characters(tmp_path):
    assert answer_path(tmp_path, "batch1", "Ana María").name == "batch1__Ana_María.json"
    assert answer_path(tmp_path, "../../etc", "x/../y").name == "etc__xy.json"
    with pytest.raises(ValueError):
        answer_path(tmp_path, "batch1", "../")


def test_each_save_keeps_the_one_before(tmp_path):
    store(tmp_path, {"page": "b1", "name": "ana", "state": {"n": 1}})
    target = store(tmp_path, {"page": "b1", "name": "ana", "state": {"n": 2}})
    assert json.loads(target.read_text())["state"] == {"n": 2}
    assert json.loads(target.with_suffix(".prev").read_text())["state"] == {"n": 1}


def test_server_serves_pages_stores_answers_outside_and_lists_nothing(tmp_path):
    www = tmp_path / "www"
    (www / "b1" / "ana").mkdir(parents=True)
    (www / "b1" / "ana" / "index.html").write_text("page")
    server = serve(www, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert urllib.request.urlopen(f"{base}/b1/ana/").read() == b"page"
        body = json.dumps({"page": "b1", "name": "ana", "state": {}}).encode()
        request = urllib.request.Request(
            f"{base}/b1/ana/save", data=body, method="POST"
        )
        assert urllib.request.urlopen(request).status == 204
        assert (tmp_path / "answers" / "b1__ana.json").exists()
        for path in ("/", "/b1/", "/../answers/b1__ana.json"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(base + path)
    finally:
        server.shutdown()
