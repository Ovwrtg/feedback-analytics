"""Serve the labelling pages on the home network and keep the answers sent back.

Runs on the home server (ousia) as a systemd service (label_server.service), on
its own: standard library only, no import from the package, so it is copied
there as one file. Usage::

    python3 label_server.py <www folder> <address> <port>

GET serves the pages in <www folder>, without folder listings. POST
``.../save`` stores the JSON body as ``answers/<page>__<name>.json`` next to the
www folder, outside what is served; each save replaces the last, which is kept
as ``.prev``. Only clients on the home network (and the server itself) are
answered: not Tailscale, not Docker containers.
"""

import ipaddress
import json
import re
import sys
from datetime import datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MAX_BODY = 5_000_000
HOME_NETWORKS = [
    ipaddress.ip_network(n)
    for n in ("127.0.0.0/8", "::1/128", "192.168.0.0/16", "10.0.0.0/8")
]
UNSAFE = re.compile(r"[^\w-]", re.UNICODE)


def client_allowed(address: str) -> bool:
    """True for the home network and the server itself (IPv4-mapped too)."""
    ip = ipaddress.ip_address(address)
    if getattr(ip, "ipv4_mapped", None):
        ip = ip.ipv4_mapped
    return any(ip in network for network in HOME_NETWORKS)


def safe_part(text: str, limit: int) -> str:
    """Letters, digits, _ and - only, spaces as _: usable in a file name."""
    return UNSAFE.sub("", str(text).strip().replace(" ", "_"))[:limit]


def answer_path(answers: Path, page: str, name: str) -> Path:
    page, name = safe_part(page, 60), safe_part(name, 30)
    if not page or not name:
        raise ValueError("page and name are required")
    return answers / f"{page}__{name}.json"


def store(answers: Path, body: dict) -> Path:
    """Write one save, keeping the one before as .prev."""
    target = answer_path(answers, body["page"], body["name"])
    answers.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.replace(target.with_suffix(".prev"))
    body["received"] = datetime.now().isoformat(timespec="seconds")
    target.write_text(json.dumps(body, ensure_ascii=False, indent=1))
    return target


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, answers: Path, **kwargs):
        self.answers = answers
        super().__init__(*args, **kwargs)

    def _allowed(self) -> bool:
        if client_allowed(self.client_address[0]):
            return True
        self.send_error(403)
        return False

    def do_GET(self):
        if self._allowed():
            super().do_GET()

    def do_HEAD(self):
        if self._allowed():
            super().do_HEAD()

    def do_POST(self):
        if not self._allowed():
            return
        if not self.path.endswith("/save"):
            self.send_error(404)
            return
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 < size <= MAX_BODY:
            self.send_error(413)
            return
        try:
            store(self.answers, json.loads(self.rfile.read(size)))
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            self.send_error(400, str(error))
            return
        self.send_response(204)
        self.end_headers()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def list_directory(self, path):
        self.send_error(404)


def serve(www: Path, address: str, port: int) -> ThreadingHTTPServer:
    handler = partial(Handler, directory=str(www), answers=www.parent / "answers")
    return ThreadingHTTPServer((address, port), handler)


if __name__ == "__main__":
    www, address, port = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    server = serve(www, address, port)
    print(f"serving {www} on {address}:{port}", flush=True)
    server.serve_forever()
