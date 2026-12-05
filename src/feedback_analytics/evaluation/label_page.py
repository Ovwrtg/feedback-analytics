"""The scoring page one person labels on: one sentence per screen, every aspect
it was tagged with, five levels plus "Not about this" and "Skip".

One self-contained HTML file per person (label_page.html with the sentences
filled in), made for phones. Answers are kept in the browser and sent to the
labelling server (label_server.py) a moment after each tap. Holds review text,
so pages stay in ``data/`` and on the home server, never committed.
"""

import json
from pathlib import Path

from feedback_analytics.aspects.aspect_list import Aspect

TEMPLATE = Path(__file__).with_name("label_page.html")


def _js(value) -> str:
    """A value as JavaScript, safe inside a <script> element."""
    return json.dumps(value, ensure_ascii=False).replace("</", "<\\/")


def aspect_overview(aspects: list[Aspect]) -> list[dict]:
    """The big aspects with their sub-aspects, for the page's "Aspects" panel
    and for adding an aspect the tagger missed."""
    return [
        {
            "id": big.id,
            "name": big.name,
            "description": big.description,
            "subs": [
                {"id": sub.id, "name": sub.name, "description": sub.description}
                for sub in aspects
                if sub.is_sub_aspect and sub.big_aspect == big.id
            ],
        }
        for big in aspects
        if not big.is_sub_aspect
    ]


def build_page(page: str, person: str, items: list[dict], aspects: list[Aspect]) -> str:
    """The page for ``person``: their items in order, saved under ``page``."""
    fields = {
        "__PAGE__": _js(page),
        "__PERSON__": _js(person),
        "__ITEMS__": _js(
            [
                {k: item[k] for k in ("id", "game", "sentence", "aspects")}
                for item in items
            ]
        ),
        "__ASPECTS__": _js(aspect_overview(aspects)),
    }
    html = TEMPLATE.read_text()
    for placeholder, value in fields.items():
        if html.count(placeholder) != 1:
            raise ValueError(f"{placeholder} must appear once in {TEMPLATE.name}")
        html = html.replace(placeholder, value)
    return html
