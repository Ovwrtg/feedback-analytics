import json
import re

from feedback_analytics.aspects.aspect_list import Aspect
from feedback_analytics.evaluation.label_page import aspect_overview, build_page

ASPECTS = [
    Aspect("gameplay", "Gameplay", "how it plays", "gameplay", True),
    Aspect("combat", "Combat", "fighting", "gameplay"),
    Aspect("graphics", "Graphics", "how it looks", "graphics"),
]
ITEM = {
    "id": "1:a:0",
    "game": "Game",
    "length": "short",
    "sentence": "Combat is great </script><b>",
    "aspects": [{"aspect": "combat", "name": "Gameplay › Combat", "terms": ["Combat"]}],
}


def items_in(html: str) -> list[dict]:
    found = re.search(r"const ITEMS = (\[.*?\]);[^\n]*\n", html).group(1)
    return json.loads(found.replace("<\\/", "</"))


def test_overview_nests_sub_aspects_under_their_big_aspect():
    assert aspect_overview(ASPECTS) == [
        {
            "id": "gameplay",
            "name": "Gameplay",
            "description": "how it plays",
            "subs": [{"id": "combat", "name": "Combat", "description": "fighting"}],
        },
        {
            "id": "graphics",
            "name": "Graphics",
            "description": "how it looks",
            "subs": [],
        },
    ]


def test_page_holds_the_items_and_cannot_be_broken_by_review_text():
    html = build_page("batch1", "ana", [ITEM], ASPECTS)
    assert "__ITEMS__" not in html and "__PERSON__" not in html
    assert html.count("</script>") == 1  # the review's "</script>" is escaped
    items = items_in(html)
    assert items == [{k: ITEM[k] for k in ("id", "game", "sentence", "aspects")}]
    assert 'const PERSON = "ana";' in html


def test_aspects_page_hides_the_tags():
    html = build_page("aspects1", "ana", [ITEM], ASPECTS, kind="aspects")
    assert items_in(html) == [{k: ITEM[k] for k in ("id", "game", "sentence")}]
    assert "Gameplay › Combat" not in html.split("const ITEMS")[1].split(";")[0]
