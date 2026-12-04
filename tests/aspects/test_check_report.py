import pandas as pd

from feedback_analytics.aspects.aspect_list import Aspect
from feedback_analytics.aspects.check_report import build_report, describe_games

ASPECTS = [
    Aspect("gameplay", "Gameplay", "how it plays", "gameplay", has_sub_aspects=True),
    Aspect("combat", "Combat", "fighting", "gameplay"),
    Aspect("graphics", "Graphics", "visuals", "graphics"),
]


def group(number, kind, nearest="combat", second="graphics", examples=None):
    return {
        "group": number,
        "kind": kind,
        "nearest": nearest,
        "nearest_similarity": 0.5,
        "second": second,
        "second_similarity": 0.4,
        "verdict_similarity": 0.1,
        "same_big_aspect": False,
        "sentences": 200,
        "times_written": 300 - number,
        "top_words": ["fishing", "rod"],
        "examples": examples or ["an example"],
    }


def report(groups):
    sentences = pd.DataFrame(
        {"app_id": [1, 1, 2, 2], "group": [0, 1, 1, -1], "sentence": list("abcd")}
    )
    summary = {
        "settings": {
            "sample_per_game": 2,
            "games": [1, 2],
            "gap_below": 0.35,
            "split_within": 0.03,
            "verdict_margin": 0.10,
            "map_per_group": 100,
        },
        "aspects_compared": ["combat", "graphics"],
        "sentences": 4,
        "groups": len(groups),
        "unassigned_share": 0.25,
        "kinds": {},
    }
    return build_report(
        pd.DataFrame(groups), sentences, ASPECTS, {1: "Valheim", 2: "Terraria"}, summary
    )


def test_gaps_come_before_splits_and_covered_groups():
    page = report([group(0, "covered"), group(1, "gap")])
    assert page.index("Group 1 ·") < page.index("<h2>Splits")
    assert "Group 0 ·" not in page  # covered groups are a table row, not a card


def test_review_text_is_escaped():
    page = report([group(0, "gap", examples=["<script>alert(1)</script>"])])
    assert "<script>alert" not in page
    assert "&lt;script&gt;" in page


def test_parts_are_shown_with_their_big_aspect():
    page = report([group(0, "gap")])
    assert "Gameplay › Combat" in page


def test_aspects_no_group_is_nearest_to_are_listed():
    page = report([group(0, "gap", nearest="combat")])
    lonely = page[page.index("Aspects no group") : page.index("<h2>Covered")]
    assert "<li>Graphics</li>" in lonely
    assert "Combat" not in lonely


def test_games_below_the_share_are_left_out():
    shares = pd.Series({1: 0.9, 2: 0.07, 3: 0.03})
    text = describe_games(shares, {1: "Valheim", 2: "Terraria"})
    assert text == "in 2 of 3 games: Valheim 90%, Terraria 7%"


def test_groups_near_the_verdict_get_cards_of_their_own():
    page = report([group(1, "near_verdict")])
    section = page[
        page.index("<h2>Near the general verdict") : page.index("<h2>Mostly one")
    ]
    assert "Group 1 ·" in section


def test_groups_of_mostly_one_game_get_their_own_section():
    # group 0's sentences are all from game 1, group 1's from two games
    page = report([group(0, "gap"), group(1, "gap")])
    gaps = page[page.index("<h2>Gaps") : page.index("<h2>Splits")]
    own = page[page.index("<h2>Mostly one game") : page.index("Aspects no group")]
    assert "Group 1 ·" in gaps and "Group 0 ·" not in gaps
    assert "Group 0 ·" in own


def test_every_group_gets_a_decision_box():
    page = report([group(0, "covered"), group(1, "gap"), group(2, "verdict")])
    for number in range(3):
        assert f'class="decision" data-group="{number}"' in page


def test_page_data_cannot_close_the_script():
    page = report([group(0, "gap")])
    script = page[page.index("const RUN") :]
    assert "</script>" not in script[: script.index(";")]
