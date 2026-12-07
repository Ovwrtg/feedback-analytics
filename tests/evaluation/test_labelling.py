import json

import numpy as np
import pandas as pd
import pytest

from feedback_analytics.aspects.aspect_list import Aspect
from feedback_analytics.evaluation.labelling import (
    candidates,
    draw,
    length_of,
    make_batch,
    pages,
    tagged_shares,
    used_sentences,
    write_pages,
)

ASPECTS = [
    Aspect("gameplay", "Gameplay", "how it plays", "gameplay", True),
    Aspect("combat", "Combat", "fighting", "gameplay"),
    Aspect("graphics", "Graphics", "how it looks", "graphics"),
]


def words(n: int) -> str:
    return " ".join(["word"] * n)


def game_tables(n_sentences: int, n_words=lambda i: 5 + i % 40):
    sentences = pd.DataFrame(
        {
            "recommendationid": [f"r{i}" for i in range(n_sentences)],
            "sentence_index": 0,
            "sentence": [words(n_words(i)) for i in range(n_sentences)],
        }
    )
    tags = pd.DataFrame(
        {
            "recommendationid": [f"r{i}" for i in range(n_sentences)],
            "sentence_index": 0,
            "aspect": "combat",
            "terms": [["word"]] * n_sentences,
            "doubtful_sense": False,
        }
    )
    return sentences, tags


def test_lengths_follow_the_quartile_limits():
    assert list(length_of(pd.Series([1, 8, 9, 22, 23, 60, 61]))) == [
        "short",
        "short",
        "medium",
        "medium",
        "long",
        "long",
        None,
    ]


def test_candidates_drop_flagged_tags_long_and_used_sentences():
    sentences = pd.DataFrame(
        {
            "recommendationid": ["a", "b", "c", "d"],
            "sentence_index": 0,
            "sentence": [words(5), words(5), words(70), words(5)],
        }
    )
    tags = pd.DataFrame(
        {
            "recommendationid": ["a", "a", "b", "c", "d"],
            "sentence_index": 0,
            "aspect": ["combat", "graphics", "combat", "combat", "combat"],
            "terms": [["fight"], ["looks"], ["fight"], ["fight"], ["fight"]],
            "doubtful_sense": [False, False, True, False, False],
        }
    )
    rng = np.random.default_rng(0)
    table = candidates(sentences, tags, 7, "Game", ASPECTS, {"7:d:0"}, rng)
    # b: only a flagged tag; c: over 60 words; d: used before.
    assert list(table["id"]) == ["7:a:0"]
    assert table.iloc[0]["aspects"] == [
        {"aspect": "combat", "name": "Gameplay › Combat", "terms": ["fight"]},
        {"aspect": "graphics", "name": "Graphics", "terms": ["looks"]},
    ]


def pools(n_games=4, n_sentences=200):
    rng = np.random.default_rng(1)
    return {
        app_id: candidates(
            *game_tables(n_sentences), app_id, f"G{app_id}", ASPECTS, set(), rng
        )
        for app_id in range(1, n_games + 1)
    }


def test_draw_spreads_games_and_lengths_and_reaches_the_target():
    items = draw(pools(), 80, np.random.default_rng(2), set())
    assert sum(len(item["aspects"]) for item in items) == 80
    per_game = pd.Series([item["game"] for item in items]).value_counts()
    assert per_game.max() - per_game.min() <= 1
    lengths = pd.Series([item["length"] for item in items]).value_counts()
    assert lengths["medium"] == 40 and lengths["short"] == 20 and lengths["long"] == 20


def test_batch_sets_never_share_a_sentence_and_pages_start_with_the_shared_set():
    batch = make_batch(pools(), ["ana", "ben"], 20, 30, np.random.default_rng(3), "b1")
    ids = [
        item["id"]
        for items in [batch["shared"], *batch["own"].values()]
        for item in items
    ]
    assert len(ids) == len(set(ids))
    page = pages(batch)["ben"]
    assert page[: len(batch["shared"])] == batch["shared"]
    assert page[len(batch["shared"]) :] == batch["own"]["ben"]


def test_draw_says_when_there_is_not_enough_left():
    small = {
        1: candidates(*game_tables(5), 1, "G", ASPECTS, set(), np.random.default_rng(0))
    }
    with pytest.raises(ValueError, match="only 5 pairs"):
        draw(small, 10, np.random.default_rng(0), set())


def test_used_sentences_reads_batches_and_the_draft(tmp_path):
    (tmp_path / "draft").mkdir()
    (tmp_path / "draft" / "sample.json").write_text(json.dumps([{"id": "1:a:0"}]))
    (tmp_path / "b1").mkdir()
    (tmp_path / "b1" / "batch.json").write_text(
        json.dumps({"shared": [{"id": "1:b:0"}], "own": {"ana": [{"id": "1:c:2"}]}})
    )
    assert used_sentences(tmp_path) == {"1:a:0", "1:b:0", "1:c:2"}


def test_rebuilt_pages_keep_the_same_sentences_in_the_same_order(tmp_path):
    batch = make_batch(pools(), ["ana"], 10, 10, np.random.default_rng(4), "b1")
    (tmp_path / "b1").mkdir()
    (tmp_path / "b1" / "batch.json").write_text(json.dumps(batch))
    first = write_pages("b1", ASPECTS, tmp_path)[0].read_text()
    second = write_pages("b1", ASPECTS, tmp_path)[0].read_text()
    assert first == second
    order = [item["id"] for item in pages(batch)["ana"]]
    assert [first.index(f'"id": "{i}"') for i in order] == sorted(
        first.index(f'"id": "{i}"') for i in order
    )


def test_aspects_candidates_include_untagged_sentences_without_their_tags():
    sentences = pd.DataFrame(
        {
            "recommendationid": ["a", "b", "c"],
            "sentence_index": 0,
            "sentence": [words(5), words(5), words(30)],
        }
    )
    tags = pd.DataFrame(
        {
            "recommendationid": ["a", "b"],
            "sentence_index": 0,
            "aspect": ["combat", "combat"],
            "terms": [["fight"], ["fight"]],
            "doubtful_sense": [False, True],
        }
    )
    rng = np.random.default_rng(0)
    table = candidates(sentences, tags, 7, "G", ASPECTS, set(), rng, untagged=True)
    by_id = table.set_index("id")
    # b's only tag was flagged, so it counts as untagged.
    assert by_id["tagged"].to_dict() == {"7:a:0": True, "7:b:0": False, "7:c:0": False}
    assert by_id.loc["7:c:0", "stratum"] == "long, untagged"
    assert by_id.loc["7:b:0", "aspects"] == []


def test_aspects_batch_counts_sentences_and_is_half_tagged():
    rng = np.random.default_rng(5)
    half_tagged = {}
    for app_id in (1, 2, 3):
        sentences, tags = game_tables(200)
        tags = tags[tags.index % 2 == 0]
        half_tagged[app_id] = candidates(
            sentences, tags, app_id, f"G{app_id}", ASPECTS, set(), rng, untagged=True
        )
    assert sum(tagged_shares().values()) == pytest.approx(1)
    batch = make_batch(half_tagged, ["ana"], 0, 80, rng, "a1", kind="aspects")
    items = batch["own"]["ana"]
    assert len(items) == 80
    assert sum(item["tagged"] for item in items) == 40
    lengths = pd.Series([item["length"] for item in items]).value_counts()
    assert lengths["medium"] == 40 and lengths["short"] == 20 and lengths["long"] == 20
