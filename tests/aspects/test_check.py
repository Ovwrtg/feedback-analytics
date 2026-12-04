import numpy as np
import pandas as pd
import pytest

from feedback_analytics.aspects.aspect_list import Aspect
from feedback_analytics.aspects.check import (
    VERDICT,
    agreement,
    distinct_wordings,
    group_centres,
    load_check_settings,
    pick_examples,
    sample_wordings,
    sort_groups,
    tightness,
)

ASPECTS = [
    Aspect("combat", "Combat", "fighting", "gameplay"),
    Aspect("controls", "Controls", "keybinds", "gameplay"),
    Aspect("graphics", "Graphics", "visuals", "graphics"),
]


def sentences(app_id, texts):
    return pd.DataFrame({"app_id": app_id, "sentence": texts})


def test_distinct_wordings_ignore_case_and_outer_spaces():
    table = sentences(1, ["Game is trash", "game is trash ", "Great combat"])
    wordings = distinct_wordings(table)
    assert wordings["sentence"].tolist() == ["Game is trash", "Great combat"]
    assert wordings["times_written"].tolist() == [2, 1]
    assert (wordings["app_id"] == 1).all()


def test_sample_takes_the_same_number_from_every_game():
    table = pd.concat(
        [
            sentences(1, [f"a{i}" for i in range(50)]),
            sentences(2, [f"b{i}" for i in range(20)]),
            sentences(3, ["c", "c", "d"]),  # fewer wordings than asked for
        ]
    )
    sample = sample_wordings(table, per_game=10, seed=0)
    assert sample["app_id"].value_counts().to_dict() == {1: 10, 2: 10, 3: 2}


def test_sample_is_the_same_with_the_same_seed():
    table = sentences(1, [f"s{i}" for i in range(100)])
    first = sample_wordings(table, per_game=10, seed=7)
    again = sample_wordings(table, per_game=10, seed=7)
    other = sample_wordings(table, per_game=10, seed=8)
    assert first["sentence"].tolist() == again["sentence"].tolist()
    assert first["sentence"].tolist() != other["sentence"].tolist()


def test_group_centres_leave_out_unassigned_and_have_length_one():
    vectors = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
    ids, centres = group_centres(vectors, np.array([0, 0, 1, -1]))
    assert ids.tolist() == [0, 1]
    np.testing.assert_allclose(centres, [[1, 0], [0, 1]])


def similarity(**groups):
    """Rows of similarity to combat, controls, graphics and the verdict."""
    columns = ["combat", "controls", "graphics", VERDICT]
    return pd.DataFrame(groups.values(), index=range(len(groups)), columns=columns)


def kinds(table):
    return table["kind"].tolist()


def test_groups_are_sorted_into_the_four_kinds():
    table = sort_groups(
        similarity(
            covered=[0.70, 0.40, 0.30, 0.20],
            split=[0.60, 0.58, 0.30, 0.20],
            gap=[0.30, 0.25, 0.20, 0.20],
            verdict=[0.40, 0.30, 0.30, 0.60],
        ),
        ASPECTS,
        gap_below=0.35,
        split_within=0.03,
        verdict_margin=0.10,
    )
    assert kinds(table) == ["covered", "split", "gap", "verdict"]
    assert table.loc[1, ["nearest", "second"]].tolist() == ["combat", "controls"]
    assert table.loc[1, "same_big_aspect"]


def test_a_group_nearest_the_verdict_but_not_close_to_it_is_a_gap():
    table = sort_groups(
        similarity(weak=[0.20, 0.10, 0.10, 0.30]), ASPECTS, 0.35, 0.03, 0.10
    )
    assert kinds(table) == ["gap"]


def test_a_group_nearest_the_verdict_with_an_aspect_close_is_near_verdict():
    table = sort_groups(
        similarity(g=[0.50, 0.20, 0.20, 0.55]), ASPECTS, 0.35, 0.03, 0.10
    )
    assert kinds(table) == ["near_verdict"]
    assert table.loc[0, "nearest"] == "combat"


def test_a_split_across_big_aspects_is_marked():
    table = sort_groups(
        similarity(g=[0.60, 0.20, 0.59, 0.10]), ASPECTS, 0.35, 0.03, 0.10
    )
    assert kinds(table) == ["split"]
    assert not table.loc[0, "same_big_aspect"]


def test_examples_are_the_most_central_then_random_ones():
    texts = pd.Series([f"s{i}" for i in range(10)])
    centre = np.array([1.0, 0.0])
    # s0 is the closest to the centre, s9 the farthest
    vectors = np.array([[1 - i / 10, i / 10] for i in range(10)])
    examples = pick_examples(texts, vectors, centre, np.random.default_rng(0))
    assert examples[:5] == ["s0", "s1", "s2", "s3", "s4"]
    assert len(examples) == 8
    assert set(examples[5:]) <= {"s5", "s6", "s7", "s8", "s9"}


@pytest.mark.parametrize("key", ["gap_below", "split_within", "min_group_share"])
def test_real_check_settings_load(key):
    # Guards config/aspects/check.yaml itself against typos
    settings = load_check_settings()
    assert len(settings.games) == 10
    assert getattr(settings, key) > 0


def test_minimum_group_size_follows_the_sample():
    settings = load_check_settings()
    share = settings.min_group_share
    assert settings.min_group_size(300_000) == round(share * 300_000)
    assert settings.min_group_size(10) == 2  # never below two


def test_tightness_is_one_for_groups_of_identical_sentences():
    vectors = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [0.6, 0.8]])
    assert tightness(vectors, np.array([0, 0, 1, 1, -1])) == pytest.approx(1)
    assert tightness(vectors, np.array([0, 0, 0, 0, -1])) == pytest.approx(0.7071, 1e-3)


def test_agreement_ignores_sentences_either_grouping_left_out():
    pytest.importorskip("sklearn")
    first = np.array([0, 0, 1, 1, -1, 2])
    same_with_other_numbers = np.array([5, 5, 7, 7, 3, -1])
    assert agreement(first, same_with_other_numbers) == pytest.approx(1)
