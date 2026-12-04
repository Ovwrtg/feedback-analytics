import numpy as np
import pandas as pd

from feedback_analytics.aspects.senses import (
    average_meanings,
    compare_games,
    keyword_sample,
    load_doubtful,
)
from feedback_analytics.summary import write_with_summary


def tags_and_sentences(keyword_lists):
    """One tag row per sentence, with these keywords; its sentence text."""
    n = len(keyword_lists)
    tags = pd.DataFrame(
        {
            "recommendationid": [f"r{i}" for i in range(n)],
            "sentence_index": 0,
            "keywords": keyword_lists,
        }
    )
    sentences = tags[["recommendationid", "sentence_index"]].assign(
        sentence=[f"sentence {i}" for i in range(n)]
    )
    return tags, sentences


def test_sample_keeps_keywords_used_often_enough_up_to_the_cap():
    tags, sentences = tags_and_sentences([["bugs"]] * 5 + [["queue"]] * 2)
    sample = keyword_sample(tags, sentences, per_keyword=3, min_uses=3, seed=0)
    assert set(sample["keyword"]) == {"bugs"}
    assert len(sample) == 3
    assert (sample["uses"] == 5).all()


def test_a_sentence_repeating_a_keyword_counts_once():
    tags, sentences = tags_and_sentences([["bugs", "bugs", "bugs"], ["bugs"]])
    sample = keyword_sample(tags, sentences, per_keyword=10, min_uses=1, seed=0)
    assert len(sample) == 2
    assert (sample["uses"] == 2).all()


def test_average_meanings_are_unit_length_per_keyword():
    sample = pd.DataFrame({"keyword": ["a", "a", "b"], "uses": [2, 2, 1]})
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [3.0, 4.0]])
    centres = average_meanings(sample, vectors)
    assert list(centres["keyword"]) == ["a", "b"]
    assert np.allclose(centres["centre"][0], [0.7071, 0.7071], atol=1e-4)
    assert np.allclose(centres["centre"][1], [0.6, 0.8])


def centres(vectors_by_game, keyword="bugs"):
    rows = []
    for app_id, vector in vectors_by_game.items():
        vector = np.asarray(vector, dtype=float)
        rows.append((app_id, keyword, 100, vector / np.linalg.norm(vector)))
    return pd.DataFrame(rows, columns=["app_id", "keyword", "uses", "centre"])


def test_a_game_whose_keyword_means_something_else_is_doubtful():
    usual = {g: [1.0, 0.05 * g, 0.0] for g in range(1, 6)}
    table = centres(usual | {6: [0.2, 0.0, 1.0]})
    verdicts = compare_games(table, min_other_games=4, doubtful_below=-0.15)
    assert list(verdicts.loc[verdicts["doubtful"], "app_id"]) == [6]
    assert (verdicts["other_games"] == 5).all()


def test_a_keyword_in_too_few_games_is_not_judged():
    table = centres({1: [1, 0], 2: [0, 1], 3: [1, 1]})
    assert compare_games(table, min_other_games=4, doubtful_below=-0.15).empty


def test_load_doubtful_gives_each_games_flagged_keywords(tmp_path):
    assert load_doubtful(tmp_path / "senses.parquet") == {}
    verdicts = pd.DataFrame(
        {
            "app_id": [1, 1, 2],
            "keyword": ["crashed", "queue", "bugs"],
            "doubtful": [True, False, False],
        }
    )
    write_with_summary(verdicts, tmp_path / "senses.parquet", {})
    assert load_doubtful(tmp_path / "senses.parquet") == {1: frozenset({"crashed"})}
