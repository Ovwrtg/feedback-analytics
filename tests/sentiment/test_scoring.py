import json

import numpy as np
import pandas as pd
import pytest
import spacy

from feedback_analytics.sentiment.scoring import (
    DIRECTIONS,
    PartFinder,
    combine,
    find_span,
    length_batches,
    score_table,
    score_tags,
    sentence_parts,
)
from feedback_analytics.summary import read_summary, summary_path, write_with_summary


@pytest.fixture(scope="module")
def nlp():
    return spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])


@pytest.fixture(scope="module")
def finder():
    with PartFinder(workers=1) as f:
        yield f


def parts_of(nlp, sentence, *tag_terms):
    return sentence_parts(nlp(sentence), [list(t) for t in tag_terms])


# --- Finding the tagged word ----------------------------------------------------


def test_find_span_matches_whole_words_only():
    assert find_span("Start the art mode", "art") == (10, 13)
    assert find_span("I liked the ART", "art") == (12, 15)


def test_find_span_skips_words_after_a_hyphen_like_the_tagger():
    # "i-frames" is not "frames" for the tagger; the later "frames" is the tag.
    assert find_span("Good i-frames, low frames", "frames") == (19, 25)


def test_find_span_is_none_when_the_word_is_missing():
    assert find_span("Nothing here", "story") is None


# --- The part of a sentence about one aspect ----------------------------------


def test_two_aspects_joined_by_but_get_a_part_each(nlp):
    parts = parts_of(
        nlp, "The story is great, but the servers are awful.", ["story"], ["servers"]
    )
    assert parts == ["The story is great", "the servers are awful"]


def test_a_dependent_clause_holding_another_aspect_is_cut(nlp):
    parts = parts_of(
        nlp,
        "While the graphics are stunning, the performance is terrible on my PC.",
        ["graphics"],
        ["performance"],
    )
    assert parts == [
        "the graphics are stunning",
        "the performance is terrible on my PC",
    ]


def test_a_list_too_short_to_judge_gets_the_whole_sentence(nlp):
    sentence = "Great story, music and graphics."
    assert parts_of(nlp, sentence, ["story"], ["music"], ["graphics"]) == [sentence] * 3


def test_a_side_remark_is_cut_off(nlp):
    assert parts_of(nlp, "The servers are okay I guess.", ["servers"]) == [
        "The servers are okay"
    ]


def test_a_to_phrase_is_not_cut_off_as_a_clause(nlp):
    sentence = "Failing to time your dodge is extremely punishing."
    assert parts_of(nlp, sentence, ["dodge"]) == [sentence]


def test_a_tag_whose_word_is_not_found_gets_the_whole_sentence(nlp):
    sentence = "The story is great, but the servers are awful."
    assert parts_of(nlp, sentence, ["ending"])[0] == sentence


# --- The score rule (D22) ---------------------------------------------------------


def test_combine_takes_direction_from_one_model_and_strength_from_the_stars():
    direction = np.array(
        ["positive", "positive", "neutral", "neutral", "negative", "negative"]
    )
    stars = np.array([5, 4, 5, 1, 2, 1])
    assert combine(direction, stars).tolist() == [2, 1, 0, 0, -1, -2]


# --- Scoring a table --------------------------------------------------------------


class FakeModels:
    """Bad about servers, good about the rest; 5 stars for "great", 1 for
    "awful", 3 otherwise. Records what it was asked."""

    names = {"aspect_model": "fake-aspect", "sentence_model": "fake-sentence"}

    def __init__(self):
        self.pairs = []
        self.texts = []

    def directions(self, sentences, terms):
        self.pairs += list(zip(sentences, terms, strict=True))
        out = np.zeros((len(terms), 3), dtype=np.float32)
        for i, term in enumerate(terms):
            out[i, 0 if term.lower() == "servers" else 2] = 0.9
            out[i, 1] = 0.1
        return out

    def stars(self, texts):
        self.texts += texts
        out = np.full((len(texts), 5), 0.05, dtype=np.float32)
        for i, text in enumerate(texts):
            star = 5 if "great" in text else 1 if "awful" in text else 3
            out[i, star - 1] = 0.8
        return out


def tables(app_id=1):
    sentences = pd.DataFrame(
        {
            "app_id": app_id,
            "recommendationid": ["10", "10", "11"],
            "sentence_index": [0, 1, 0],
            "sentence": [
                "The story is great, but the servers are awful.",
                "No aspect here.",
                "The servers are okay.",
            ],
        }
    )
    tags = pd.DataFrame(
        {
            "app_id": app_id,
            "recommendationid": ["11", "10", "10"],
            "sentence_index": [0, 0, 0],
            "aspect": ["servers", "servers", "story"],
            "big_aspect": ["multiplayer", "multiplayer", "story_world"],
            "keywords": [["servers"], ["servers"], ["story"]],
            "terms": [["servers"], ["servers"], ["story"]],
            "doubtful_sense": [False, False, True],
        }
    )
    return tags, sentences


def test_score_table_gives_each_tag_a_part_probabilities_and_a_score(finder):
    tags, sentences = tables()
    scores = score_table(tags, sentences, FakeModels(), finder)
    assert scores[["recommendationid", "aspect", "part", "score"]].values.tolist() == [
        ["10", "servers", "the servers are awful", -2],
        ["10", "story", "The story is great", 2],
        ["11", "servers", "The servers are okay.", -1],
    ]
    assert scores["whole_sentence"].tolist() == [False, False, True]
    assert scores["doubtful_sense"].tolist() == [False, True, False]
    probs = scores[[f"p_{d}" for d in DIRECTIONS]].sum(axis=1)
    assert np.allclose(probs, 1.0)
    assert scores["stars"].tolist() == [1, 5, 3]


def test_score_table_asks_each_distinct_pair_and_part_once(finder):
    tags, sentences = tables()
    tags = pd.concat([tags, tags.assign(app_id=2)], ignore_index=True)
    sentences = pd.concat([sentences, sentences.assign(app_id=2)], ignore_index=True)
    models = FakeModels()
    scores = score_table(tags, sentences, models, finder)
    assert len(scores) == 6
    assert len(models.pairs) == len(set(models.pairs)) == 3
    assert len(models.texts) == len(set(models.texts)) == 3


def test_score_table_refuses_tags_without_their_sentence(finder):
    tags, sentences = tables()
    with pytest.raises(ValueError, match="sentence is missing"):
        score_table(tags, sentences.iloc[1:], FakeModels(), finder)


# --- Scoring a game on disk -------------------------------------------------------


def write_game(root, app_id=1):
    tags, sentences = tables(app_id)
    game = root / str(app_id)
    write_with_summary(sentences, game / "sentences.parquet", {})
    write_with_summary(tags, game / "tags.parquet", {"tags": len(tags)})


def test_score_tags_writes_scores_and_a_summary(tmp_path, finder):
    write_game(tmp_path)
    output = score_tags(1, tmp_path, FakeModels(), finder)
    assert output == tmp_path / "1" / "scores.parquet"
    assert len(pd.read_parquet(output)) == 3
    summary = read_summary(output)
    assert summary["tags"] == 3
    assert summary["sentences"] == 2
    assert summary["scores"] == {"-2": 1, "-1": 1, "2": 1}
    assert summary["aspect_model"] == "fake-aspect"


def test_score_tags_skips_a_game_already_scored_from_the_same_tags(tmp_path, finder):
    write_game(tmp_path)
    score_tags(1, tmp_path, FakeModels(), finder)
    assert score_tags(1, tmp_path, FakeModels(), finder) is None
    assert score_tags(1, tmp_path, FakeModels(), finder, force=True) is not None


def test_score_tags_scores_again_after_the_game_is_tagged_again(tmp_path, finder):
    write_game(tmp_path)
    score_tags(1, tmp_path, FakeModels(), finder)
    tags_summary = summary_path(tmp_path / "1" / "tags.parquet")
    summary = json.loads(tags_summary.read_text())
    tags_summary.write_text(json.dumps(summary | {"finished_at": "later"}))
    assert score_tags(1, tmp_path, FakeModels(), finder) is not None


def test_score_tags_scores_again_with_another_model(tmp_path, finder):
    write_game(tmp_path)
    score_tags(1, tmp_path, FakeModels(), finder)
    other = FakeModels()
    other.names = other.names | {"aspect_model": "other"}
    assert score_tags(1, tmp_path, other, finder) is not None


def test_score_tags_skips_a_game_without_tags(tmp_path, finder):
    assert score_tags(1, tmp_path, FakeModels(), finder) is None


def test_length_batches_keeps_rows_times_longest_within_the_budget():
    lengths = [10] * 6 + [40] * 3 + [500]
    batches = length_batches(lengths, max_rows=4, budget=100)
    assert batches == [(0, 4), (4, 6), (6, 8), (8, 9), (9, 10)]
    for start, end in batches:
        assert end - start <= 4
        assert end - start == 1 or (end - start) * lengths[end - 1] <= 100
