import pandas as pd
import pytest

from feedback_analytics.aspects.aspect_list import Aspect, load_aspects
from feedback_analytics.aspects.tagging import (
    Tagger,
    load_keywords,
    tag_sentences,
    tag_table,
)
from feedback_analytics.summary import read_summary, write_with_summary

ASPECTS = [
    Aspect("gameplay", "Gameplay", "-", "gameplay", has_sub_aspects=True),
    Aspect("combat", "Combat", "-", "gameplay"),
    Aspect("customisation", "Customisation", "-", "gameplay"),
    Aspect("story_world", "Story and world", "-", "story_world", True),
    Aspect("story", "Story", "-", "story_world"),
    Aspect("graphics", "Graphics", "-", "graphics"),
    Aspect("sound", "Sound", "-", "sound", has_sub_aspects=True),
    Aspect("music", "Music", "-", "sound"),
    Aspect("multiplayer", "Multiplayer", "-", "multiplayer", True),
    Aspect("coop", "Co-op", "-", "multiplayer"),
    Aspect("performance", "Performance", "-", "performance_bugs"),
    Aspect("bugs", "Bugs", "-", "performance_bugs"),
]

KEYWORDS_YAML = """
ignore:
  - long story short
  - work of art
keywords:
  gameplay: [game play]
  combat: [combat, boss, bosses]
  customisation: [character creation]
  story: [story, character, ending]
  graphics: [graphics, art]
  music: [music]
  multiplayer: [multi player]
  coop: [co op]
  performance: [stutter*, frames]
  bugs: [bugs, doesn't work]
"""


@pytest.fixture
def tagger(tmp_path):
    path = tmp_path / "keywords.yaml"
    path.write_text(KEYWORDS_YAML)
    return Tagger(ASPECTS, load_keywords(ASPECTS, path))


def aspects_of(tagger, sentence):
    return sorted(tagger.tag(sentence))


def test_a_sentence_gets_every_aspect_it_names(tagger):
    assert aspects_of(tagger, "Great story, music and graphics") == [
        "graphics",
        "music",
        "story",
    ]


def test_a_sentence_can_get_no_aspect(tagger):
    assert aspects_of(tagger, "10/10 would recommend") == []


def test_a_big_aspect_alone_only_without_its_sub_aspects(tagger):
    assert aspects_of(tagger, "Great gameplay") == ["gameplay"]
    assert aspects_of(tagger, "Great gameplay and combat") == ["combat"]
    # Another big aspect's sub-aspect doesn't hide it.
    assert aspects_of(tagger, "Great gameplay and music") == ["gameplay", "music"]


def test_spaces_match_hyphens_or_nothing(tagger):
    for sentence in ["Co-op is fun", "coop is fun", "co op is fun"]:
        assert aspects_of(tagger, sentence) == ["coop"]
    assert aspects_of(tagger, "bad multiplayer") == ["multiplayer"]


def test_the_longest_keyword_wins(tagger):
    assert tagger.tag("The character creation is deep") == {
        "customisation": [("character creation", "character creation")]
    }


def test_whole_words_only(tagger):
    assert aspects_of(tagger, "I started it yesterday") == []  # not "art"
    assert aspects_of(tagger, "Debugs nothing") == []  # not "bugs"


def test_not_right_after_a_hyphen(tagger):
    assert aspects_of(tagger, "A never-ending game") == []
    assert aspects_of(tagger, "You get i-frames late") == []
    assert aspects_of(tagger, "The ending is sad") == ["story"]


def test_apostrophes_are_optional(tagger):
    assert aspects_of(tagger, "the controller doesnt work") == ["bugs"]
    assert aspects_of(tagger, "the controller doesn’t work") == ["bugs"]


def test_a_star_matches_any_ending(tagger):
    assert tagger.tag("Constant stuttering") == {
        "performance": [("stutter*", "stuttering")]
    }


def test_letters_whose_lower_case_differs(tagger):
    assert aspects_of(tagger, "GREAT GRAPHİCS") == ["graphics"]


def test_ignored_phrases_tag_nothing(tagger):
    assert aspects_of(tagger, "Long story short, buy it") == []
    assert aspects_of(tagger, "A work of art") == []
    assert aspects_of(tagger, "The art is lovely") == ["graphics"]


def test_every_keyword_and_the_text_as_written_are_kept(tagger):
    assert tagger.tag("The BOSS and the bosses") == {
        "combat": [("boss", "BOSS"), ("bosses", "bosses")]
    }


def test_keywords_for_unknown_aspects_are_refused(tmp_path):
    path = tmp_path / "keywords.yaml"
    path.write_text("keywords:\n  lore: [lore]\n")
    with pytest.raises(ValueError, match="lore"):
        load_keywords(ASPECTS, path)


def test_a_keyword_written_twice_is_refused(tmp_path):
    path = tmp_path / "keywords.yaml"
    path.write_text("keywords:\n  coop: [co op]\n  multiplayer: [coop]\n")
    with pytest.raises(ValueError, match="coop"):
        load_keywords(ASPECTS, path)


def test_the_real_keywords_file_fits_the_real_list():
    aspects = load_aspects()
    Tagger(aspects, load_keywords(aspects))


def sentences(texts):
    return pd.DataFrame(
        {
            "app_id": 1,
            "recommendationid": [f"r{i // 2}" for i in range(len(texts))],
            "sentence_index": [i % 2 for i in range(len(texts))],
            "sentence": texts,
        }
    )


def test_one_row_per_sentence_and_aspect(tagger):
    tags = tag_table(sentences(["Great story and music", "GG", "Bugs"]), tagger)
    assert list(
        tags[["recommendationid", "sentence_index", "aspect"]].itertuples(
            index=False, name=None
        )
    ) == [("r0", 0, "story"), ("r0", 0, "music"), ("r1", 0, "bugs")]
    assert list(tags["big_aspect"]) == ["story_world", "sound", "performance_bugs"]
    assert list(tags["terms"]) == [["story"], ["music"], ["Bugs"]]


def test_tag_sentences_writes_tags_and_summary(tagger, tmp_path):
    source = tmp_path / "1" / "sentences.parquet"
    write_with_summary(sentences(["Great story", "GG", "Combat"]), source, {})
    output = tag_sentences(1, tmp_path, tagger)
    assert len(pd.read_parquet(output)) == 2
    summary = read_summary(output)
    assert (summary["sentences"], summary["sentences_tagged"]) == (3, 2)
    assert (summary["reviews"], summary["reviews_tagged"]) == (2, 2)


def test_a_game_not_split_yet_is_skipped(tagger, tmp_path):
    assert tag_sentences(2, tmp_path, tagger) is None


def test_a_tag_is_doubtful_only_if_all_its_keywords_are(tagger):
    table = sentences(["Bosses everywhere", "The boss and the bosses", "Great music"])
    tags = tag_table(table, tagger, doubtful=frozenset({"bosses"}))
    assert list(tags["doubtful_sense"]) == [True, False, False]
