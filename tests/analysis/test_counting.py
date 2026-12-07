import pandas as pd

from feedback_analytics.analysis.counting import (
    count_aspects,
    mention_rates,
    review_aspects,
)
from feedback_analytics.aspects.aspect_list import Aspect
from feedback_analytics.summary import read_summary, write_with_summary

ASPECTS = [
    Aspect("gameplay", "Gameplay", "-", "gameplay", has_sub_aspects=True),
    Aspect("combat", "Combat", "-", "gameplay"),
    Aspect("difficulty", "Difficulty", "-", "gameplay"),
    Aspect("graphics", "Graphics", "-", "graphics"),
    Aspect("sound", "Sound", "-", "sound", has_sub_aspects=True),
    Aspect("music", "Music", "-", "sound"),
]


def tags(rows):
    """(review, sentence, aspect, big aspect) -> a tags table."""
    return pd.DataFrame(
        [(1, r, s, a, b, [a], [a]) for r, s, a, b in rows],
        columns=[
            "app_id",
            "recommendationid",
            "sentence_index",
            "aspect",
            "big_aspect",
            "keywords",
            "terms",
        ],
    )


def as_tuples(table):
    return list(
        table[["recommendationid", "aspect", "level", "sentences"]].itertuples(
            index=False, name=None
        )
    )


def test_a_big_aspect_counts_its_sub_aspects_and_its_own_tags():
    table = tags(
        [
            ("r1", 0, "combat", "gameplay"),
            ("r1", 0, "difficulty", "gameplay"),  # same sentence: one for Gameplay
            ("r1", 1, "gameplay", "gameplay"),  # big aspect alone
            ("r1", 2, "combat", "gameplay"),
        ]
    )
    assert as_tuples(review_aspects(table, ASPECTS)) == [
        ("r1", "combat", "sub", 2),
        ("r1", "difficulty", "sub", 1),
        ("r1", "gameplay", "big", 3),
    ]


def test_an_aspect_without_sub_aspects_is_its_own_big_aspect():
    table = tags([("r1", 0, "graphics", "graphics")])
    assert as_tuples(review_aspects(table, ASPECTS)) == [("r1", "graphics", "big", 1)]


def test_one_vote_per_review_however_many_sentences():
    table = tags([("r1", i, "music", "sound") for i in range(5)])
    table = pd.concat([table, tags([("r2", 0, "music", "sound")])])
    rates = mention_rates(review_aspects(table, ASPECTS), ASPECTS, n_reviews=4)
    by_aspect = rates.set_index("aspect")
    assert by_aspect.loc["music", "reviews"] == 2
    assert by_aspect.loc["sound", "mention_rate"] == 0.5


def test_every_aspect_of_the_list_gets_a_rate_even_unmentioned():
    rates = mention_rates(review_aspects(tags([]), ASPECTS), ASPECTS, n_reviews=10)
    assert list(rates["aspect"]) == [a.id for a in ASPECTS]
    assert rates["mention_rate"].eq(0).all()


def test_count_aspects_uses_reviews_with_text_only(tmp_path):
    interim, processed = tmp_path / "interim", tmp_path / "processed"
    write_with_summary(
        tags([("r1", 0, "music", "sound")]),
        interim / "1" / "tags.parquet",
        {"tagger": "keywords abc"},
    )
    reviews = pd.DataFrame(
        {
            "recommendationid": ["r1", "r2", "r3"],
            "voted_up": [True, False, True],
            "no_usable_text": [False, False, True],
        }
    )
    (processed / "1").mkdir(parents=True)
    reviews.to_parquet(processed / "1" / "reviews.parquet")
    output = count_aspects(1, ASPECTS, interim, processed)
    summary = read_summary(output)
    assert (summary["reviews"], summary["reviews_mentioning_any"]) == (2, 1)
    assert summary["recommended_share"] == 0.5
    assert (
        pd.read_parquet(output).set_index("aspect").loc["music", "mention_rate"] == 0.5
    )
    assert (processed / "1" / "review_aspects.parquet").exists()


def test_doubtful_tags_are_left_out_unless_kept(tmp_path):
    interim, processed = tmp_path / "interim", tmp_path / "processed"
    table = tags([("r1", 0, "music", "sound"), ("r2", 0, "music", "sound")])
    table["doubtful_sense"] = [False, True]
    write_with_summary(table, interim / "1" / "tags.parquet", {"tagger": "k"})
    reviews = pd.DataFrame(
        {"recommendationid": ["r1", "r2"], "voted_up": True, "no_usable_text": False}
    )
    (processed / "1").mkdir(parents=True)
    reviews.to_parquet(processed / "1" / "reviews.parquet")

    def music_reviews(**options):
        output = count_aspects(1, ASPECTS, interim, processed, **options)
        return pd.read_parquet(output).set_index("aspect").loc["music", "reviews"]

    assert music_reviews() == 1
    assert music_reviews(keep_doubtful=True) == 2


def scored(rows):
    """(review, sentence, aspect, big aspect, score) -> a scores table."""
    table = tags([r[:4] for r in rows])
    return table.assign(score=[r[4] for r in rows], doubtful_sense=False)


def by_review_aspect(table):
    return {
        (r, a): (s, m)
        for r, a, s, m in table[
            ["recommendationid", "aspect", "score", "mixed"]
        ].itertuples(index=False, name=None)
    }


def test_a_review_scores_an_aspect_by_its_rounded_average_and_says_if_mixed():
    table = scored(
        [
            ("r1", 0, "combat", "gameplay", 2),
            ("r1", 1, "combat", "gameplay", -1),  # combat: +0.5 -> +1, mixed
            ("r1", 1, "difficulty", "gameplay", -2),  # gameplay: -1/3 -> 0, mixed
            ("r2", 0, "music", "sound", -1),
            ("r2", 1, "music", "sound", -2),  # -1.5 -> -2, not mixed
        ]
    )
    got = by_review_aspect(review_aspects(table, ASPECTS))
    assert got[("r1", "combat")] == (1, True)
    assert got[("r1", "difficulty")] == (-2, False)
    assert got[("r1", "gameplay")] == (0, True)
    assert got[("r2", "music")] == (-2, False)
    assert got[("r2", "sound")] == (-2, False)


def test_halves_round_away_from_zero():
    table = scored(
        [
            ("r1", 0, "music", "sound", 0),
            ("r1", 1, "music", "sound", -1),
            ("r2", 0, "music", "sound", 0),
            ("r2", 1, "music", "sound", 1),
        ]
    )
    got = by_review_aspect(review_aspects(table, ASPECTS))
    assert got[("r1", "music")][0] == -1
    assert got[("r2", "music")][0] == 1


def test_each_aspect_gets_its_average_and_the_share_at_each_level():
    table = scored(
        [
            ("r1", 0, "music", "sound", 2),
            ("r2", 0, "music", "sound", 2),
            ("r3", 0, "music", "sound", -1),
            ("r4", 0, "music", "sound", 1),
            ("r4", 1, "music", "sound", -1),  # 0, mixed
        ]
    )
    rates = mention_rates(review_aspects(table, ASPECTS), ASPECTS, n_reviews=8)
    music = rates.set_index("aspect").loc["music"]
    assert music["average_score"] == 0.75
    assert [music[f"share_{v}"] for v in (-2, -1, 0, 1, 2)] == [0, 0.25, 0.25, 0, 0.5]
    assert music["share_mixed"] == 0.25
    # Nobody mentions graphics: no average, not a 0.
    assert pd.isna(rates.set_index("aspect").loc["graphics", "average_score"])


def write_game(tmp_path, scores_from_these_tags=True):
    interim, processed = tmp_path / "interim", tmp_path / "processed"
    rows = [("r1", 0, "music", "sound", 2), ("r2", 0, "music", "sound", -1)]
    table = scored(rows)
    write_with_summary(
        table.drop(columns="score"), interim / "1" / "tags.parquet", {"tagger": "k"}
    )
    tags_at = read_summary(interim / "1" / "tags.parquet")["finished_at"]
    write_with_summary(
        table,
        interim / "1" / "scores.parquet",
        {"tags_finished_at": tags_at if scores_from_these_tags else "older"},
    )
    reviews = pd.DataFrame(
        {"recommendationid": ["r1", "r2"], "voted_up": True, "no_usable_text": False}
    )
    (processed / "1").mkdir(parents=True)
    reviews.to_parquet(processed / "1" / "reviews.parquet")
    return interim, processed


def test_count_aspects_adds_feelings_from_current_scores(tmp_path):
    output = count_aspects(1, ASPECTS, *write_game(tmp_path))
    music = pd.read_parquet(output).set_index("aspect").loc["music"]
    assert music["average_score"] == 0.5
    assert read_summary(output)["scores"].endswith("scores.parquet")


def test_count_aspects_ignores_scores_from_older_tags(tmp_path):
    interim, processed = write_game(tmp_path, scores_from_these_tags=False)
    output = count_aspects(1, ASPECTS, interim, processed)
    assert "average_score" not in pd.read_parquet(output).columns
    assert read_summary(output)["scores"] is None
