import json

import pandas as pd
import pytest

from feedback_analytics.evaluation.score_check import (
    check_scores,
    collect_labels,
    compare,
    measures,
    rated,
)


def item(sentence_id, *aspects):
    return {
        "id": sentence_id,
        "sentence": "never read",
        "aspects": [{"aspect": a, "terms": [a]} for a in aspects],
    }


def write_batch(root, name, shared, own, kind=None):
    batch = {"batch": name, "shared": shared, "own": own}
    if kind:
        batch["kind"] = kind
    (root / name).mkdir(parents=True)
    (root / name / "batch.json").write_text(json.dumps(batch))


def write_answers(answers, name, person, labels):
    answers.mkdir(exist_ok=True)
    state = {"name": person, "labels": labels, "added": {}}
    (answers / f"{name}__{person}.json").write_text(json.dumps({"state": state}))


@pytest.fixture
def dirs(tmp_path):
    labelling, answers = tmp_path / "labelling", tmp_path / "answers"
    write_batch(
        labelling,
        "b1",
        shared=[item("1:10:0", "story", "servers")],
        own={"ann": [item("1:11:2", "combat")], "bo": [item("2:20:0", "price")]},
    )
    write_answers(
        answers,
        "b1",
        "ann",
        {
            "1:10:0": {"story": "2", "servers": "-1"},
            "1:11:2": {"combat": "off", "graphics": "1"},  # graphics added by her
        },
    )
    write_answers(
        answers,
        "b1",
        "bo",
        {"1:10:0": {"story": "1", "servers": "-1"}, "2:20:0": {"price": "skip"}},
    )
    # Another kind of batch is left out.
    write_batch(labelling, "a1", shared=[item("3:30:0")], own={}, kind="aspects")
    write_answers(answers, "a1", "ann", {"3:30:0": {"story": "1"}})
    return labelling, answers


def test_collect_labels_keeps_ids_and_labels_only(dirs):
    labels = collect_labels(*dirs)
    assert list(labels.columns) == [
        "batch",
        "person",
        "set",
        "sentence_id",
        "aspect",
        "tagged",
        "label",
    ]
    assert set(labels["batch"]) == {"b1"}
    rows = labels.set_index(["person", "sentence_id", "aspect"])
    assert rows.loc[("ann", "1:10:0", "story")].tolist() == ["b1", "shared", True, "2"]
    assert rows.loc[("ann", "1:11:2", "graphics")].tolist() == ["b1", "own", False, "1"]
    assert rows.loc[("bo", "2:20:0", "price"), "label"] == "skip"


def scores_table(rows):
    return pd.DataFrame(
        rows,
        columns=["app_id", "recommendationid", "sentence_index", "aspect", "score"],
    )


SCORES = scores_table(
    [
        (1, "10", 0, "story", 1),
        (1, "10", 0, "servers", -2),
        (1, "11", 2, "combat", 0),
        (2, "20", 0, "price", 0),
    ]
)


def test_rated_keeps_levels_on_tagged_aspects_with_their_score(dirs):
    pairs = rated(collect_labels(*dirs), SCORES)
    got = pairs[["person", "aspect", "label", "score"]].values.tolist()
    assert sorted(got) == [
        ["ann", "servers", -1, -2],
        ["ann", "story", 2, 1],
        ["bo", "servers", -1, -2],
        ["bo", "story", 1, 1],
    ]


def test_rated_refuses_labels_without_a_score(dirs):
    with pytest.raises(ValueError, match="no score"):
        rated(collect_labels(*dirs), SCORES.iloc[1:])


def test_measures_splits_direction_from_strength():
    pairs = pd.DataFrame({"label": [2, 1, -2, 0, 1, -1], "score": [1, 1, -2, 0, -1, 0]})
    m = measures(pairs)
    assert m["pairs"] == 6
    assert m["direction_right"] == round(4 / 6, 3)
    assert m["opposite"] == round(1 / 6, 3)
    # Same side on 3 pairs (2/1, 1/1, -2/-2): strength right on 2 of them.
    assert m["strength_right"] == round(2 / 3, 3)
    assert m["exact"] == 0.5
    assert m["mae"] == round(4 / 6, 3)


def test_compare_reports_people_wrong_tags_and_agreement(dirs):
    report = compare(collect_labels(*dirs), SCORES)
    assert report["by_person"]["ann"]["pairs"] == 2
    assert report["by_batch_and_person"]["b1 bo"]["direction_right"] == 1.0
    # ann: 3 tagged labels, one "off"; bo's skip doesn't count.
    assert report["wrong_tags"] == {"ann": round(1 / 3, 3), "bo": 0.0}
    agreement = report["people"]["b1: ann vs bo"]
    assert agreement["pairs"] == 2
    assert agreement["direction_right"] == 1.0
    assert agreement["exact"] == 0.5


def test_collect_labels_replaces_names_by_their_codes(dirs):
    labels = collect_labels(*dirs, aliases={"bo": "labeller2"})
    assert set(labels["person"]) == {"ann", "labeller2"}


def test_check_scores_writes_labels_and_report(dirs, tmp_path):
    for app_id in (1, 2):
        game = tmp_path / "interim" / str(app_id)
        game.mkdir(parents=True)
        SCORES[SCORES["app_id"] == app_id].to_parquet(game / "scores.parquet")
    labels_out = tmp_path / "eval" / "labels.csv"
    report_out = tmp_path / "eval" / "report.json"
    (dirs[0] / "aliases.json").write_text(json.dumps({"ann": "labeller3"}))
    check_scores(*dirs, tmp_path / "interim", labels_out, report_out)
    written = pd.read_csv(labels_out, dtype=str)
    assert "ann" not in set(written["person"])
    assert "ann" not in report_out.read_text()
    assert "sentence" not in written.columns
    assert len(written) == 7
    assert json.loads(report_out.read_text())["by_person"]["bo"]["pairs"] == 2
