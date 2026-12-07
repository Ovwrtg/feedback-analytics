"""Check step 6's scores against hand labels (D15, D22).

Hand labels come from the scoring batches (see ``labelling.py``): for each
tagged aspect of a sentence, a level from -2 to +2, "off" when the sentence
isn't about that aspect (a wrong tag) or "skip"; plus aspects the person added
because the tagger missed them.

``collect_labels`` turns the answer files into one table of IDs and labels
only, never text, so it can be committed to ``eval/labels/``. People's names
are replaced by the codes in ``aliases.json`` beside the batches (gitignored,
like the answer files, which are named after the people), e.g.
``{"anna": "labeller2"}``, so no real name reaches the repo. ``compare``
joins it with the scores and measures two things separately, because a
person's sense of strength drifts more than their sense of direction (my
"Loved"/"Hated" went from 31-42% of pairs in batch 1 to 18% in batch 2):

- **direction**: bad, neutral or good (the sign); accuracy and macro F1;
- **strength**: among pairs where model and person agree on good or bad,
  how often they also agree on strong (2) vs mild (1).

Plus exact agreement and the mean absolute error on the -2..+2 scale.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = ("-2", "-1", "0", "1", "2")
LABEL_COLUMNS = ["batch", "person", "set", "sentence_id", "aspect", "tagged", "label"]
KEY = ["app_id", "recommendationid", "sentence_index"]


def load_aliases(labelling_dir: Path) -> dict[str, str]:
    """Each labeller's code for public files; empty when there is no file."""
    path = labelling_dir / "aliases.json"
    return json.loads(path.read_text()) if path.exists() else {}


def collect_labels(
    labelling_dir: Path, answers_dir: Path, aliases: dict[str, str] | None = None
) -> pd.DataFrame:
    """Every label of every scoring batch's answer file (``<batch>__<person>
    .json`` in `answers_dir`), one row per (person, sentence, aspect), each
    person under their code in `aliases` if they have one."""
    aliases = aliases or {}
    rows = []
    for answers_file in sorted(answers_dir.glob("*__*.json")):
        batch_name, person = answers_file.stem.split("__", 1)
        batch_file = labelling_dir / batch_name / "batch.json"
        if not batch_file.exists():
            continue
        batch = json.loads(batch_file.read_text())
        if batch.get("kind", "score") != "score":
            continue
        items = {item["id"]: ("shared", item) for item in batch["shared"]}
        for item in batch["own"].get(person, []):
            items[item["id"]] = ("own", item)
        state = json.loads(answers_file.read_text())["state"]
        for sentence_id, labels in state["labels"].items():
            if sentence_id not in items:
                continue
            which, item = items[sentence_id]
            tagged = {a["aspect"] for a in item["aspects"]}
            for aspect, label in labels.items():
                rows.append(
                    (batch_name, aliases.get(person, person), which, sentence_id)
                    + (aspect,)
                    + (aspect in tagged, str(label))
                )
    return pd.DataFrame(rows, columns=LABEL_COLUMNS)


def with_keys(labels: pd.DataFrame) -> pd.DataFrame:
    """The labels with the sentence ID split into the pipeline's key columns."""
    parts = labels["sentence_id"].str.split(":", expand=True)
    return labels.assign(
        app_id=parts[0].astype("int64"),
        recommendationid=parts[1],
        sentence_index=parts[2].astype("int64"),
    )


def rated(labels: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Labels with a level on a tagged aspect, joined with that tag's score.
    `scores` needs the key columns, ``aspect`` and ``score``."""
    levels = labels[labels["tagged"] & labels["label"].isin(LEVELS)]
    levels = with_keys(levels).assign(label=lambda d: d["label"].astype("int64"))
    joined = levels.merge(
        scores[KEY + ["aspect", "score"]], on=KEY + ["aspect"], how="left"
    )
    if joined["score"].isna().any():
        missing = joined.loc[joined["score"].isna(), "sentence_id"].nunique()
        raise ValueError(f"{missing} labelled sentences have no score")
    return joined.assign(score=lambda d: d["score"].astype("int64"))


def macro_f1(truth: np.ndarray, guess: np.ndarray, classes) -> float:
    scores = []
    for c in classes:
        hit = np.sum((guess == c) & (truth == c))
        if hit == 0:
            scores.append(0.0)
            continue
        precision = hit / np.sum(guess == c)
        recall = hit / np.sum(truth == c)
        scores.append(2 * precision * recall / (precision + recall))
    return float(np.mean(scores))


def _counts(values: np.ndarray) -> dict[str, int]:
    return {
        str(k): int(n) for k, n in pd.Series(values).value_counts().sort_index().items()
    }


def measures(pairs: pd.DataFrame) -> dict:
    """How far the scores agree with the labels, direction and strength apart."""
    truth = pairs["label"].to_numpy()
    guess = pairs["score"].to_numpy()
    t_dir, g_dir = np.sign(truth), np.sign(guess)
    same_side = (t_dir == g_dir) & (t_dir != 0)
    return {
        "pairs": len(pairs),
        "direction_right": round(float(np.mean(t_dir == g_dir)), 3),
        "direction_macro_f1": round(macro_f1(t_dir, g_dir, (-1, 0, 1)), 3),
        "opposite": round(float(np.mean(t_dir * g_dir < 0)), 3),
        "strength_right": round(
            float(np.mean((abs(truth) == 2)[same_side] == (abs(guess) == 2)[same_side]))
            if same_side.any()
            else float("nan"),
            3,
        ),
        "strong_share_labels": round(float(np.mean(abs(truth) == 2)), 3),
        "strong_share_scores": round(float(np.mean(abs(guess) == 2)), 3),
        "exact": round(float(np.mean(truth == guess)), 3),
        "mae": round(float(np.mean(abs(truth - guess))), 3),
        "labels": _counts(truth),
        "scores": _counts(guess),
    }


def people_agreement(labels: pd.DataFrame) -> dict:
    """On each batch's shared sentences, how far two people agree: the ceiling
    for any model. Each pair of people counted on the pairs both rated."""
    levels = labels[labels["tagged"] & labels["label"].isin(LEVELS)]
    levels = levels[levels["set"] == "shared"]
    out = {}
    for batch, group in levels.groupby("batch"):
        wide = group.pivot_table(
            index=["sentence_id", "aspect"],
            columns="person",
            values="label",
            aggfunc="first",
        )
        people = sorted(wide.columns)
        for i, a in enumerate(people):
            for b in people[i + 1 :]:
                both = wide[[a, b]].dropna().astype("int64")
                if both.empty:
                    continue
                pairs = pd.DataFrame({"label": both[a], "score": both[b]})
                out[f"{batch}: {a} vs {b}"] = measures(pairs)
    return out


def compare(labels: pd.DataFrame, scores: pd.DataFrame) -> dict:
    """The full report: all of each person's labels, then each batch alone,
    the tagger's wrong tags, and people's agreement with each other."""
    pairs = rated(labels, scores)
    report = {"by_person": {}, "by_batch_and_person": {}}
    for person, group in pairs.groupby("person"):
        report["by_person"][person] = measures(group)
    for (batch, person), group in pairs.groupby(["batch", "person"]):
        report["by_batch_and_person"][f"{batch} {person}"] = measures(group)
    tagged = labels[labels["tagged"] & (labels["label"] != "skip")]
    report["wrong_tags"] = {
        person: round(float((group["label"] == "off").mean()), 3)
        for person, group in tagged.groupby("person")
    }
    report["people"] = people_agreement(labels)
    return report


def scores_of(labels: pd.DataFrame, interim_root: Path) -> pd.DataFrame:
    """The scores of the labelled sentences, from each game's scores table."""
    wanted = with_keys(labels)[KEY].drop_duplicates()
    tables = []
    for app_id, keys in wanted.groupby("app_id"):
        path = interim_root / str(app_id) / "scores.parquet"
        if not path.exists():
            raise FileNotFoundError(f"no scores for {app_id}: run score-tags first")
        scores = pd.read_parquet(path, columns=KEY + ["aspect", "score"])
        tables.append(scores.merge(keys, on=KEY))
    return pd.concat(tables, ignore_index=True)


def check_scores(
    labelling_dir: Path,
    answers_dir: Path,
    interim_root: Path,
    labels_output: Path,
    report_output: Path,
) -> dict:
    """Collect the labels, write them (IDs and labels only), compare them with
    the scores and write the report."""
    labels = collect_labels(labelling_dir, answers_dir, load_aliases(labelling_dir))
    labels_output.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(labels_output, index=False)
    report = compare(labels, scores_of(labels, interim_root))
    report_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.write_text(json.dumps(report, indent=2) + "\n")
    return report
