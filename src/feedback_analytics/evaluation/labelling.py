"""Batches of sentences for people to label by hand (D15, D22).

Two kinds of batch. **score**: each sentence comes with the aspects the tagger
gave it, and the person rates the feeling about each (step 6's check).
**aspects**: the sentence comes alone and the person picks every aspect it
talks about, without seeing the tagger's (step 5's check); half its sentences
were tagged and half weren't, so both wrong tags and missed aspects show.

A batch has a shared set, labelled by everyone, and one set of its own per
person. The shared set shows how far two people agree, which is the ceiling for
any model; the own sets add more labelled pairs. A pair is one aspect of one
sentence, and a sentence comes with all its tags, so it is read once.

Sentences are spread evenly over the games, and over three lengths: short,
medium and long, the quartiles of tagged sentences, a quarter, a half and a
quarter. So the set looks like the real data and isn't made easier or harder.
Left out: sentences over 60 words (tiring to read on a phone), tags the
word-sense check flagged, and every sentence used before, in an earlier batch
or on a page that showed models' answers next to it. Holds review text, so a
batch stays in ``data/`` and is never committed.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from feedback_analytics.aspects.aspect_list import Aspect

LABELLING_DIR = Path("data/labelling")
# Upper word count of each length; a quarter of tagged sentences have at most
# 8 words, half at most 14, three quarters at most 22 (measured 2026-12-05).
LENGTHS = {"short": 8, "medium": 22, "long": 60}
SHARES = {"short": 0.25, "medium": 0.5, "long": 0.25}
# Candidates kept per game and length before drawing: enough to draw from,
# without holding every tagged sentence of every game in memory.
POOL_PER_LENGTH = 2000
KEY = ["recommendationid", "sentence_index"]


def sentence_id(app_id: int, recommendationid: str, sentence_index: int) -> str:
    return f"{app_id}:{recommendationid}:{sentence_index}"


def length_of(words: pd.Series) -> pd.Series:
    """short, medium or long for each word count; None above the longest."""
    bins = [0, *LENGTHS.values()]
    lengths = pd.cut(words, bins, labels=list(LENGTHS)).astype("object")
    return lengths.where(lengths.notna(), None)


def aspect_label(aspect: Aspect, names: dict[str, str]) -> str:
    """What the page shows: "Gameplay › Combat", or "Graphics" alone."""
    if aspect.is_sub_aspect:
        return f"{names[aspect.big_aspect]} › {aspect.name}"
    return aspect.name


def candidates(
    sentences: pd.DataFrame,
    tags: pd.DataFrame,
    app_id: int,
    game: str,
    aspects: list[Aspect],
    used: set[str],
    rng: np.random.Generator,
    pool: int = POOL_PER_LENGTH,
    untagged: bool = False,
) -> pd.DataFrame:
    """One game's sentences that can be drawn, at most ``pool`` per stratum.

    Each row is a page item: id, game, length, sentence and its aspects (name
    and the words that triggered the tag). Flagged tags are dropped first, so a
    sentence whose only tags were flagged counts as untagged. Without
    ``untagged`` only tagged sentences are candidates and the stratum is the
    length; with it, every sentence is, and the stratum is length and whether
    it was tagged ("short, tagged").
    """
    tags = tags[~tags["doubtful_sense"]]
    keys = tags[KEY].drop_duplicates().assign(tagged=True)
    table = sentences.merge(keys, on=KEY, how="left" if untagged else "inner")
    table["tagged"] = table["tagged"].fillna(False).astype(bool)
    table["id"] = [
        sentence_id(app_id, r, i)
        for r, i in zip(table["recommendationid"], table["sentence_index"], strict=True)
    ]
    table["length"] = length_of(table["sentence"].str.split().str.len())
    table = table[table["length"].notna() & ~table["id"].isin(used)]
    table["stratum"] = table["length"]
    if untagged:
        table["stratum"] = table["length"] + table["tagged"].map(
            {True: ", tagged", False: ", untagged"}
        )
    # Choose the sentences first, then build aspect lists for those few only.
    seed = int(rng.integers(2**31))
    table = table.sample(frac=1, random_state=seed).groupby("stratum").head(pool)
    by_id = {aspect.id: aspect for aspect in aspects}
    names = {aspect.id: aspect.name for aspect in aspects}
    lists: dict[tuple, list[dict]] = {}
    chosen = tags.merge(table[KEY], on=KEY)
    for row in chosen.itertuples():
        lists.setdefault((row.recommendationid, row.sentence_index), []).append(
            {
                "aspect": row.aspect,
                "name": aspect_label(by_id[row.aspect], names),
                "terms": sorted(set(row.terms)),
            }
        )
    table["aspects"] = [
        lists.get(key, [])
        for key in zip(table["recommendationid"], table["sentence_index"], strict=True)
    ]
    table = table.reset_index(drop=True)
    table["game"] = game
    return table[["id", "game", "length", "tagged", "stratum", "sentence", "aspects"]]


def tagged_shares() -> dict[str, float]:
    """Shares for an aspects batch: the lengths' shares, half tagged."""
    return {
        f"{length}, {status}": share / 2
        for length, share in SHARES.items()
        for status in ("tagged", "untagged")
    }


def draw(
    pools: dict[int, pd.DataFrame],
    target: int,
    rng: np.random.Generator,
    taken: set[str],
    shares: dict[str, float] = SHARES,
    count_pairs: bool = True,
) -> list[dict]:
    """Sentences until they reach ``target``, one game at a time.

    ``target`` counts pairs (aspects of sentences), or sentences without
    ``count_pairs``. Games take turns in a shuffled order, so each gets about
    as many sentences. Each turn takes the stratum furthest below its share so
    far, or any stratum when the game has none of it left. Ids drawn are added
    to ``taken``, so later draws from the same pools never repeat them.
    """
    order = sorted(pools)
    rng.shuffle(order)
    counts = dict.fromkeys(shares, 0)
    items: list[dict] = []
    reached = 0
    empty_turns = 0
    turn = 0
    unit = "pairs" if count_pairs else "sentences"
    while reached < target:
        if empty_turns >= len(order):
            raise ValueError(
                f"only {reached} {unit} left to draw, {target} were asked for"
            )
        pool = pools[order[turn % len(order)]]
        turn += 1
        left = pool[~pool["id"].isin(taken)]
        if left.empty:
            empty_turns += 1
            continue
        empty_turns = 0
        total = sum(counts.values()) + 1
        wanted = max(
            shares, key=lambda stratum: shares[stratum] * total - counts[stratum]
        )
        same = left[left["stratum"] == wanted]
        choices = same if len(same) else left
        row = choices.iloc[int(rng.integers(len(choices)))]
        taken.add(row["id"])
        counts[row["stratum"]] = counts.get(row["stratum"], 0) + 1
        items.append(row.to_dict())
        reached += len(row["aspects"]) if count_pairs else 1
    return items


def used_sentences(labelling_dir: Path = LABELLING_DIR) -> set[str]:
    """Ids already shown to someone: earlier batches, the draft, and the step 6
    rating page (data/score_check), which showed models' answers."""
    used: set[str] = set()
    for path in labelling_dir.glob("*/*.json"):
        if path.name == "batch.json":
            batch = json.loads(path.read_text())
            sets = [batch["shared"], *batch["own"].values()]
            used |= {item["id"] for items in sets for item in items}
        elif path.name == "sample.json":
            used |= {item["id"] for item in json.loads(path.read_text())}
    for probe in labelling_dir.parent.glob("score_check/*/probe.parquet"):
        app_id = int(probe.parent.name)
        seen = pd.read_parquet(probe, columns=KEY).drop_duplicates()
        used |= {
            sentence_id(app_id, r, i)
            for r, i in zip(
                seen["recommendationid"], seen["sentence_index"], strict=True
            )
        }
    return used


def make_batch(
    pools: dict[int, pd.DataFrame],
    people: list[str],
    shared: int,
    own: int,
    rng: np.random.Generator,
    name: str,
    kind: str = "score",
) -> dict:
    """The shared set, then each person's own set; no sentence is in two.

    A score batch counts pairs and balances lengths; an aspects batch counts
    sentences and balances lengths and tagged against untagged."""
    if kind not in ("score", "aspects"):
        raise ValueError(f"unknown kind of batch: {kind!r}")
    options = (
        {"shares": SHARES, "count_pairs": True}
        if kind == "score"
        else {"shares": tagged_shares(), "count_pairs": False}
    )
    taken: set[str] = set()
    shared_set = draw(pools, shared, rng, taken, **options)
    own_sets = {person: draw(pools, own, rng, taken, **options) for person in people}
    return {
        "batch": name,
        "kind": kind,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "shared": shared_set,
        "own": own_sets,
    }


def pages(batch: dict) -> dict[str, list[dict]]:
    """Each person's page: the shared set first, so it is done by everyone
    even if someone stops early, then their own set."""
    return {person: batch["shared"] + items for person, items in batch["own"].items()}


def describe(batch: dict) -> dict:
    """Counts for the summary: sentences, pairs and lengths of each set."""

    def counts(items: list[dict]) -> dict:
        lengths = pd.Series([item["length"] for item in items]).value_counts()
        return {
            "sentences": len(items),
            "pairs": sum(len(item["aspects"]) for item in items),
            "lengths": {k: int(lengths.get(k, 0)) for k in LENGTHS},
            "games": len({item["game"] for item in items}),
            "tagged": sum(bool(item.get("aspects")) for item in items),
        }

    return {
        "shared": counts(batch["shared"]),
        "own": {person: counts(items) for person, items in batch["own"].items()},
    }


def write_batch(
    name: str,
    people: list[str],
    games: dict[int, str],
    aspects: list[Aspect],
    interim_dir: Path,
    labelling_dir: Path = LABELLING_DIR,
    shared: int = 100,
    own: int = 200,
    seed: int = 0,
    kind: str = "score",
) -> Path:
    """Draw a batch and write it with one page per person.

    ``shared`` and ``own`` count pairs in a score batch, sentences in an
    aspects batch.

    ``<labelling_dir>/<name>/batch.json`` holds the sets; each person's page
    goes to ``<labelling_dir>/www/<name>/<person>/index.html``, the folder the
    labelling server serves. A batch is never redrawn: answers point at it.
    """
    folder = labelling_dir / name
    if (folder / "batch.json").exists():
        raise FileExistsError(f"batch {name!r} exists; pick a new name")
    rng = np.random.default_rng(seed)
    used = used_sentences(labelling_dir)
    pools = {}
    for app_id, game in games.items():
        base = interim_dir / str(app_id)
        if not (base / "tags.parquet").exists():
            continue
        pools[app_id] = candidates(
            pd.read_parquet(base / "sentences.parquet"),
            pd.read_parquet(base / "tags.parquet"),
            app_id,
            game,
            aspects,
            used,
            rng,
            untagged=kind == "aspects",
        )
    batch = make_batch(pools, people, shared, own, rng, name, kind)
    batch["seed"] = seed
    batch["counts"] = describe(batch)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "batch.json").write_text(json.dumps(batch, ensure_ascii=False, indent=1))
    write_pages(name, aspects, labelling_dir)
    return folder / "batch.json"


def write_pages(
    name: str, aspects: list[Aspect], labelling_dir: Path = LABELLING_DIR
) -> list[Path]:
    """(Re)write every page of a batch from its batch.json.

    The sentences and their order come from the batch, so a page rebuilt after
    a change to the page itself keeps the answers people already gave: the
    browser keeps them under the batch's name and the person's.
    """
    from feedback_analytics.evaluation.label_page import build_page

    batch = json.loads((labelling_dir / name / "batch.json").read_text())
    kind = batch.get("kind", "score")
    written = []
    for person, items in pages(batch).items():
        page = labelling_dir / "www" / name / person / "index.html"
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text(build_page(name, person, items, aspects, kind))
        written.append(page)
    return written
