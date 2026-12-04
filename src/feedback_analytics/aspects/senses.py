"""Word-sense check of step 5 (D21): keywords that mean something else in one game.

For each game and keyword, a sample of the game's sentences with the keyword is
embedded (step 4's model) and averaged. That average is compared with the same
keyword's average in the other games. Where it is much less similar than the
keyword usually is between games, the keyword means something else in that
game, and its tags there are flagged (Euro Truck Simulator's "crashed": a truck,
not the game).

It only sees a meaning the sentence shows. When only the game shows it (Hollow
Knight's "too many bugs" are insects), it can't; that waits for per-game hints.

Writes each game's averages to ``<output_root>/<app_id>/centres.parquet``
(reused while the game's tags and these settings don't change, so a new game
only embeds itself) and the verdicts to ``<output_root>/senses.parquet``.
``tag-sentences`` reads the verdicts and flags the tags.
"""

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from feedback_analytics.aspects.check import embed
from feedback_analytics.summary import read_summary, summary_path, write_with_summary

SENSES_FILE = Path("config/aspects/senses.yaml")
SENSES_OUTPUT = Path("data/aspect_senses")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SensesSettings:
    embedding_model: str
    per_keyword: int
    min_uses: int
    seed: int
    min_other_games: int
    max_tokens: int
    batch_size: int
    doubtful_below: float

    def centres_key(self) -> dict:
        """The settings a game's averages depend on."""
        keys = ("embedding_model", "per_keyword", "min_uses", "seed", "max_tokens")
        return {key: asdict(self)[key] for key in keys}


def load_senses_settings(path: Path = SENSES_FILE) -> SensesSettings:
    data = yaml.safe_load(path.read_text())
    return SensesSettings(
        embedding_model=data["embedding_model"],
        per_keyword=int(data["per_keyword"]),
        min_uses=int(data["min_uses"]),
        seed=int(data["seed"]),
        min_other_games=int(data["min_other_games"]),
        max_tokens=int(data["max_tokens"]),
        batch_size=int(data["batch_size"]),
        doubtful_below=float(data["doubtful_below"]),
    )


def keyword_sample(
    tags: pd.DataFrame,
    sentences: pd.DataFrame,
    per_keyword: int,
    min_uses: int,
    seed: int,
) -> pd.DataFrame:
    """Up to `per_keyword` of a game's sentences for each keyword it uses in at
    least `min_uses` sentences: columns keyword, uses, sentence."""
    sentence_key = ["recommendationid", "sentence_index"]
    # Each sentence once per keyword, however often it repeats the keyword.
    uses = (
        tags[sentence_key + ["keywords"]]
        .explode("keywords")
        .rename(columns={"keywords": "keyword"})
        .drop_duplicates()
    )
    counts = uses["keyword"].value_counts()
    uses = uses[uses["keyword"].isin(counts[counts >= min_uses].index)]
    sample = (
        uses.sample(frac=1, random_state=seed)
        .groupby("keyword")
        .head(per_keyword)
        .merge(sentences[sentence_key + ["sentence"]], on=sentence_key)
    )
    sample["uses"] = sample["keyword"].map(counts).astype("int64")
    return sample[["keyword", "uses", "sentence"]].sort_values(
        "keyword", kind="stable", ignore_index=True
    )


def average_meanings(sample: pd.DataFrame, vectors: np.ndarray) -> pd.DataFrame:
    """One unit-length average vector per keyword: columns keyword, uses, centre."""
    rows = []
    for keyword, group in sample.groupby("keyword", sort=True):
        centre = vectors[group.index.to_numpy()].mean(axis=0)
        centre /= np.linalg.norm(centre)
        rows.append((keyword, int(group["uses"].iloc[0]), centre.astype(np.float32)))
    return pd.DataFrame(rows, columns=["keyword", "uses", "centre"])


def game_centres(
    app_id: int, interim_root: Path, output_root: Path, settings: SensesSettings
) -> pd.DataFrame:
    """A game's averages, reused from disk if made from the same tags and
    settings, otherwise sampled and embedded again."""
    output = output_root / str(app_id) / "centres.parquet"
    tags_file = interim_root / str(app_id) / "tags.parquet"
    key = settings.centres_key() | {"tagger": read_summary(tags_file)["tagger"]}
    if summary_path(output).exists() and read_summary(output)["settings"] == key:
        return pd.read_parquet(output)
    start = time.perf_counter()
    sample = keyword_sample(
        pd.read_parquet(tags_file),
        pd.read_parquet(interim_root / str(app_id) / "sentences.parquet"),
        settings.per_keyword,
        settings.min_uses,
        settings.seed,
    )
    vectors = embed(
        sample["sentence"].tolist(),
        settings.embedding_model,
        batch_size=settings.batch_size,
        max_tokens=settings.max_tokens,
    )
    centres = average_meanings(sample, vectors)
    write_with_summary(
        centres,
        output,
        {
            "app_id": app_id,
            "settings": key,
            "keywords": len(centres),
            "sentences_embedded": len(sample),
            "duration_seconds": round(time.perf_counter() - start),
        },
    )
    return centres


def compare_games(
    centres: pd.DataFrame, min_other_games: int, doubtful_below: float
) -> pd.DataFrame:
    """For each (game, keyword) with enough other games: how similar the game's
    average is to the other games' (`similarity`), the keyword's usual
    similarity (`usual`, its median over games), their `difference`, and
    whether it is `doubtful` (difference at or below `doubtful_below`)."""
    rows = []
    for keyword, group in centres.groupby("keyword", sort=True):
        others = len(group) - 1
        if others < min_other_games:
            continue
        vectors = np.stack(group["centre"].to_numpy())
        total = vectors.sum(axis=0)
        pairs = zip(group["app_id"], group["uses"], strict=True)
        for i, (app_id, uses) in enumerate(pairs):
            rest = total - vectors[i]
            rest /= np.linalg.norm(rest)
            similarity = float(vectors[i] @ rest)
            rows.append((app_id, keyword, uses, similarity, others))
    verdicts = pd.DataFrame(
        rows, columns=["app_id", "keyword", "uses", "similarity", "other_games"]
    )
    verdicts["usual"] = verdicts.groupby("keyword")["similarity"].transform("median")
    verdicts["difference"] = verdicts["similarity"] - verdicts["usual"]
    verdicts["doubtful"] = verdicts["difference"] <= doubtful_below
    return verdicts.sort_values(["app_id", "keyword"], ignore_index=True)


def check_senses(
    app_ids: list[int],
    interim_root: Path,
    output_root: Path,
    settings: SensesSettings,
    aspect_of: dict[str, str],
) -> Path:
    """Compare every tagged game's keywords with the other games'; write the
    verdicts and return their path. Games not tagged yet are left out."""
    start = time.perf_counter()
    tables = []
    for app_id in app_ids:
        if not summary_path(interim_root / str(app_id) / "tags.parquet").exists():
            logger.warning("No tags for %d, left out", app_id)
            continue
        logger.info("Average meanings of %d's keywords", app_id)
        centres = game_centres(app_id, interim_root, output_root, settings)
        tables.append(centres.assign(app_id=app_id))
    verdicts = compare_games(
        pd.concat(tables, ignore_index=True),
        settings.min_other_games,
        settings.doubtful_below,
    )
    verdicts.insert(2, "aspect", verdicts["keyword"].map(aspect_of))
    doubtful = verdicts[verdicts["doubtful"]]
    summary = {
        "games": sorted(int(a) for a in verdicts["app_id"].unique()),
        "settings": asdict(settings),
        "pairs_judged": len(verdicts),
        "pairs_doubtful": len(doubtful),
        "keyword_uses_doubtful": int(doubtful["uses"].sum()),
        "duration_seconds": round(time.perf_counter() - start),
    }
    logger.info(
        "%d of %d game-keyword pairs doubtful; run tag-sentences to flag them",
        summary["pairs_doubtful"],
        summary["pairs_judged"],
    )
    return write_with_summary(verdicts, output_root / "senses.parquet", summary)


def load_doubtful(path: Path) -> dict[int, frozenset[str]]:
    """Each game's doubtful keywords; empty if the check hasn't run."""
    if not summary_path(path).exists():
        return {}
    verdicts = pd.read_parquet(path)
    doubtful = verdicts[verdicts["doubtful"]]
    return {
        int(app_id): frozenset(group["keyword"])
        for app_id, group in doubtful.groupby("app_id")
    }
