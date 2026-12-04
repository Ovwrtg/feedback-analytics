"""Step 4's check: group the sentences of several games, compare the groups
with the aspect list (D4).

The list is written by hand; this shows where it misses what players say. A
sample of each game's sentences is embedded (one vector per sentence, close
vectors for close meanings), all games are grouped together, and each group's
centre is compared with every aspect description:

- **gap**: close to no aspect. Something the list has no place for.
- **split**: about as close to two aspects. Players don't keep them apart.
- **verdict**: closest to "great game, 10/10": belongs to no aspect.
- **covered**: clearly closest to one aspect.

The groups are evidence read once by a person, never aspects themselves (D17).
Reads ``<interim_root>/<app_id>/sentences.parquet`` of each game and writes to
``<output_dir>``: the sample and its vectors (reused while the sample settings
stay the same), the groups, and a report page.
"""

import logging
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from feedback_analytics.aspects.aspect_list import Aspect, finest
from feedback_analytics.summary import read_summary, summary_path, write_with_summary

CHECK_FILE = Path("config/aspects/check.yaml")
VERDICT = "verdict"  # stands in for an aspect id in the comparison
UNASSIGNED = -1  # the group of sentences that joined no group
KINDS = ["gap", "split", "near_verdict", "verdict", "covered"]
N_CENTRAL_EXAMPLES = 5
N_RANDOM_EXAMPLES = 3

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CheckSettings:
    games: tuple[int, ...]
    sample_per_game: int
    seed: int
    embedding_model: str
    min_group_share: float
    strictness: int | None
    map_per_group: int
    map_unassigned: int
    verdict_description: str
    gap_below: float
    split_within: float
    verdict_margin: float

    def sample_key(self) -> dict:
        """The settings the sample and its vectors depend on."""
        keys = ("games", "sample_per_game", "seed", "embedding_model")
        return {key: asdict(self)[key] for key in keys} | {"games": list(self.games)}

    def min_group_size(self, n_sentences: int) -> int:
        """The fewest sentences a group can have, for a sample of this size."""
        return max(2, round(self.min_group_share * n_sentences))


def load_check_settings(path: Path = CHECK_FILE) -> CheckSettings:
    data = yaml.safe_load(path.read_text())
    return CheckSettings(
        games=tuple(int(app_id) for app_id in data["games"]),
        sample_per_game=int(data["sample_per_game"]),
        seed=int(data["seed"]),
        embedding_model=data["embedding_model"],
        min_group_share=float(data["min_group_share"]),
        strictness=None if data["strictness"] is None else int(data["strictness"]),
        map_per_group=int(data["map_per_group"]),
        map_unassigned=int(data["map_unassigned"]),
        verdict_description=data["verdict_description"],
        gap_below=float(data["gap_below"]),
        split_within=float(data["split_within"]),
        verdict_margin=float(data["verdict_margin"]),
    )


# Sampling -------------------------------------------------------------------


def distinct_wordings(sentences: pd.DataFrame) -> pd.DataFrame:
    """One row per different wording of one game's sentences.

    Case and spaces at the ends are ignored. ``sentence`` is the first spelling
    seen; ``times_written`` is how many sentences had that wording.
    """
    key = sentences["sentence"].str.strip().str.lower()
    wordings = sentences.groupby(key, sort=False).agg(
        app_id=("app_id", "first"),
        sentence=("sentence", "first"),
        times_written=("sentence", "size"),
    )
    return wordings.reset_index(drop=True)


def sample_wordings(sentences: pd.DataFrame, per_game: int, seed: int) -> pd.DataFrame:
    """Up to ``per_game`` distinct wordings drawn at random from each game."""
    samples = []
    for _, game in sentences.groupby("app_id", sort=False):
        wordings = distinct_wordings(game)
        samples.append(
            wordings.sample(n=min(per_game, len(wordings)), random_state=seed)
        )
    return pd.concat(samples, ignore_index=True)


# Comparing groups with the list ----------------------------------------------


def group_centres(
    embeddings: np.ndarray, groups: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The ids of the groups (unassigned left out) and each one's centre.

    A centre is the mean of its sentences' vectors scaled to length 1, so its
    dot product with another unit vector is their cosine similarity.
    """
    ids = np.unique(groups[groups != UNASSIGNED])
    centres = np.stack([embeddings[groups == i].mean(axis=0) for i in ids])
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    return ids, centres


def sort_groups(
    similarity: pd.DataFrame,
    aspects: list[Aspect],
    gap_below: float,
    split_within: float,
    verdict_margin: float,
) -> pd.DataFrame:
    """Sort each group by its similarity to each aspect (one column per aspect
    id, plus ``verdict``; one row per group).

    Returns the nearest and second nearest aspect and the group's kind:

    - gap: close to nothing, the verdict included;
    - verdict: closer to the verdict than to any aspect by over ``verdict_margin``;
    - near_verdict: nearest the verdict, but an aspect almost as near. Kept
      apart because "X game" sentences sound like verdicts whatever X is;
    - split: two aspects within ``split_within`` of each other;
    - covered: clearly nearest one aspect.
    """
    big_aspect = {aspect.id: aspect.big_aspect for aspect in aspects}
    aspect_ids = [aspect.id for aspect in aspects]
    rows = []
    for group, sims in similarity.iterrows():
        ranked = sims[aspect_ids].sort_values(ascending=False)
        first, second = ranked.index[:2]
        verdict_lead = sims[VERDICT] - ranked.iloc[0]
        if sims.max() < gap_below:
            kind = "gap"
        elif verdict_lead > verdict_margin:
            kind = "verdict"
        elif verdict_lead > 0:
            kind = "near_verdict"
        elif ranked.iloc[0] - ranked.iloc[1] <= split_within:
            kind = "split"
        else:
            kind = "covered"
        rows.append(
            {
                "group": group,
                "kind": kind,
                "nearest": first,
                "nearest_similarity": ranked.iloc[0],
                "second": second,
                "second_similarity": ranked.iloc[1],
                "verdict_similarity": sims[VERDICT],
                "same_big_aspect": big_aspect[first] == big_aspect[second],
            }
        )
    return pd.DataFrame(rows)


def pick_examples(
    sentences: pd.Series,
    embeddings: np.ndarray,
    centre: np.ndarray,
    rng: np.random.Generator,
) -> list[str]:
    """The sentences closest to a group's centre, then a few at random.

    The central ones show what the group is about; the random ones show how
    loosely it holds together.
    """
    order = np.argsort(-(embeddings @ centre))
    central = order[:N_CENTRAL_EXAMPLES]
    rest = order[N_CENTRAL_EXAMPLES:]
    chosen = rng.choice(rest, size=min(N_RANDOM_EXAMPLES, len(rest)), replace=False)
    return [sentences.iloc[i] for i in [*central, *chosen]]


# The run ----------------------------------------------------------------------


def load_sentences(interim_root: Path, games: tuple[int, ...]) -> pd.DataFrame:
    tables = [
        pd.read_parquet(
            interim_root / str(app_id) / "sentences.parquet",
            columns=["app_id", "sentence"],
        )
        for app_id in games
    ]
    return pd.concat(tables, ignore_index=True)


def embed(
    texts: list[str],
    model_name: str,
    *,
    batch_size: int = 256,
    max_tokens: int | None = None,
) -> np.ndarray:
    """One unit-length vector per text, computed on the GPU if there is one.
    `max_tokens` cuts long texts shorter than the model's own limit."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    if max_tokens is not None:
        model.max_seq_length = max_tokens
    if model.device.type == "cuda":
        model.half()  # half precision: twice as fast, same groups
    vectors = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True
    )
    return vectors.astype(np.float32)


def sample_and_embed(
    settings: CheckSettings, interim_root: Path, output_dir: Path
) -> tuple[pd.DataFrame, np.ndarray]:
    """The sample and its vectors, reused from disk if made with these settings."""
    sample_file = output_dir / "sample.parquet"
    vectors_file = output_dir / "sample_embeddings.npy"
    if summary_path(sample_file).exists() and vectors_file.exists():
        if read_summary(sample_file)["settings"] == settings.sample_key():
            logger.info("Reusing the sample and its vectors in %s", output_dir)
            return pd.read_parquet(sample_file), np.load(vectors_file)

    start = time.perf_counter()
    sentences = load_sentences(interim_root, settings.games)
    sample = sample_wordings(sentences, settings.sample_per_game, settings.seed)
    logger.info("Embedding %d sentences with %s", len(sample), settings.embedding_model)
    vectors = embed(sample["sentence"].tolist(), settings.embedding_model)
    output_dir.mkdir(parents=True, exist_ok=True)
    for old in output_dir.glob("squeezed_seed*.npy"):
        old.unlink()  # made from the old sample
    np.save(vectors_file, vectors)
    write_with_summary(
        sample,
        sample_file,
        {
            "settings": settings.sample_key(),
            "sentences_read": len(sentences),
            "sample": len(sample),
            "sample_per_game": sample["app_id"].value_counts().sort_index().to_dict(),
            "duration_seconds": round(time.perf_counter() - start),
        },
    )
    return sample, vectors


def squeeze(vectors: np.ndarray, seed: int) -> np.ndarray:
    """The vectors squeezed from 768 to 5 dimensions with UMAP.

    Groups can't be found in 768 dimensions, where every distance looks about
    the same. This is the slow part of grouping (~1 ms a sentence, one core
    because of the fixed seed), so its result is saved and reused.
    """
    from umap import UMAP

    return UMAP(
        n_neighbors=15,
        n_components=5,
        min_dist=0.0,  # packs close sentences tightly, so crowds are dense
        metric="cosine",
        random_state=seed,
        low_memory=True,
        compatibility_layout=True,
    ).fit_transform(vectors)


def squeezed(vectors: np.ndarray, seed: int, output_dir: Path) -> np.ndarray:
    """The squeezed vectors for this seed, from disk if already made.

    The file belongs to the sample beside it: making a new sample deletes it.
    """
    path = output_dir / f"squeezed_seed{seed}.npy"
    if path.exists():
        saved = np.load(path)
        if len(saved) == len(vectors):
            return saved
    logger.info("Squeezing %d vectors to 5 dimensions (seed %d)", len(vectors), seed)
    result = squeeze(vectors, seed)
    np.save(path, result)
    return result


def make_grouper(min_size: int, strictness: int | None):
    """HDBSCAN: finds dense crowds of at least ``min_size`` sentences.

    ``strictness`` (HDBSCAN's min_samples) is how many close neighbours a
    sentence needs to count as being in a dense spot; None means the same as
    ``min_size``. Lower: fewer sentences left unassigned, looser groups.
    """
    from hdbscan import HDBSCAN

    return HDBSCAN(
        min_cluster_size=min_size,
        min_samples=strictness,
        metric="euclidean",
        cluster_selection_method="eom",
        gen_min_span_tree=True,  # needed for its DBCV score
    )


def find_groups(
    texts: list[str], points: np.ndarray, min_size: int, strictness: int | None
) -> tuple[np.ndarray, dict[int, list[str]], float]:
    """Each sentence's group (-1 for none), each group's top words, and DBCV.

    ``points`` are the squeezed vectors. BERTopic runs HDBSCAN on them and
    picks each group's most typical words with c-TF-IDF; groups are numbered
    from the biggest. DBCV scores how well separated the crowds are (-1 to 1).
    """
    from bertopic import BERTopic
    from bertopic.dimensionality import BaseDimensionalityReduction
    from sklearn.feature_extraction.text import CountVectorizer

    model = BERTopic(
        umap_model=BaseDimensionalityReduction(),  # already squeezed
        hdbscan_model=make_grouper(min_size, strictness),
        vectorizer_model=CountVectorizer(
            stop_words="english", ngram_range=(1, 2), min_df=5
        ),
        top_n_words=10,
    )
    groups, _ = model.fit_transform(texts, points)
    groups = np.asarray(groups)
    top_words = {
        int(group): [word for word, _ in model.get_topic(group)]
        for group in np.unique(groups)
        if group != UNASSIGNED
    }
    return groups, top_words, float(model.hdbscan_model.relative_validity_)


# Comparing settings -------------------------------------------------------------


def tightness(vectors: np.ndarray, groups: np.ndarray) -> float:
    """How alike each grouped sentence is to its group's centre, on average
    (cosine similarity in the full vectors). Higher: groups about one thing."""
    ids, centres = group_centres(vectors, groups)
    assigned = groups != UNASSIGNED
    centre_of = centres[np.searchsorted(ids, groups[assigned])]
    return float(np.mean(np.sum(vectors[assigned] * centre_of, axis=1)))


def agreement(first: np.ndarray, second: np.ndarray) -> float:
    """How much two groupings agree (adjusted Rand index: 1 identical, 0 chance),
    over the sentences both put in a group."""
    from sklearn.metrics import adjusted_rand_score

    both = (first != UNASSIGNED) & (second != UNASSIGNED)
    return float(adjusted_rand_score(first[both], second[both]))


def compare_settings(
    texts: list[str],
    vectors: np.ndarray,
    points: np.ndarray,
    other_points: np.ndarray,
    shares: list[float],
    strictness_values: list[int | None],
    aspects: list[Aspect],
    settings: CheckSettings,
) -> pd.DataFrame:
    """Group with every combination of minimum share and strictness; measure
    each. ``other_points`` are squeezed with another seed, for stability."""
    rows = []
    for share in shares:
        min_size = max(2, round(share * len(vectors)))
        for strictness in strictness_values:
            start = time.perf_counter()
            groups, _, dbcv = find_groups(texts, points, min_size, strictness)
            again, _, _ = find_groups(texts, other_points, min_size, strictness)
            ids, centres = group_centres(vectors, groups)
            _, _, table = compare_with_list(ids, centres, aspects, settings)
            kinds = table["kind"].value_counts()
            rows.append(
                {
                    "min_share": share,
                    "min_size": min_size,
                    "strictness": strictness or min_size,
                    "groups": len(ids),
                    "unassigned": float((groups == UNASSIGNED).mean()),
                    "tightness": tightness(vectors, groups),
                    "stability": agreement(groups, again),
                    "dbcv": dbcv,
                    **{kind: int(kinds.get(kind, 0)) for kind in KINDS},
                    "seconds": round(time.perf_counter() - start),
                }
            )
            logger.info("%s", rows[-1])
    return pd.DataFrame(rows)


def map_rows(groups: np.ndarray, settings: CheckSettings) -> np.ndarray:
    """The sentences drawn on the map: the same number from every group, so big
    groups don't hide small ones, and some unassigned ones."""
    rng = np.random.default_rng(settings.seed)
    rows = []
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        n = settings.map_unassigned if group == UNASSIGNED else settings.map_per_group
        rows.append(rng.choice(members, size=min(n, len(members)), replace=False))
    return np.sort(np.concatenate(rows))


def draw_map(
    vectors: np.ndarray,
    groups: np.ndarray,
    settings: CheckSettings,
    dimensions: int = 2,
) -> np.ndarray:
    """Positions for the sentences on the map (NaN for the rest), in 2D, or 3D
    to explore in notebook 04.

    A picture only, made by its own UMAP run: close points are close in
    meaning, but the grouping happens in 5 dimensions, so a group can look
    looser here than it is.
    """
    from umap import UMAP

    rows = map_rows(groups, settings)
    positions = np.full((len(vectors), dimensions), np.nan, dtype=np.float32)
    positions[rows] = UMAP(
        n_neighbors=15,
        n_components=dimensions,
        min_dist=0.1,
        metric="cosine",
        random_state=settings.seed,
        low_memory=True,
        compatibility_layout=True,
    ).fit_transform(vectors[rows])
    return positions


def check_aspects(
    settings: CheckSettings,
    aspects: list[Aspect],
    interim_root: Path,
    output_dir: Path,
) -> Path:
    """Run the check; return the path of the groups table."""
    start = time.perf_counter()
    sample, vectors = sample_and_embed(settings, interim_root, output_dir)
    texts = sample["sentence"].tolist()

    points = squeezed(vectors, settings.seed, output_dir)
    min_size = settings.min_group_size(len(sample))
    logger.info("Grouping %d sentences, at least %d per group", len(sample), min_size)
    groups, top_words, dbcv = find_groups(texts, points, min_size, settings.strictness)
    sample["group"] = groups
    logger.info("Drawing the map")
    positions = draw_map(vectors, groups, settings)
    sample["map_x"], sample["map_y"] = positions[:, 0], positions[:, 1]

    ids, centres = group_centres(vectors, groups)
    compared, similarity, table = compare_with_list(ids, centres, aspects, settings)

    rng = np.random.default_rng(settings.seed)
    members = {i: np.flatnonzero(groups == i) for i in ids}
    table["sentences"] = [len(members[i]) for i in table["group"]]
    table["times_written"] = [
        int(sample["times_written"].iloc[members[i]].sum()) for i in table["group"]
    ]
    table["top_words"] = [top_words[i] for i in table["group"]]
    table["examples"] = [
        pick_examples(
            sample["sentence"].iloc[members[i]], vectors[members[i]], centre, rng
        )
        for i, centre in zip(ids, centres, strict=True)
    ]

    sample.to_parquet(output_dir / "sentences.parquet", index=False)
    measures = {
        "grouped_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "min_group_size": min_size,
        "tightness": round(tightness(vectors, groups), 3),
        "dbcv": round(dbcv, 3),
    }
    return save_groups(
        table, similarity, compared, settings, output_dir, start, measures
    )


def compare_with_list(
    ids: np.ndarray,
    centres: np.ndarray,
    aspects: list[Aspect],
    settings: CheckSettings,
) -> tuple[list[Aspect], pd.DataFrame, pd.DataFrame]:
    """The aspects compared, each group's similarity to them, and the sorting."""
    compared = finest(aspects)
    description_vectors = embed(
        [aspect.description for aspect in compared] + [settings.verdict_description],
        settings.embedding_model,
    )
    similarity = pd.DataFrame(
        centres @ description_vectors.T,
        index=ids,
        columns=[aspect.id for aspect in compared] + [VERDICT],
    )
    table = sort_groups(
        similarity,
        compared,
        settings.gap_below,
        settings.split_within,
        settings.verdict_margin,
    )
    return compared, similarity, table


def save_groups(
    table: pd.DataFrame,
    similarity: pd.DataFrame,
    compared: list[Aspect],
    settings: CheckSettings,
    output_dir: Path,
    start: float,
    measures: dict | None = None,
) -> Path:
    output = output_dir / "groups.parquet"
    if measures is None:  # re-sorting: the grouping, and its measures, are kept
        measures = {
            key: read_summary(output).get(key)
            for key in ("grouped_at", "min_group_size", "tightness", "dbcv")
        }
    summary = measures | {
        "settings": asdict(settings) | {"games": list(settings.games)},
        "aspects_compared": [aspect.id for aspect in compared],
        "groups": len(table),
        "kinds": table["kind"].value_counts().to_dict(),
        "duration_seconds": round(time.perf_counter() - start),
    }
    groups = pd.read_parquet(output_dir / "sentences.parquet", columns=["group"])
    summary["sentences"] = len(groups)
    summary["unassigned_share"] = round(
        float((groups["group"] == UNASSIGNED).mean()), 3
    )
    similarity.to_parquet(output_dir / "similarity.parquet")
    write_with_summary(table, output, summary)
    logger.info(
        "%d groups (%s), %.0f%% of sentences unassigned",
        summary["groups"],
        ", ".join(f"{n} {kind}" for kind, n in summary["kinds"].items()),
        100 * summary["unassigned_share"],
    )
    return output


def resort_groups(
    settings: CheckSettings, aspects: list[Aspect], output_dir: Path
) -> Path:
    """Compare the saved groups with the current aspect list and cut-offs.

    Takes seconds: for trying a new description or cut-off without grouping
    again. Top words and examples are kept from the grouping run.
    """
    start = time.perf_counter()
    sample = pd.read_parquet(output_dir / "sentences.parquet", columns=["group"])
    vectors = np.load(output_dir / "sample_embeddings.npy")
    ids, centres = group_centres(vectors, sample["group"].to_numpy())
    compared, similarity, table = compare_with_list(ids, centres, aspects, settings)
    kept = pd.read_parquet(output_dir / "groups.parquet").set_index("group")
    for column in ["sentences", "times_written", "top_words", "examples"]:
        table[column] = table["group"].map(kept[column]).to_list()
    return save_groups(table, similarity, compared, settings, output_dir, start)
