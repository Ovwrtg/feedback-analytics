"""Score stage: how players feel about each aspect they mention (step 6, D22).

Reads ``<interim_root>/<app_id>/tags.parquet`` and the sentences beside it, and
writes ``<interim_root>/<app_id>/scores.parquet``: one row per tag (one aspect
in one sentence) with a score from -2 to +2.

Two ready-made models share the work (D22):

- the **aspect model** reads the whole sentence and the tagged word, and says
  whether the sentence is good, neutral or bad about it: the direction;
- the **sentence model** gives 1 to 5 stars to the **part** of the sentence
  about the aspect, found with spaCy's parser: the strength.

Good + 5 stars = +2, good + fewer = +1, neutral = 0, bad + more than 1 star =
-1, bad + 1 star = -2. Both models' probabilities are kept, so other rules can
be tried later without the GPU. Tags the word-sense check flagged are scored
too; counting leaves them out.

The part about an aspect: from the tagged word, go up the parse to the clause
it sits in, keep that clause, and cut off the clauses hanging from it that are
joined by "and"/"but" (coordinate) or that hold another tagged aspect. In "The
story is great, but the servers are awful", story gets "The story is great"
and servers "the servers are awful". A part under three words is too little
to judge ("music and graphics"), so the whole sentence is used instead.
"""

import itertools
import logging
import re
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from feedback_analytics.summary import read_summary, summary_path, write_with_summary

logger = logging.getLogger(__name__)

ASPECT_MODEL = "yangheng/deberta-v3-base-absa-v1.1"
SENTENCE_MODEL = "nlptown/bert-base-multilingual-uncased-sentiment"
SPACY_MODEL = "en_core_web_sm"
DIRECTIONS = ("negative", "neutral", "positive")
STARS = (1, 2, 3, 4, 5)
MIN_PART_WORDS = 3
KEY = ["app_id", "recommendationid", "sentence_index"]

# A word heads a clause when it is the sentence's root, or a verb or adjective
# attached as a clause. "to ..." phrases (xcomp) are not clauses: "Failing to
# time your dodge is punishing" stays whole.
_CLAUSE_DEPS = {"ROOT", "conj", "advcl", "ccomp", "parataxis", "relcl"}
_COORDINATE = {"conj", "parataxis"}
# Joining words and punctuation dropped from the ends of a part.
_EDGE_DEPS = {"cc", "punct", "mark", "prep"}


# --- The part of a sentence about one aspect -----------------------------------


def find_span(sentence: str, term: str) -> tuple[int, int] | None:
    """Character span of the first whole-word `term` in `sentence`, as the
    tagger matches it (not right after a hyphen); None if it isn't there."""
    pattern = rf"(?<![\w-]){re.escape(term)}(?!\w)"
    match = re.search(pattern, sentence, re.IGNORECASE)
    if match:
        return match.span()
    start = sentence.lower().find(term.lower())
    return None if start < 0 else (start, start + len(term))


def find_all_spans(sentence: str, term: str) -> list[tuple[int, int]]:
    pattern = rf"(?<![\w-]){re.escape(term)}(?!\w)"
    return [m.span() for m in re.finditer(pattern, sentence, re.IGNORECASE)]


def _is_clause_head(token) -> bool:
    if token.dep_ == "ROOT":
        return True
    return token.dep_ in _CLAUSE_DEPS and token.pos_ in {"VERB", "AUX", "ADJ"}


def part_for(doc, span: tuple[int, int], others: Sequence[tuple[int, int]] = ()):
    """The part of a parsed sentence about the word at `span` (characters).

    `others`: the spans of the sentence's other tagged words, whose clauses
    are cut off. Returns the whole sentence when the part would be shorter
    than three words."""
    target = doc.char_span(*span, alignment_mode="expand")
    if target is None:
        return doc.text
    other_tokens = set()
    for other in others:
        o = doc.char_span(*other, alignment_mode="expand")
        if o is not None:
            other_tokens |= {t.i for t in o}
    head = target.root
    while not _is_clause_head(head):
        head = head.head
    keep = {t.i for t in head.subtree}
    for child in head.children:
        below = {t.i for t in child.subtree}
        if not _is_clause_head(child) or target.start in below:
            continue
        if child.dep_ in _COORDINATE or below & other_tokens:
            keep -= below
    tokens = [doc[i] for i in sorted(keep)]
    while tokens and tokens[0].dep_ in _EDGE_DEPS - {"prep"}:
        tokens.pop(0)
    while tokens and tokens[-1].dep_ in _EDGE_DEPS:
        tokens.pop()
    text = "".join(t.text_with_ws for t in tokens).strip()
    # Too short to judge, or the sentence with only punctuation dropped: the
    # sentence as written (a missing full stop alone can change the stars).
    if len(text.split()) < MIN_PART_WORDS or _bare(text) == _bare(doc.text):
        return doc.text
    return text


def _bare(text: str) -> str:
    return re.sub(r"\W+", "", text.lower())


def sentence_parts(doc, tag_terms: Sequence[Sequence[str]]) -> list[str]:
    """The part about each tag of one sentence. `tag_terms`: for each tag, its
    words as written in the sentence; the first one is the tag's place."""
    parts = []
    for i, terms in enumerate(tag_terms):
        span = find_span(doc.text, terms[0])
        if span is None:
            parts.append(doc.text)
            continue
        others = [
            s
            for j, other_terms in enumerate(tag_terms)
            if j != i
            for term in other_terms
            for s in find_all_spans(doc.text, term)
        ]
        parts.append(part_for(doc, span, others))
    return parts


_worker_nlp = None


def _load_parser():
    import spacy

    return spacy.load(SPACY_MODEL, disable=["ner", "lemmatizer"])


def _init_worker() -> None:
    global _worker_nlp
    _worker_nlp = _load_parser()


def _parts_chunk(chunk: list[tuple[str, list[list[str]]]]) -> list[list[str]]:
    docs = _worker_nlp.pipe([sentence for sentence, _ in chunk], batch_size=256)
    return [
        sentence_parts(doc, tag_terms)
        for doc, (_, tag_terms) in zip(docs, chunk, strict=True)
    ]


class PartFinder:
    """Parses sentences into parts, on several CPU cores when `workers` > 1.

    Workers are started with "spawn", not "fork": forking a process that
    already holds the GPU can hang. Use it as a context manager."""

    CHUNK = 2000

    def __init__(self, workers: int = 1):
        self.workers = workers
        self._pool = None

    def __enter__(self) -> "PartFinder":
        if self.workers > 1:
            self._pool = ProcessPoolExecutor(
                self.workers, mp_context=get_context("spawn"), initializer=_init_worker
            )
        else:
            _init_worker()
        return self

    def __exit__(self, *exc) -> None:
        if self._pool is not None:
            self._pool.shutdown()

    def parts(self, items: list[tuple[str, list[list[str]]]]) -> Iterator[list[str]]:
        """For each (sentence, terms of each tag), the part about each tag."""
        chunks = [items[i : i + self.CHUNK] for i in range(0, len(items), self.CHUNK)]
        results = (
            self._pool.map(_parts_chunk, chunks)
            if self._pool is not None
            else map(_parts_chunk, chunks)
        )
        for chunk in results:
            yield from chunk


# --- Models ----------------------------------------------------------------------


class Models(Protocol):
    """What scoring needs from the two models; tests use a stand-in."""

    names: dict[str, str]

    def directions(self, sentences: list[str], terms: list[str]) -> np.ndarray:
        """Probabilities of negative, neutral, positive: shape (n, 3)."""
        ...

    def stars(self, texts: list[str]) -> np.ndarray:
        """Probabilities of 1 to 5 stars: shape (n, 5)."""
        ...


# A batch's GPU memory grows with its rows times its longest text, so long
# texts go in smaller batches: 256 rows of up to 64 tokens, 64 rows of 256.
# Token counts are estimated from characters (English: about 4 a token).
TOKENS_PER_BATCH = 256 * 64
CHARS_PER_TOKEN = 4


def length_batches(
    sorted_lengths: Sequence[int], max_rows: int, budget: int
) -> list[tuple[int, int]]:
    """(start, end) of each batch over lengths sorted shortest first: at most
    `max_rows` rows, and rows times the batch's longest length within `budget`
    (a single row may go over it)."""
    batches, start, n = [], 0, len(sorted_lengths)
    while start < n:
        end = start + 1
        while (
            end < n
            and end - start < max_rows
            and (end + 1 - start) * sorted_lengths[end] <= budget
        ):
            end += 1
        batches.append((start, end))
        start = end
    return batches


class TransformerModels:
    """The two Hugging Face models (D22), on the GPU when there is one.

    Texts are sorted by length before batching, so a batch holds texts of
    about the same length and little padding is computed."""

    def __init__(
        self,
        aspect_model: str = ASPECT_MODEL,
        sentence_model: str = SENTENCE_MODEL,
        batch_size: int = 256,
        max_tokens: int = 256,
    ):
        import torch  # heavy, and not installed in CI

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            logger.warning("No GPU: scoring on the CPU will be very slow")
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.names = {"aspect_model": aspect_model, "sentence_model": sentence_model}
        self._aspect = self._load(aspect_model)
        self._sentence = self._load(sentence_model)
        # Each model's label order, mapped to ours.
        self._aspect_order = self._order(
            self._aspect[1], {d: d.capitalize() for d in DIRECTIONS}, DIRECTIONS
        )
        star_names = {s: f"{s} star" if s == 1 else f"{s} stars" for s in STARS}
        self._star_order = self._order(self._sentence[1], star_names, STARS)

    def _load(self, name: str):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dtype = self.torch.float16 if self.device == "cuda" else self.torch.float32
        model = AutoModelForSequenceClassification.from_pretrained(name, dtype=dtype)
        model.to(self.device).eval()
        return AutoTokenizer.from_pretrained(name), model

    @staticmethod
    def _order(model, names: dict, ours: Sequence) -> list[int]:
        index = {label: i for i, label in model.config.id2label.items()}
        return [index[names[label]] for label in ours]

    def _run(self, tokenizer, model, order, texts, pairs=None) -> np.ndarray:
        out = np.zeros((len(texts), len(order)), dtype=np.float32)
        tokens = np.array([len(t) for t in texts]) // CHARS_PER_TOKEN + 2
        if pairs is not None:
            tokens += np.array([len(p) for p in pairs]) // CHARS_PER_TOKEN + 1
        tokens = np.minimum(tokens, self.max_tokens)
        by_length = np.argsort(tokens, kind="stable")
        batches = length_batches(tokens[by_length], self.batch_size, TOKENS_PER_BATCH)
        logged = time.perf_counter()
        with self.torch.inference_mode():
            for start, end in batches:
                idx = by_length[start:end]
                encoded = tokenizer(
                    [texts[i] for i in idx],
                    [pairs[i] for i in idx] if pairs is not None else None,
                    padding=True,
                    truncation="only_first" if pairs is not None else True,
                    max_length=self.max_tokens,
                    return_tensors="pt",
                ).to(self.device)
                logits = model(**encoded).logits.float()
                probs = self.torch.softmax(logits, -1).cpu().numpy()
                out[idx] = probs[:, order]
                if time.perf_counter() - logged > 60:
                    logger.info("  %d of %d", end, len(texts))
                    logged = time.perf_counter()
        return out

    def directions(self, sentences: list[str], terms: list[str]) -> np.ndarray:
        return self._run(*self._aspect, self._aspect_order, sentences, terms)

    def stars(self, texts: list[str]) -> np.ndarray:
        return self._run(*self._sentence, self._star_order, texts)


# --- Scores ----------------------------------------------------------------------


def combine(direction: np.ndarray, stars: np.ndarray) -> np.ndarray:
    """D22's rule: the aspect model's direction, the stars' strength."""
    direction = np.asarray(direction)
    stars = np.asarray(stars)
    score = np.zeros(len(direction), dtype=np.int8)
    score[direction == "positive"] = 1
    score[(direction == "positive") & (stars == 5)] = 2
    score[direction == "negative"] = -1
    score[(direction == "negative") & (stars == 1)] = -2
    return score


def score_table(
    tags: pd.DataFrame, sentences: pd.DataFrame, models: Models, finder: PartFinder
) -> pd.DataFrame:
    """One row per tag with its part, both models' probabilities and its score."""
    tags = tags.merge(sentences[KEY + ["sentence"]], on=KEY, how="left")
    if tags["sentence"].isna().any():
        raise ValueError("tags whose sentence is missing: tags and sentences differ")
    tags["term"] = tags["terms"].map(lambda terms: str(terms[0]))

    # Parts: each sentence is parsed once, for all its tags.
    tags = tags.sort_values(KEY, kind="stable", ignore_index=True)
    first = ~tags.duplicated(KEY).to_numpy()
    starts = np.flatnonzero(first).tolist() + [len(tags)]
    sentence_col = tags["sentence"].tolist()
    terms_col = [[str(t) for t in terms] for terms in tags["terms"]]
    items = [(sentence_col[a], terms_col[a:b]) for a, b in itertools.pairwise(starts)]
    tags["part"] = [part for parts in finder.parts(items) for part in parts]
    tags["whole_sentence"] = tags["part"] == tags["sentence"]

    # Each distinct (sentence, word) and each distinct part is scored once.
    pairs = tags[["sentence", "term"]].drop_duplicates(ignore_index=True)
    logger.info("Aspect model: %d (sentence, word) pairs", len(pairs))
    p_dir = models.directions(pairs["sentence"].tolist(), pairs["term"].tolist())
    pairs[[f"p_{d}" for d in DIRECTIONS]] = p_dir
    tags = tags.merge(pairs, on=["sentence", "term"], how="left")

    parts = tags[["part"]].drop_duplicates(ignore_index=True)
    logger.info("Sentence model: %d parts", len(parts))
    p_stars = models.stars(parts["part"].tolist())
    parts[[f"p_{s}_star" for s in STARS]] = p_stars
    tags = tags.merge(parts, on="part", how="left")

    dir_cols = [f"p_{d}" for d in DIRECTIONS]
    star_cols = [f"p_{s}_star" for s in STARS]
    tags["direction"] = np.array(DIRECTIONS)[tags[dir_cols].to_numpy().argmax(1)]
    tags["stars"] = (tags[star_cols].to_numpy().argmax(1) + 1).astype("int8")
    tags["score"] = combine(tags["direction"].to_numpy(), tags["stars"].to_numpy())
    columns = [
        *KEY,
        "aspect",
        "big_aspect",
        "term",
        "part",
        "whole_sentence",
        "doubtful_sense",
        *dir_cols,
        "direction",
        *star_cols,
        "stars",
        "score",
    ]
    return tags[columns].sort_values(KEY + ["aspect"], ignore_index=True)


def is_scored(app_id: int, interim_root: Path, names: dict[str, str]) -> bool:
    """True when the game's scores come from its current tags and these models."""
    game = interim_root / str(app_id)
    output = game / "scores.parquet"
    if not summary_path(output).exists():
        return False
    done = read_summary(output)
    tags_at = read_summary(game / "tags.parquet")["finished_at"]
    return done.get("tags_finished_at") == tags_at and all(
        done.get(k) == v for k, v in names.items()
    )


def score_tags(
    app_id: int,
    interim_root: Path,
    models: Models,
    finder: PartFinder,
    *,
    force: bool = False,
) -> Path | None:
    """Score one game's tags; return the table's path, or None if the game
    has no tags yet or was already scored from the same tags and models (unless
    `force`), so an interrupted run of every game picks up where it stopped."""
    start = time.perf_counter()
    game = interim_root / str(app_id)
    tags_file = game / "tags.parquet"
    if not summary_path(tags_file).exists():
        logger.warning("No finished tags for %d, skipped", app_id)
        return None
    if not force and is_scored(app_id, interim_root, models.names):
        logger.info("Already scored from the same tags and models, skipped")
        return None
    tags = pd.read_parquet(tags_file)
    sentences = pd.read_parquet(game / "sentences.parquet", columns=KEY + ["sentence"])
    sentences = sentences.merge(tags[KEY].drop_duplicates(), on=KEY)
    scores = score_table(tags, sentences, models, finder)
    summary = {
        "app_id": app_id,
        "input": str(tags_file),
        "tags_finished_at": read_summary(tags_file)["finished_at"],
        "tags": len(scores),
        "sentences": len(sentences),
        "whole_sentence_share": round(float(scores["whole_sentence"].mean()), 4),
        "directions": scores["direction"].value_counts().to_dict(),
        "scores": {
            str(k): int(v)
            for k, v in scores["score"].value_counts().sort_index().items()
        },
        **models.names,
        "spacy_model": f"{SPACY_MODEL} {version('en_core_web_sm')}",
        "duration_seconds": round(time.perf_counter() - start),
    }
    logger.info(
        "%d tags scored in %d s: %s",
        len(scores),
        summary["duration_seconds"],
        summary["scores"],
    )
    return write_with_summary(scores, game / "scores.parquet", summary)
