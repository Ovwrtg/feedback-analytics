"""Tag stage: which aspects each sentence talks about (step 5, D21).

Reads ``<interim_root>/<app_id>/sentences.parquet`` and writes
``<interim_root>/<app_id>/tags.parquet``: one row per sentence and aspect, with
the keywords that found it. Sentences that name no aspect get no row (D7).

The first tagger uses keywords (``config/aspects/keywords.yaml``): a sentence
gets every sub-aspect whose keywords it contains, so several or none. A big
aspect's own keywords ("gameplay", "multiplayer") tag it alone only when none of
its sub-aspects is found in the same sentence (D8). The matching rules are
written at the top of the keywords file.
"""

import hashlib
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from feedback_analytics.aspects.aspect_list import Aspect
from feedback_analytics.summary import summary_path, write_with_summary

KEYWORDS_FILE = Path("config/aspects/keywords.yaml")

# How the special characters of a keyword are matched in a sentence.
_BETWEEN_WORDS = r"[\s-]*"  # a space: a space, a hyphen or nothing
_APOSTROPHE = r"['’]?"  # an apostrophe: optional, straight or curly
_ANY_ENDING = r"\w*"  # a trailing *: any ending

logger = logging.getLogger(__name__)


def normalise(text: str) -> str:
    """The form keywords and matched text are compared in: lower case, without
    spaces, hyphens, apostrophes or the trailing *."""
    return re.sub(r"[\s\-'’*]", "", text.lower())


@dataclass(frozen=True)
class Keywords:
    """Each keyword's aspect, and the phrases that tag nothing."""

    aspect_of: dict[str, str]  # keyword as written in the file -> aspect id
    ignore: tuple[str, ...]
    source_hash: str  # first 12 hex digits of the file's SHA-256

    def all_phrases(self) -> list[str]:
        return [*self.aspect_of, *self.ignore]


def load_keywords(aspects: list[Aspect], path: Path = KEYWORDS_FILE) -> Keywords:
    """Read the keywords file and check it against the aspect list."""
    raw = path.read_bytes()
    data = yaml.safe_load(raw)
    known = {aspect.id for aspect in aspects}
    unknown = sorted(set(data["keywords"]) - known)
    if unknown:
        raise ValueError(f"keywords for aspects not in the list: {unknown}")
    aspect_of = {
        str(keyword): aspect_id
        for aspect_id, keywords in data["keywords"].items()
        for keyword in keywords or []
    }
    ignore = tuple(str(phrase) for phrase in data.get("ignore") or [])
    # Two phrases with the same normalised form ("co op" and "coop") would be
    # the same pattern, and only one of them could ever be reported.
    written = [str(k) for keywords in data["keywords"].values() for k in keywords or []]
    forms = Counter(normalise(phrase) for phrase in [*written, *ignore])
    repeated = sorted(form for form, n in forms.items() if n > 1)
    if repeated:
        raise ValueError(f"keywords written twice (spaces ignored): {repeated}")
    digest = hashlib.sha256(raw).hexdigest()[:12]
    return Keywords(aspect_of, ignore, digest)


def _pieces(phrase: str) -> list[str]:
    """A phrase as the regex pieces that match each of its characters."""
    special = {" ": _BETWEEN_WORDS, "'": _APOSTROPHE, "’": _APOSTROPHE}
    pieces = []
    for i, char in enumerate(phrase.lower()):
        if char == "*" and i == len(phrase) - 1:
            pieces.append(_ANY_ENDING)
        else:
            pieces.append(special.get(char, re.escape(char)))
    return pieces


def _trie_pattern(phrases: list[str]) -> str:
    """One regex for all phrases, as a trie: phrases sharing a start share its
    pattern, so the regex tries each character once instead of each phrase.
    At every branch the longer continuation comes first, so the longest phrase
    that fits wins."""
    trie: dict = {}
    for phrase in phrases:
        node = trie
        for piece in _pieces(phrase):
            node = node.setdefault(piece, {})
        node[""] = {}  # a phrase ends here

    def build(node: dict) -> str:
        branches = [piece + build(child) for piece, child in node.items() if piece]
        if "" in node:
            branches.append("")  # stopping here is the last choice
        if len(branches) == 1:
            return branches[0]
        return "(?:" + "|".join(branches) + ")"

    return build(trie)


class Tagger:
    """Finds the aspects a sentence talks about."""

    def __init__(self, aspects: list[Aspect], keywords: Keywords):
        self.aspects = {aspect.id: aspect for aspect in aspects}
        self.keywords = keywords
        # Whole words only, and not right after a hyphen: "never-ending" is not
        # "ending", "i-frames" is not "frames".
        pattern = _trie_pattern(keywords.all_phrases())
        self._regex = re.compile(rf"(?<![\w-]){pattern}(?!\w)", re.IGNORECASE)
        self._by_form = {normalise(k): k for k in keywords.aspect_of}
        self._ignored = {normalise(p) for p in keywords.ignore}
        # For the rare matches the quick lookup misses (keywords ending in *,
        # letters whose lower case differs, like the Turkish "İ"): each phrase's
        # own pattern, ignored phrases first, then the longest keywords first.
        in_order = [*keywords.ignore, *sorted(keywords.aspect_of, key=len)[::-1]]
        self._one_by_one = [
            (phrase, re.compile("".join(_pieces(phrase)), re.IGNORECASE))
            for phrase in in_order
        ]

    def _keyword(self, matched: str) -> str | None:
        """The keyword a piece of matched text came from; None if ignored."""
        form = normalise(matched)
        if form in self._ignored:
            return None
        if form in self._by_form:
            return self._by_form[form]
        for phrase, pattern in self._one_by_one:
            if pattern.fullmatch(matched):
                return phrase if phrase in self.keywords.aspect_of else None
        raise AssertionError(f"matched text from no keyword: {matched!r}")

    def tag(self, sentence: str) -> dict[str, list[tuple[str, str]]]:
        """Aspect id -> its (keyword, text as written) pairs, in sentence order."""
        found: dict[str, list[tuple[str, str]]] = {}
        for match in self._regex.finditer(sentence):
            keyword = self._keyword(match.group())
            if keyword is not None:
                aspect_id = self.keywords.aspect_of[keyword]
                found.setdefault(aspect_id, []).append((keyword, match.group()))
        # A big aspect alone only when none of its sub-aspects was found.
        covered = {
            self.aspects[a].big_aspect for a in found if self.aspects[a].is_sub_aspect
        }
        return {
            aspect_id: hits
            for aspect_id, hits in found.items()
            if not (self.aspects[aspect_id].has_sub_aspects and aspect_id in covered)
        }


def tag_table(
    sentences: pd.DataFrame,
    tagger: Tagger,
    doubtful: frozenset[str] = frozenset(),
) -> pd.DataFrame:
    """One row per (sentence, aspect) for every aspect a sentence talks about.

    `doubtful_sense` is true when every keyword that found the aspect means
    something else in this game (`doubtful`, from the word-sense check). Such
    rows are kept, and left out of the counts by default (D16).
    """
    rows = []
    keys = sentences[["app_id", "recommendationid", "sentence_index"]].itertuples(
        index=False
    )
    for key, sentence in zip(keys, sentences["sentence"], strict=True):
        for aspect_id, hits in tagger.tag(sentence).items():
            rows.append(
                (
                    *key,
                    aspect_id,
                    tagger.aspects[aspect_id].big_aspect,
                    [keyword for keyword, _ in hits],
                    [text for _, text in hits],
                    all(keyword in doubtful for keyword, _ in hits),
                )
            )
    columns = [
        "app_id",
        "recommendationid",
        "sentence_index",
        "aspect",
        "big_aspect",
        "keywords",
        "terms",
        "doubtful_sense",
    ]
    tags = pd.DataFrame(rows, columns=columns)
    return tags.astype(
        {
            "app_id": "int64",
            "recommendationid": "str",
            "sentence_index": "int64",
            "aspect": "str",
            "big_aspect": "str",
            "doubtful_sense": "bool",
        }
    )


def tag_sentences(
    app_id: int,
    interim_root: Path,
    tagger: Tagger,
    doubtful: frozenset[str] = frozenset(),
) -> Path | None:
    """Tag one game's sentences; return the table's path, or None if the game
    hasn't been split yet (its sentences have no summary). `doubtful`: the
    game's keywords the word-sense check flagged."""
    start = time.perf_counter()
    source = interim_root / str(app_id) / "sentences.parquet"
    if not summary_path(source).exists():
        logger.warning("No finished sentences for %d, skipped", app_id)
        return None
    sentences = pd.read_parquet(source)
    tags = tag_table(sentences, tagger, doubtful)
    n_tagged = tags[["recommendationid", "sentence_index"]].drop_duplicates()
    summary = {
        "app_id": app_id,
        "input": str(source),
        "sentences": len(sentences),
        "sentences_tagged": len(n_tagged),
        "reviews": int(sentences["recommendationid"].nunique()),
        "reviews_tagged": int(tags["recommendationid"].nunique()),
        "tags": len(tags),
        "tags_per_aspect": tags["aspect"].value_counts().to_dict(),
        "doubtful_keywords": sorted(doubtful),
        "tags_doubtful": int(tags["doubtful_sense"].sum()),
        "tagger": f"keywords {tagger.keywords.source_hash}",
        "duration_seconds": round(time.perf_counter() - start),
    }
    logger.info(
        "%d of %d sentences tagged (%.0f%%), %d tags",
        summary["sentences_tagged"],
        summary["sentences"],
        100 * summary["sentences_tagged"] / max(summary["sentences"], 1),
        summary["tags"],
    )
    output = interim_root / str(app_id) / "tags.parquet"
    return write_with_summary(tags, output, summary)
