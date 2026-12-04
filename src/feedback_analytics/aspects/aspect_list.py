"""The aspect list shared by every game (config/aspects/aspects.yaml, D4, D8).

Two levels: big aspects, most with sub-aspects (also called parts). Sentences
are tagged with sub-aspects, or with a big aspect alone; an aspect with no
sub-aspects (Graphics) is tagged directly.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

ASPECTS_FILE = Path("config/aspects/aspects.yaml")


@dataclass(frozen=True)
class Aspect:
    id: str
    name: str
    description: str
    big_aspect: str  # its own id for a big aspect, its big aspect's for a sub-aspect
    has_sub_aspects: bool = False

    @property
    def is_sub_aspect(self) -> bool:
        return self.id != self.big_aspect


def load_aspects(path: Path = ASPECTS_FILE) -> list[Aspect]:
    """Every big aspect, each followed by its sub-aspects, in the file's order."""
    data = yaml.safe_load(path.read_text())
    aspects = []
    for big in data["aspects"]:
        subs = big.get("sub_aspects", [])
        aspects.append(
            Aspect(big["id"], big["name"], big["description"], big["id"], bool(subs))
        )
        aspects += [
            Aspect(sub["id"], sub["name"], sub["description"], big["id"])
            for sub in subs
        ]
    ids = [aspect.id for aspect in aspects]
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise ValueError(f"aspect ids used twice: {repeated}")
    return aspects


def finest(aspects: list[Aspect]) -> list[Aspect]:
    """The aspects sentences are mostly tagged with: sub-aspects, and big
    aspects without sub-aspects. A big aspect with sub-aspects is only their
    summary."""
    return [aspect for aspect in aspects if not aspect.has_sub_aspects]
