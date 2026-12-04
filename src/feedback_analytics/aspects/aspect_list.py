"""The aspect list shared by every game (config/aspects/aspects.yaml, D4, D8).

Two levels: big aspects, most with parts. Sentences are tagged with parts, or
with a big aspect alone; an aspect with no parts (Graphics) is tagged directly.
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
    big_aspect: str  # its own id for a big aspect, its big aspect's for a part
    has_parts: bool = False

    @property
    def is_part(self) -> bool:
        return self.id != self.big_aspect


def load_aspects(path: Path = ASPECTS_FILE) -> list[Aspect]:
    """Every big aspect, each followed by its parts, in the file's order."""
    data = yaml.safe_load(path.read_text())
    aspects = []
    for big in data["aspects"]:
        parts = big.get("parts", [])
        aspects.append(
            Aspect(big["id"], big["name"], big["description"], big["id"], bool(parts))
        )
        aspects += [
            Aspect(part["id"], part["name"], part["description"], big["id"])
            for part in parts
        ]
    ids = [aspect.id for aspect in aspects]
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise ValueError(f"aspect ids used twice: {repeated}")
    return aspects


def finest(aspects: list[Aspect]) -> list[Aspect]:
    """The aspects sentences are mostly tagged with: parts, and big aspects
    without parts. A big aspect with parts is only its parts' summary."""
    return [aspect for aspect in aspects if not aspect.has_parts]
