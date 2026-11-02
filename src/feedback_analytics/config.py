"""Project settings: which games to process (config/games.yaml)."""

from dataclasses import dataclass
from pathlib import Path

import yaml

GAMES_FILE = Path("config/games.yaml")


@dataclass(frozen=True)
class Game:
    app_id: int
    name: str
    languages: tuple[str, ...]
    enabled: bool


def load_games(path: Path = GAMES_FILE) -> list[Game]:
    # safe_load builds only plain dicts, lists and strings; yaml.load could
    # construct arbitrary Python objects from tags in the file.
    data = yaml.safe_load(path.read_text())
    return [
        Game(
            app_id=int(entry["app_id"]),
            name=entry["name"],
            languages=tuple(entry["languages"]),
            enabled=entry["enabled"],
        )
        for entry in data["games"]
    ]


def select_games(games: list[Game], app_id: int | None = None) -> list[Game]:
    """The enabled games, or only `app_id` (even if disabled) when given."""
    if app_id is None:
        return [game for game in games if game.enabled]
    selected = [game for game in games if game.app_id == app_id]
    if not selected:
        raise ValueError(f"app_id {app_id} is not in the games file")
    return selected
