import pytest

from feedback_analytics.config import load_games, select_games

GAMES_YAML = """
games:
  - app_id: 1
    name: "On: a game"
    languages: [english, spanish]
    enabled: true
  - app_id: 2
    name: Off
    languages: [english]
    enabled: false
"""


@pytest.fixture
def games(tmp_path):
    path = tmp_path / "games.yaml"
    path.write_text(GAMES_YAML)
    return load_games(path)


def test_loads_games(games):
    assert [g.app_id for g in games] == [1, 2]
    assert games[0].name == "On: a game"
    assert games[0].languages == ("english", "spanish")


def test_selects_only_enabled_games_by_default(games):
    assert [g.app_id for g in select_games(games)] == [1]


def test_selects_one_game_even_if_disabled(games):
    assert [g.app_id for g in select_games(games, 2)] == [2]


def test_unknown_game_is_an_error(games):
    with pytest.raises(ValueError, match="99"):
        select_games(games, 99)


def test_real_games_file_loads():
    # Guards config/games.yaml itself against typos
    assert select_games(load_games())
