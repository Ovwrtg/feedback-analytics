import pytest

from feedback_analytics.aspects.aspect_list import finest, load_aspects

ASPECTS_YAML = """
aspects:
  - id: gameplay
    name: Gameplay
    description: how it plays
    sub_aspects:
      - id: combat
        name: Combat
        description: fighting
      - id: controls
        name: Controls
        description: keybinds
  - id: graphics
    name: Graphics
    description: how it looks
"""


@pytest.fixture
def aspects(tmp_path):
    path = tmp_path / "aspects.yaml"
    path.write_text(ASPECTS_YAML)
    return load_aspects(path)


def test_big_aspects_are_followed_by_their_sub_aspects(aspects):
    assert [a.id for a in aspects] == ["gameplay", "combat", "controls", "graphics"]
    assert [a.big_aspect for a in aspects] == [
        "gameplay",
        "gameplay",
        "gameplay",
        "graphics",
    ]
    assert [a.is_sub_aspect for a in aspects] == [False, True, True, False]


def test_finest_leaves_out_big_aspects_that_have_sub_aspects(aspects):
    assert [a.id for a in finest(aspects)] == ["combat", "controls", "graphics"]


def test_an_id_used_twice_is_an_error(tmp_path):
    path = tmp_path / "aspects.yaml"
    path.write_text(ASPECTS_YAML.replace("id: controls", "id: combat"))
    with pytest.raises(ValueError, match="combat"):
        load_aspects(path)


def test_real_aspect_list_loads():
    # Guards config/aspects/aspects.yaml itself against typos
    aspects = load_aspects()
    assert all(a.description.strip() for a in aspects)
