import pandas as pd

from feedback_analytics.analysis.figures import feelings_grid, plot_results, signed
from feedback_analytics.aspects.aspect_list import Aspect
from feedback_analytics.config import Game
from feedback_analytics.summary import write_with_summary

ASPECTS = [
    Aspect("gameplay", "Gameplay", "-", "gameplay", has_sub_aspects=True),
    Aspect("combat", "Combat", "-", "gameplay"),
    Aspect("graphics", "Graphics", "-", "graphics"),
]


def write_counts(root, app_id, recommended, scores, reviews):
    table = pd.DataFrame(
        {
            "aspect": ["gameplay", "combat", "graphics"],
            "reviews": reviews,
            "average_score": scores,
        }
    )
    write_with_summary(
        table,
        root / str(app_id) / "aspects.parquet",
        {"recommended_share": recommended},
    )


def test_feelings_grid_sorts_games_by_recommended_and_blanks_rare_aspects(tmp_path):
    write_counts(tmp_path, 1, 0.7, [0.5, 0.2, -0.3], [400, 100, 20])
    write_counts(tmp_path, 2, 0.9, [1.0, 0.8, 1.2], [300, 90, 80])
    games = [
        Game(1, "Low", ("english",), True),
        Game(2, "High", ("english",), True),
        Game(3, "Not counted", ("english",), True),
    ]
    grid, share = feelings_grid(games, ASPECTS, tmp_path)
    assert list(grid.index) == ["High", "Low"]
    assert list(grid.columns) == ["Gameplay", "Graphics"]
    assert pd.isna(grid.loc["Low", "Graphics"])  # 20 reviews: too few
    assert share["High"] == 0.9


def test_signed_writes_a_real_minus_and_a_plain_zero():
    assert [signed(v) for v in (1.24, -0.36, -0.04, 0.0)] == [
        "+1.2",
        "−0.4",
        "0.0",
        "0.0",
    ]


def test_plot_results_writes_a_light_and_a_dark_chart(tmp_path):
    write_counts(tmp_path, 1, 0.7, [0.5, 0.2, -0.3], [400, 100, 200])
    paths = plot_results(
        [Game(1, "A", ("english",), True)], ASPECTS, tmp_path, tmp_path / "out"
    )
    assert [p.name for p in paths] == ["feelings-light.png", "feelings-dark.png"]
    assert all(p.stat().st_size > 0 for p in paths)
