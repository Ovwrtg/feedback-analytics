"""The README's results chart: how players feel about each big aspect, per game.

Reads each counted game's ``aspects.parquet`` and its summary (step 7) and
draws one grid: games down the side, sorted by Steam's recommended share, the
8 big aspects across, each cell the average feeling of the reviews that
mention it (-2 hated ... +2 loved). Blue is good and orange bad, as on the
website. Cells mentioned by too few reviews are left blank.

Two files, one for GitHub's light theme and one for its dark theme, so the
README can pick with ``<picture>``. matplotlib is imported inside the drawing
function: it is a dev tool, not part of the pipeline.
"""

from pathlib import Path

import pandas as pd

from feedback_analytics.aspects.aspect_list import Aspect
from feedback_analytics.config import Game
from feedback_analytics.summary import read_summary

FIGURES = Path("reports/figures")
# Below this many reviews an average is mostly chance: the cell stays blank.
MIN_REVIEWS = 50
THEMES = {
    "light": {"bg": "#ffffff", "ink": "#1f2328", "muted": "#59636e", "mid": "#f2f1f3"},
    "dark": {"bg": "#0d1117", "ink": "#e6edf3", "muted": "#9198a1", "mid": "#2a2d33"},
}
ORANGE, LIGHT_ORANGE, LIGHT_BLUE, BLUE = "#c4581c", "#f0a879", "#86b8ec", "#2370cd"


def feelings_grid(
    games: list[Game], aspects: list[Aspect], processed_root: Path
) -> tuple[pd.DataFrame, pd.Series]:
    """Average feeling per game (rows) and big aspect (columns), blank where
    fewer than MIN_REVIEWS reviews mention it; and each game's recommended
    share. Rows sorted by that share, highest first. Games not counted with
    scores yet are left out."""
    bigs = [a for a in aspects if not a.is_sub_aspect]
    rows, recommended = {}, {}
    for game in games:
        path = processed_root / str(game.app_id) / "aspects.parquet"
        if not path.exists():
            continue
        table = pd.read_parquet(path).set_index("aspect")
        if "average_score" not in table:
            continue
        ids = [a.id for a in bigs]
        enough = table.loc[ids, "reviews"] >= MIN_REVIEWS
        rows[game.name] = table.loc[ids, "average_score"].where(enough)
        recommended[game.name] = read_summary(path)["recommended_share"]
    grid = pd.DataFrame(rows).T
    grid.columns = [a.name for a in bigs]
    share = pd.Series(recommended, name="recommended").sort_values(ascending=False)
    return grid.loc[share.index], share


def signed(value: float) -> str:
    """+1.2, −0.4 (a real minus sign), and 0.0 for anything that rounds to 0."""
    text = f"{abs(value):.1f}"
    if text == "0.0":
        return text
    return ("+" if value > 0 else "−") + text


def draw_grid(grid: pd.DataFrame, share: pd.Series, output: Path, theme: str) -> Path:
    """Draw the grid in one theme and save it as a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    t = THEMES[theme]
    cmap = LinearSegmentedColormap.from_list(
        "feeling", [ORANGE, LIGHT_ORANGE, t["mid"], LIGHT_BLUE, BLUE]
    ).with_extremes(bad=t["bg"])
    n_rows, n_cols = grid.shape
    fig, ax = plt.subplots(figsize=(1.05 * n_cols + 3.6, 0.36 * n_rows + 1.9))
    fig.patch.set_facecolor(t["bg"])
    ax.set_facecolor(t["bg"])
    ax.imshow(grid.to_numpy(dtype=float), cmap=cmap, vmin=-1.5, vmax=1.5, aspect="auto")
    # A thin gap between cells, in the background colour.
    ax.set_xticks([x - 0.5 for x in range(1, n_cols)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, n_rows)], minor=True)
    ax.grid(which="minor", color=t["bg"], linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.set_xticks(
        range(n_cols),
        grid.columns,
        rotation=30,
        ha="right",
        color=t["ink"],
        fontsize=10,
    )
    labels = [f"{name}  {share[name]:.0%}" for name in grid.index]
    ax.set_yticks(range(n_rows), labels, color=t["ink"], fontsize=10)
    for side in ax.spines.values():
        side.set_visible(False)
    for (i, j), value in pd.DataFrame(grid.to_numpy(dtype=float)).stack().items():
        r, g, b, _ = cmap((value + 1.5) / 3)
        light_cell = 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.5
        ax.text(
            j,
            i,
            signed(value),
            ha="center",
            va="center",
            fontsize=8.5,
            color="#1f2328" if light_cell else "#ffffff",
        )
    ax.set_title(
        "How players feel about each part of the game",
        loc="left",
        color=t["ink"],
        fontsize=13,
        fontweight="bold",
        pad=26,
    )
    ax.text(
        0,
        1.012,
        "Average of the reviews that mention it: −2 hated … +2 loved. "
        "Games sorted by Steam's recommended share (beside each name).",
        transform=ax.transAxes,
        color=t["muted"],
        fontsize=9,
        va="bottom",
    )
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor=t["bg"])
    plt.close(fig)
    return output


def plot_results(
    games: list[Game],
    aspects: list[Aspect],
    processed_root: Path,
    output_dir: Path = FIGURES,
) -> list[Path]:
    """Write the results chart in both themes; return the files."""
    grid, share = feelings_grid(games, aspects, processed_root)
    return [
        draw_grid(grid, share, output_dir / f"feelings-{theme}.png", theme)
        for theme in THEMES
    ]
