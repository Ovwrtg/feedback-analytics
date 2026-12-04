"""The report page of step 4's check: the groups, in the order to read them.

Gaps first (what the list misses), then splits (aspects players don't keep
apart), then aspects no group is nearest to. Covered and verdict groups are
folded away. Holds review text, so it stays in ``data/`` and is never committed.
"""

import html
from pathlib import Path

import pandas as pd

from feedback_analytics.aspects.aspect_list import Aspect
from feedback_analytics.aspects.check import N_CENTRAL_EXAMPLES, VERDICT
from feedback_analytics.summary import read_summary

# A game counts as part of a group from this share of the group's sentences.
# The sample is balanced, so a group spread evenly over ten games gives 10%.
GAME_SHARE = 0.05
KIND_COLOURS = {
    "gap": "#d1495b",
    "split": "#edae49",
    "near_verdict": "#8e6fc1",
    "covered": "#66a182",
    "verdict": "#8d96a3",
    "unassigned": "#d9d9d9",
}

STYLE = """
body { font-family: system-ui, sans-serif; max-width: 1100px; margin: 2rem auto;
       padding: 0 1rem; color: #222; line-height: 1.45; }
h1 { margin-bottom: .2rem; }
h2 { margin-top: 2.5rem; border-bottom: 2px solid #eee; padding-bottom: .3rem; }
.lead { color: #555; }
.card { border: 1px solid #ddd; border-left: 6px solid var(--c); border-radius: 6px;
        padding: .8rem 1rem; margin: 1rem 0; }
.card h3 { margin: 0 0 .3rem; font-size: 1.05rem; }
.meta { color: #555; font-size: .92rem; }
.words span { display: inline-block; background: #f1f1f1; border-radius: 4px;
              padding: 0 .4rem; margin: .15rem .2rem 0 0; font-size: .9rem; }
ul.examples { margin: .5rem 0 0; padding-left: 1.2rem; }
ul.examples li.random { color: #777; }
details { margin: .4rem 0; }
summary { cursor: pointer; }
table { border-collapse: collapse; width: 100%; font-size: .92rem; }
td, th { text-align: left; padding: .25rem .5rem; border-bottom: 1px solid #eee;
         vertical-align: top; }
.dot { display: inline-block; width: .8rem; height: .8rem; border-radius: 50%;
       background: var(--c); margin-right: .3rem; vertical-align: -1px; }
"""


def aspect_label(aspects: list[Aspect]) -> dict[str, str]:
    """'Gameplay › Combat' for a part, 'Graphics' for a big aspect."""
    names = {aspect.id: aspect.name for aspect in aspects}
    labels = {
        aspect.id: f"{names[aspect.big_aspect]} › {aspect.name}"
        if aspect.is_part
        else aspect.name
        for aspect in aspects
    }
    return labels | {VERDICT: "Verdict"}


def game_mix(sentences: pd.DataFrame) -> pd.DataFrame:
    """Each group's share of sentences from each game (rows: groups)."""
    counts = pd.crosstab(sentences["group"], sentences["app_id"])
    return counts.div(counts.sum(axis=1), axis=0)


def describe_games(shares: pd.Series, game_names: dict[int, str]) -> str:
    """'in 3 of 10 games: Valheim 61%, Terraria 20%, …'"""
    present = shares[shares >= GAME_SHARE].sort_values(ascending=False)
    listed = ", ".join(
        f"{html.escape(game_names.get(app_id, str(app_id)))} {share:.0%}"
        for app_id, share in present.items()
    )
    return f"in {len(present)} of {len(shares)} games: {listed}"


def card(row: pd.Series, labels: dict[str, str], games: str) -> str:
    """One group, written out in full."""
    words = "".join(f"<span>{html.escape(w)}</span>" for w in row["top_words"])
    examples = "".join(
        f'<li class="{"random" if i >= N_CENTRAL_EXAMPLES else ""}">'
        f"{html.escape(text)}</li>"
        for i, text in enumerate(row["examples"])
    )
    nearest = (
        f"nearest: <b>{labels[row['nearest']]}</b> "
        f"({row['nearest_similarity']:.2f}), then {labels[row['second']]} "
        f"({row['second_similarity']:.2f}); verdict {row['verdict_similarity']:.2f}"
    )
    return f"""
<div class="card" style="--c:{KIND_COLOURS[row["kind"]]}">
  <h3>Group {row["group"]} · {row["sentences"]:,} sentences,
      written {row["times_written"]:,} times</h3>
  <div class="meta">{nearest}</div>
  <div class="meta">{games}</div>
  <div class="words">{words}</div>
  <ul class="examples">{examples}</ul>
</div>"""


def map_figure(sentences: pd.DataFrame, groups: pd.DataFrame) -> str:
    """The map of the groups as an HTML fragment (plotly, works offline)."""
    import plotly.graph_objects as go

    drawn = sentences.dropna(subset=["map_x"])
    kind = groups.set_index("group")["kind"]
    words = groups.set_index("group")["top_words"].map(lambda w: ", ".join(w[:4]))
    figure = go.Figure()
    for name in ["unassigned", "covered", "verdict", "near_verdict", "split", "gap"]:
        points = drawn[drawn["group"].map(kind).fillna("unassigned") == name]
        figure.add_trace(
            go.Scattergl(
                x=points["map_x"],
                y=points["map_y"],
                mode="markers",
                name=name,
                marker={"size": 3, "color": KIND_COLOURS[name], "opacity": 0.6},
                text=[
                    f"group {g}: {words.get(g, '')}" if g >= 0 else "unassigned"
                    for g in points["group"]
                ],
                hoverinfo="text",
            )
        )
    figure.update_layout(
        height=650,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        xaxis={"visible": False},
        yaxis={"visible": False},
        plot_bgcolor="white",
        legend={"itemsizing": "constant"},
    )
    return figure.to_html(full_html=False, include_plotlyjs=True)


def build_report(
    groups: pd.DataFrame,
    sentences: pd.DataFrame,
    aspects: list[Aspect],
    game_names: dict[int, str],
    summary: dict,
    map_html: str = "",
) -> str:
    """The whole page as a string."""
    labels = aspect_label(aspects)
    mix = game_mix(sentences[sentences["group"] >= 0])

    def cards(rows: pd.DataFrame) -> str:
        return "".join(
            card(row, labels, describe_games(mix.loc[row["group"]], game_names))
            for _, row in rows.iterrows()
        )

    by_size = groups.sort_values("times_written", ascending=False)
    gaps = by_size[by_size["kind"] == "gap"]
    splits = by_size[by_size["kind"] == "split"]
    near_verdict = by_size[by_size["kind"] == "near_verdict"]
    covered = by_size[by_size["kind"] == "covered"]
    verdicts = by_size[by_size["kind"] == "verdict"]

    split_cards = cards(splits.sort_values("same_big_aspect", kind="stable"))

    # Aspects with no group nearest to them: too rare to form a group, or a
    # description that doesn't sound like what players write.
    compared = summary["aspects_compared"]
    landed = set(groups.loc[groups["kind"] != "verdict", "nearest"])
    lonely = [labels[a] for a in compared if a not in landed]

    covered_blocks = []
    for aspect in compared:
        rows = covered[covered["nearest"] == aspect]
        if rows.empty:
            continue
        lines = "".join(
            f"<tr><td>{r['group']}</td><td>{r['sentences']:,}</td>"
            f"<td>{r['nearest_similarity']:.2f}</td>"
            f"<td>{html.escape(', '.join(r['top_words'][:6]))}</td></tr>"
            for _, r in rows.iterrows()
        )
        covered_blocks.append(
            f"<details><summary>{labels[aspect]}: {len(rows)} groups, "
            f"{rows['sentences'].sum():,} sentences</summary><table>"
            "<tr><th>Group</th><th>Sentences</th><th>Similarity</th>"
            f"<th>Top words</th></tr>{lines}</table></details>"
        )
    verdict_lines = "".join(
        f"<tr><td>{r['group']}</td><td>{r['sentences']:,}</td>"
        f"<td>{html.escape(', '.join(r['top_words'][:6]))}</td></tr>"
        for _, r in verdicts.iterrows()
    )

    settings = summary["settings"]
    kinds = summary["kinds"]
    legend = " ".join(
        f'<span class="dot" style="--c:{c}"></span>{k}' for k, c in KIND_COLOURS.items()
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Aspect list check</title><style>{STYLE}</style></head><body>
<h1>Aspect list check</h1>
<p class="lead">{summary["sentences"]:,} sentences ({settings["sample_per_game"]:,}
distinct wordings from each of {len(settings["games"])} games) in
{summary["groups"]} groups; {summary["unassigned_share"]:.0%} joined no group.
{kinds.get("gap", 0)} gaps, {kinds.get("split", 0)} splits,
{kinds.get("near_verdict", 0)} near the verdict,
{kinds.get("covered", 0)} covered, {kinds.get("verdict", 0)} verdicts.
Gap: nearest aspect below {settings["gap_below"]}. Split: second nearest within
{settings["split_within"]} of the nearest.</p>

<h2>Map</h2>
<p class="meta">{legend}. Each dot is a sentence; hover for its group's top
words. Close dots are close in meaning, but the grouping itself happens in
more dimensions, so a group can look scattered here.</p>
{map_html}

<h2>Gaps: close to no aspect ({len(gaps)})</h2>
<p class="meta">What the list may miss. A gap in several games may join the
list; a gap in one game is a candidate for that game's own topics. Biggest
first. Grey examples are random members; the others are the most central.</p>
{cards(gaps)}

<h2>Splits: as close to two aspects ({len(splits)})</h2>
<p class="meta">Players may not keep these two apart. Splits across two big
aspects come first: they change the numbers on the game page. Splits within
one big aspect change only its parts' numbers.</p>
{split_cards}

<h2>Near the verdict ({len(near_verdict)})</h2>
<p class="meta">Nearest to "great game, 10/10", but an aspect almost as near.
Sentences like "X game" sound like verdicts whatever X is, so these can be
praise or blame for an aspect, or something the list misses (other games, the
series, the studio).</p>
{cards(near_verdict)}

<h2>Aspects no group is nearest to ({len(lonely)})</h2>
<p class="meta">Too rare to form a group of their own, or a description that
doesn't sound like what players write.</p>
<ul>{"".join(f"<li>{name}</li>" for name in lonely)}</ul>

<h2>Covered ({len(covered)})</h2>
<p class="meta">Clearly nearest to one aspect. Skim for groups that don't
belong where they landed.</p>
{"".join(covered_blocks)}

<h2>Verdicts ({len(verdicts)})</h2>
<p class="meta">Clearly nearer "great game, 10/10" than any aspect. Skim the
top words for anything that isn't a verdict.</p>
<details><summary>Show</summary><table>
<tr><th>Group</th><th>Sentences</th><th>Top words</th></tr>{verdict_lines}
</table></details>
</body></html>
"""


def write_report(
    output_dir: Path, aspects: list[Aspect], game_names: dict[int, str]
) -> Path:
    """Write ``report.html`` from the check's output in ``output_dir``."""
    groups = pd.read_parquet(output_dir / "groups.parquet")
    sentences = pd.read_parquet(output_dir / "sentences.parquet")
    summary = read_summary(output_dir / "groups.parquet")
    page = build_report(
        groups,
        sentences,
        aspects,
        game_names,
        summary,
        map_html=map_figure(sentences, groups),
    )
    output = output_dir / "report.html"
    output.write_text(page)
    return output
