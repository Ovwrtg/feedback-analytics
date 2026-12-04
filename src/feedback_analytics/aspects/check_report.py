"""The report page of step 4's check: the groups, in the order to read them.

Gaps first (what the list misses), then splits (aspects players don't keep
apart), then groups near the general verdict, then groups that are mostly one
game (that game's own names: they can't show what the shared list misses), then
aspects no group is nearest to. Covered and general-verdict groups are folded
away. Every group has a dropdown for the reader's decision; decisions are kept
in the browser and saved as a file. Holds review text, so it stays in
``data/`` and is never committed.
"""

import html
import json
from pathlib import Path

import pandas as pd

from feedback_analytics.aspects.aspect_list import Aspect
from feedback_analytics.aspects.check import N_CENTRAL_EXAMPLES, VERDICT
from feedback_analytics.summary import read_summary

# A game counts as part of a group from this share of the group's sentences.
# The sample is balanced, so a group spread evenly over ten games gives 10%.
GAME_SHARE = 0.05
# From this share of its sentences from one game, a group is that game's own:
# its card goes to the "mostly one game" section.
ONE_GAME_SHARE = 0.9
KIND_NAMES = {
    "gap": "Gap",
    "split": "Split",
    "near_verdict": "Near general verdict",
    "verdict": "General verdict",
    "covered": "Covered",
    "unassigned": "Unassigned",
}
KIND_COLOURS = {
    "gap": "#d1495b",
    "split": "#edae49",
    "near_verdict": "#8fbcef",
    "verdict": "#2f6fd6",
    "covered": "#4f9d69",
    "unassigned": "#d9d9d9",
}
DECISIONS = {
    "": "— decide —",
    "fits": "Fits an aspect →",
    "missing": "Missing from the list",
    "own_topic": "This game's own topic",
    "verdict": "General verdict: no aspect",
    "nonsense": "Nonsense / ignore",
    "unsure": "Not sure",
}

STYLE = """
body { font-family: system-ui, sans-serif; max-width: 1150px; margin: 2rem auto;
       padding: 0 1rem 6rem; color: #222; line-height: 1.45; }
h1 { margin-bottom: .2rem; }
h2 { margin-top: 2.5rem; border-bottom: 2px solid #eee; padding-bottom: .3rem; }
.lead, .meta { color: #555; }
.meta { font-size: .92rem; }
.card { display: grid; grid-template-columns: 1fr 15rem; gap: 1rem;
        border: 1px solid #ddd; border-left: 6px solid var(--c); border-radius: 6px;
        padding: .8rem 1rem; margin: 1rem 0; }
.card.done { background: #f7faf7; }
.card h3 { margin: 0 0 .3rem; font-size: 1.05rem; }
.words span { display: inline-block; background: #f1f1f1; border-radius: 4px;
              padding: 0 .4rem; margin: .15rem .2rem 0 0; font-size: .9rem; }
ul.examples { margin: .5rem 0 0; padding-left: 1.2rem; }
ul.examples li.random { color: #777; }
.decision select, .decision input { width: 100%; margin-bottom: .35rem;
       font: inherit; font-size: .9rem; padding: .2rem; box-sizing: border-box; }
.decision .aspect { display: none; }
.decision.fits .aspect { display: block; }
td .decision { display: flex; gap: .3rem; min-width: 26rem; }
td .decision select, td .decision input { margin: 0; }
details { margin: .4rem 0; }
summary { cursor: pointer; }
table { border-collapse: collapse; width: 100%; font-size: .92rem; }
td, th { text-align: left; padding: .25rem .5rem; border-bottom: 1px solid #eee;
         vertical-align: top; }
.dot { display: inline-block; width: .8rem; height: .8rem; border-radius: 50%;
       background: var(--c); margin: 0 .2rem 0 .6rem; vertical-align: -1px; }
#bar { position: fixed; bottom: 0; left: 0; right: 0; background: #fff;
       border-top: 1px solid #ddd; padding: .6rem 1rem; display: flex;
       gap: 1rem; align-items: center; justify-content: center; }
#bar button { font: inherit; padding: .3rem .9rem; cursor: pointer; }
"""

SCRIPT = """
const KEY = "aspect-check:" + RUN.grouped_at;
const saved = JSON.parse(localStorage.getItem(KEY) || "{}");

function record(box) {
  const group = box.dataset.group;
  const decision = box.querySelector(".choice").value;
  box.classList.toggle("fits", decision === "fits");
  box.closest(".card")?.classList.toggle("done", decision !== "");
  saved[group] = {
    decision: decision,
    aspect: box.querySelector(".aspect").value,
    note: box.querySelector(".note").value,
  };
  localStorage.setItem(KEY, JSON.stringify(saved));
  count();
}

function count() {
  const decided = (g) => saved[g] && saved[g].decision !== "";
  const cards = RUN.cards.filter(decided).length;
  const all = Object.keys(saved).filter(decided).length;
  document.getElementById("count").textContent =
    cards + " of " + RUN.cards.length + " cards decided; " +
    (all - cards) + " folded groups marked";
}

for (const box of document.querySelectorAll(".decision")) {
  const old = saved[box.dataset.group];
  if (old) {
    box.querySelector(".choice").value = old.decision;
    box.querySelector(".aspect").value = old.aspect;
    box.querySelector(".note").value = old.note;
  }
  box.addEventListener("input", () => record(box));
  record(box);
}

document.getElementById("save").addEventListener("click", () => {
  const decisions = Object.entries(saved)
    .filter(([, d]) => d.decision !== "" || d.note !== "")
    .map(([group, d]) => ({ group: Number(group), ...RUN.groups[group], ...d }));
  const file = new Blob(
    [JSON.stringify({ grouped_at: RUN.grouped_at, decisions: decisions }, null, 2)],
    { type: "application/json" },
  );
  const link = document.createElement("a");
  link.href = URL.createObjectURL(file);
  link.download = "group-decisions.json";
  link.click();
});
"""


def aspect_label(aspects: list[Aspect]) -> dict[str, str]:
    """'Gameplay › Combat' for a sub-aspect, 'Graphics' for a big aspect."""
    names = {aspect.id: aspect.name for aspect in aspects}
    labels = {
        aspect.id: f"{names[aspect.big_aspect]} › {aspect.name}"
        if aspect.is_sub_aspect
        else aspect.name
        for aspect in aspects
    }
    return labels | {VERDICT: "General verdict"}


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


def decision_box(group: int, aspect_options: str) -> str:
    """The reader's decision on one group: what it is, which aspect, a note."""
    choices = "".join(f'<option value="{v}">{t}</option>' for v, t in DECISIONS.items())
    return (
        f'<div class="decision" data-group="{group}">'
        f'<select class="choice">{choices}</select>'
        f'<select class="aspect"><option value="">which aspect?</option>'
        f"{aspect_options}</select>"
        '<input class="note" placeholder="note (optional)"></div>'
    )


def card(row: pd.Series, labels: dict[str, str], games: str, box: str) -> str:
    """One group, written out in full, with its decision box on the right."""
    words = "".join(f"<span>{html.escape(w)}</span>" for w in row["top_words"])
    examples = "".join(
        f'<li class="{"random" if i >= N_CENTRAL_EXAMPLES else ""}">'
        f"{html.escape(text)}</li>"
        for i, text in enumerate(row["examples"])
    )
    nearest = (
        f"nearest: <b>{labels[row['nearest']]}</b> "
        f"({row['nearest_similarity']:.2f}), then {labels[row['second']]} "
        f"({row['second_similarity']:.2f}); general verdict "
        f"{row['verdict_similarity']:.2f}"
    )
    return f"""
<div class="card" style="--c:{KIND_COLOURS[row["kind"]]}"><div>
  <h3>Group {row["group"]} · {KIND_NAMES[row["kind"]]} · {row["sentences"]:,}
      sentences, written {row["times_written"]:,} times</h3>
  <div class="meta">{nearest}</div>
  <div class="meta">{games}</div>
  <div class="words">{words}</div>
  <ul class="examples">{examples}</ul>
</div>{box}</div>"""


def map_figures(sentences: pd.DataFrame, groups: pd.DataFrame) -> tuple:
    """Two plotly maps: every group's dots in its own colour, labelled; and one
    bubble per group, coloured by kind."""
    import plotly.express as px
    import plotly.graph_objects as go

    by_group = groups.set_index("group")
    drawn = sentences.dropna(subset=["map_x"])
    grouped = drawn[drawn["group"] >= 0]
    unassigned = drawn[drawn["group"] < 0]
    centres = grouped.groupby("group")[["map_x", "map_y"]].median()
    first_word = by_group["top_words"].map(lambda w: w[0] if len(w) else "")
    hover = by_group.apply(
        lambda r: (
            f"group {r.name} · {KIND_NAMES[r['kind']]} · {r['sentences']:,} "
            f"sentences<br>{', '.join(r['top_words'][:5])}"
        ),
        axis=1,
    )
    layout = {
        "height": 700,
        "margin": {"l": 0, "r": 0, "t": 30, "b": 0},
        "xaxis": {"visible": False},
        "yaxis": {"visible": False},
        "plot_bgcolor": "white",
        "legend": {"itemsizing": "constant"},
    }

    palette = px.colors.qualitative.Alphabet + px.colors.qualitative.Dark24
    dots = go.Figure(layout=layout | {"title": "Sentences, coloured by group"})
    dots.add_trace(
        go.Scattergl(
            x=unassigned["map_x"],
            y=unassigned["map_y"],
            mode="markers",
            name="unassigned (click to show)",
            visible="legendonly",
            marker={"size": 3, "color": KIND_COLOURS["unassigned"]},
            hoverinfo="skip",
        )
    )
    dots.add_trace(
        go.Scattergl(
            x=grouped["map_x"],
            y=grouped["map_y"],
            mode="markers",
            name="sentences in a group",
            marker={
                "size": 4,
                "opacity": 0.7,
                "color": [palette[g % len(palette)] for g in grouped["group"]],
            },
            text=grouped["group"].map(hover),
            hoverinfo="text",
        )
    )
    dots.add_trace(
        go.Scatter(
            x=centres["map_x"],
            y=centres["map_y"],
            mode="text",
            name="labels (click to hide)",
            text=centres.index.map(first_word),
            textfont={"size": 10},
            hoverinfo="skip",
        )
    )

    bubbles = go.Figure(
        layout=layout | {"title": "One bubble per group, coloured by kind"}
    )
    for kind in ["covered", "verdict", "near_verdict", "split", "gap"]:
        ids = [g for g in centres.index if by_group.loc[g, "kind"] == kind]
        if not ids:
            continue
        bubbles.add_trace(
            go.Scatter(
                x=centres.loc[ids, "map_x"],
                y=centres.loc[ids, "map_y"],
                mode="markers+text",
                name=KIND_NAMES[kind],
                marker={
                    "size": [by_group.loc[g, "sentences"] ** 0.5 / 1.5 for g in ids],
                    "color": KIND_COLOURS[kind],
                    "opacity": 0.75,
                    "line": {"width": 1, "color": "white"},
                },
                text=[first_word[g] for g in ids],
                textposition="top center",
                textfont={"size": 9},
                hovertext=[hover[g] for g in ids],
                hoverinfo="text",
            )
        )
    return dots, bubbles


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
    aspect_options = "".join(
        f'<option value="{a.id}">{html.escape(labels[a.id])}</option>' for a in aspects
    )

    def cards(rows: pd.DataFrame) -> str:
        return "".join(
            card(
                row,
                labels,
                describe_games(mix.loc[row["group"]], game_names),
                decision_box(row["group"], aspect_options),
            )
            for _, row in rows.iterrows()
        )

    def table(rows: pd.DataFrame, similarity: bool) -> str:
        head = "<th>Similarity</th>" if similarity else ""
        lines = "".join(
            f"<tr><td>{r['group']}</td><td>{r['sentences']:,}</td>"
            + (f"<td>{r['nearest_similarity']:.2f}</td>" if similarity else "")
            + f"<td>{html.escape(', '.join(r['top_words'][:6]))}</td>"
            f"<td>{decision_box(r['group'], aspect_options)}</td></tr>"
            for _, r in rows.iterrows()
        )
        return (
            f"<table><tr><th>Group</th><th>Sentences</th>{head}<th>Top words</th>"
            f"<th>Decision (only if it doesn't belong)</th></tr>{lines}</table>"
        )

    by_size = groups.sort_values("times_written", ascending=False)
    of_kind = {kind: by_size[by_size["kind"] == kind] for kind in KIND_NAMES}
    card_kinds = ["gap", "split", "near_verdict"]

    # Cards of groups that are mostly one game go to a section of their own,
    # sorted by game; the kind sections keep the groups of several games.
    one_game = by_size["group"].map(mix.max(axis=1)).ge(ONE_GAME_SHARE)
    own = by_size[one_game & by_size["kind"].isin(card_kinds)]
    main_game = own["group"].map(mix.idxmax(axis=1))
    own = own.iloc[
        main_game.map(lambda a: game_names.get(a, str(a))).argsort(kind="stable")
    ]
    shared = {kind: rows[~one_game[rows.index]] for kind, rows in of_kind.items()}
    splits = shared["split"].sort_values("same_big_aspect", kind="stable")

    # Aspects with no group nearest to them: too rare to form a group, or a
    # description that doesn't sound like what players write.
    compared = summary["aspects_compared"]
    landed = set(groups.loc[groups["kind"] != "verdict", "nearest"])
    lonely = [labels[a] for a in compared if a not in landed]

    covered = of_kind["covered"]
    covered_blocks = "".join(
        f"<details><summary>{labels[aspect]}: {len(rows)} groups, "
        f"{rows['sentences'].sum():,} sentences</summary>"
        f"{table(rows, similarity=True)}</details>"
        for aspect in compared
        if not (rows := covered[covered["nearest"] == aspect]).empty
    )

    run = {
        "grouped_at": summary.get("grouped_at") or summary.get("finished_at"),
        "cards": [int(g) for k in card_kinds for g in of_kind[k]["group"]],
        "groups": {
            int(r["group"]): {
                "kind": r["kind"],
                "nearest": r["nearest"],
                "top_words": list(r["top_words"][:6]),
            }
            for _, r in groups.iterrows()
        },
    }
    settings = summary["settings"]
    kinds = summary["kinds"]
    legend = "".join(
        f'<span class="dot" style="--c:{KIND_COLOURS[k]}"></span>{n}'
        for k, n in KIND_NAMES.items()
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Aspect list check</title><style>{STYLE}</style></head><body>
<h1>Aspect list check</h1>
<p class="lead">{summary["sentences"]:,} sentences ({settings["sample_per_game"]:,}
distinct wordings from each of {len(settings["games"])} games) in
{summary["groups"]} groups of at least {summary.get("min_group_size", "?")}
sentences; {summary["unassigned_share"]:.0%} joined no group.
{kinds.get("gap", 0)} gaps, {kinds.get("split", 0)} splits,
{kinds.get("near_verdict", 0)} near the general verdict,
{kinds.get("covered", 0)} covered, {kinds.get("verdict", 0)} general verdicts.
Of the gaps, splits and near verdicts, {len(own)} are mostly one game and have
a section of their own.</p>
<p class="meta">Each group is compared with every aspect description; its kind
says how it came out. <b>Gap</b>: nothing closer than {settings["gap_below"]}.
<b>Split</b>: its two nearest aspects within {settings["split_within"]} of each
other. <b>General verdict</b>: nearer "great game, 10/10" than any aspect by over
{settings["verdict_margin"]}; <b>near</b> it: nearer, by less.
<b>Covered</b>: clearly nearest one aspect.</p>

<h2>Maps</h2>
<p class="meta">{legend}<br>Each dot is a sentence: {settings["map_per_group"]}
from every group, so small groups show as clearly as big ones. Hover for the
group; click a legend entry to show or hide it. Close dots are close in
meaning, but the groups are found in 5 dimensions, so a group can look looser
here than it is.</p>
{map_html}

<h2>Gaps: close to no aspect ({len(shared["gap"])})</h2>
<p class="meta">What the list may miss. Groups of several games only: those of
one game are further down. Biggest first. Grey examples are random members; the
others are the most central.</p>
{cards(shared["gap"])}

<h2>Splits: as close to two aspects ({len(splits)})</h2>
<p class="meta">Players may not keep these two apart. Splits across two big
aspects come first: they change the numbers on the game page. Splits within
one big aspect change only its sub-aspects' numbers.</p>
{cards(splits)}

<h2>Near the general verdict ({len(shared["near_verdict"])})</h2>
<p class="meta">Nearest to "great game, 10/10", but an aspect almost as near.
Sentences like "X game" sound like verdicts whatever X is, so these can be
praise or blame for an aspect, or something the list misses (other games, the
series, the studio).</p>
{cards(shared["near_verdict"])}

<h2>Mostly one game ({len(own)})</h2>
<p class="meta">Gaps, splits and near verdicts with at least
{ONE_GAME_SHARE:.0%} of their sentences from one game, by game: its characters,
places, mechanics, or its own name. They can't show what the shared list
misses, only which aspect a game's own names belong to.</p>
{cards(own)}

<h2>Aspects no group is nearest to ({len(lonely)})</h2>
<p class="meta">Too rare to form a group of their own, or a description that
doesn't sound like what players write.</p>
<ul>{"".join(f"<li>{name}</li>" for name in lonely)}</ul>

<h2>Covered ({len(covered)})</h2>
<p class="meta">Clearly nearest one aspect. Skim for groups that don't belong
where they landed, and decide only those.</p>
{covered_blocks}

<h2>General verdicts ({len(of_kind["verdict"])})</h2>
<p class="meta">Clearly nearer "great game, 10/10" than any aspect. Skim the
top words for anything that isn't a verdict.</p>
<details><summary>Show</summary>{table(of_kind["verdict"], similarity=False)}
</details>

<div id="bar"><span id="count"></span>
<button id="save">Save my decisions</button>
<span class="meta">Decisions stay in this browser; saving downloads
group-decisions.json.</span></div>
<script>const RUN = {json.dumps(run).replace("</", "<\\/")};{SCRIPT}</script>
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
        # plotly's code goes in once, inline, so the page works offline
        map_html="".join(
            figure.to_html(full_html=False, include_plotlyjs=i == 0)
            for i, figure in enumerate(map_figures(sentences, groups))
        ),
    )
    output = output_dir / "report.html"
    output.write_text(page)
    return output
