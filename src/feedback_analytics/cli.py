"""Command-line entry point: one subcommand per pipeline stage.

Run from the repo root, e.g. ``uv run feedback-analytics ingest-reviews``.
"""

import argparse
import logging
import os
from pathlib import Path

import httpx

from feedback_analytics.analysis.counting import count_aspects
from feedback_analytics.analysis.figures import FIGURES, plot_results
from feedback_analytics.api.prototype_data import PROTOTYPE_DATA, write_prototype_data
from feedback_analytics.aspects.aspect_list import ASPECTS_FILE, load_aspects
from feedback_analytics.aspects.check import (
    CHECK_FILE,
    check_aspects,
    load_check_settings,
    resort_groups,
)
from feedback_analytics.aspects.check_report import write_report
from feedback_analytics.aspects.senses import (
    SENSES_FILE,
    SENSES_OUTPUT,
    check_senses,
    load_doubtful,
    load_senses_settings,
)
from feedback_analytics.aspects.tagging import (
    KEYWORDS_FILE,
    Tagger,
    load_keywords,
    tag_sentences,
)
from feedback_analytics.config import GAMES_FILE, load_games, select_games
from feedback_analytics.evaluation.labelling import (
    LABELLING_DIR,
    write_batch,
    write_pages,
)
from feedback_analytics.evaluation.score_check import check_scores
from feedback_analytics.ingest.reviews_download import download_reviews
from feedback_analytics.processing.clean_reviews import clean_reviews
from feedback_analytics.processing.segment_reviews import segment_reviews
from feedback_analytics.sentiment.scoring import ASPECT_MODEL


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="feedback-analytics")
    commands = parser.add_subparsers(dest="command", required=True)

    # Options every stage shares; each subcommand inherits them through `parents`.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--game", type=int, metavar="APP_ID", help="only this game, even if disabled"
    )
    common.add_argument("--games-file", type=Path, default=GAMES_FILE)
    common.add_argument("--raw-dir", type=Path, default=Path("data/raw"))

    commands.add_parser(
        "ingest-reviews",
        parents=[common],
        help="download all reviews into a new raw run folder",
    )
    clean = commands.add_parser(
        "clean-reviews",
        parents=[common],
        help="turn the newest download into one table per game",
    )
    clean.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    segment = commands.add_parser(
        "segment-reviews",
        parents=[common],
        help="split each game's cleaned reviews into sentences",
    )
    segment.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    segment.add_argument("--interim-dir", type=Path, default=Path("data/interim"))

    check = commands.add_parser(
        "check-aspects",
        parents=[common],
        help="group the sentences of the check's games and compare them with "
        "the aspect list (step 4); --game is ignored",
    )
    check.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    check.add_argument("--output-dir", type=Path, default=Path("data/aspect_check"))
    check.add_argument("--aspects-file", type=Path, default=ASPECTS_FILE)
    check.add_argument("--check-file", type=Path, default=Path(CHECK_FILE))
    check.add_argument(
        "--compare-only",
        action="store_true",
        help="compare the existing groups with the current aspect list and "
        "cut-offs and rewrite the report, without grouping again (seconds)",
    )

    tag = commands.add_parser(
        "tag-sentences",
        parents=[common],
        help="find the aspects each sentence talks about (step 5)",
    )
    tag.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    tag.add_argument("--aspects-file", type=Path, default=ASPECTS_FILE)
    tag.add_argument("--keywords-file", type=Path, default=KEYWORDS_FILE)
    tag.add_argument(
        "--senses",
        type=Path,
        default=SENSES_OUTPUT / "senses.parquet",
        help="the word-sense check's verdicts; tags are flagged if it exists",
    )

    senses = commands.add_parser(
        "check-senses",
        parents=[common],
        help="find keywords that mean something else in one game (step 5)",
    )
    senses.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    senses.add_argument("--output-dir", type=Path, default=SENSES_OUTPUT)
    senses.add_argument("--aspects-file", type=Path, default=ASPECTS_FILE)
    senses.add_argument("--keywords-file", type=Path, default=KEYWORDS_FILE)
    senses.add_argument("--settings-file", type=Path, default=SENSES_FILE)

    label = commands.add_parser(
        "make-label-batch",
        parents=[common],
        help="draw sentences for people to score by hand, with a page each "
        "(D15, D22); every enabled game, --game is ignored",
    )
    label.add_argument("--batch", required=True, help="name of the new batch")
    label.add_argument("--people", nargs="+", required=True, help="who labels")
    label.add_argument(
        "--kind",
        choices=["score", "aspects"],
        default="score",
        help="score: rate the feeling about each tagged aspect; aspects: pick "
        "the aspects a sentence talks about, without seeing the tags",
    )
    label.add_argument(
        "--shared", type=int, default=100, help="pairs (score) or sentences (aspects)"
    )
    label.add_argument(
        "--own", type=int, default=200, help="pairs (score) or sentences (aspects)"
    )
    label.add_argument("--seed", type=int, default=0)
    label.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    label.add_argument("--labelling-dir", type=Path, default=LABELLING_DIR)
    label.add_argument("--aspects-file", type=Path, default=ASPECTS_FILE)

    pages = commands.add_parser(
        "build-label-pages",
        help="rewrite a labelling batch's pages after a change to the page; "
        "answers already given are kept",
    )
    pages.add_argument("--batch", required=True)
    pages.add_argument("--labelling-dir", type=Path, default=LABELLING_DIR)
    pages.add_argument("--aspects-file", type=Path, default=ASPECTS_FILE)
    pages.add_argument("--games-file", type=Path, default=GAMES_FILE)
    pages.add_argument("--game", type=int, default=None, help=argparse.SUPPRESS)

    score = commands.add_parser(
        "score-tags",
        parents=[common],
        help="score how players feel about each tagged aspect, -2 to +2 "
        "(step 6); needs the GPU models",
    )
    score.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    score.add_argument("--aspect-model", default=ASPECT_MODEL)
    score.add_argument("--batch-size", type=int, default=256)
    score.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) // 2),
        help="CPU processes for spaCy's parser (default: half the cores)",
    )
    score.add_argument(
        "--force",
        action="store_true",
        help="score again games already scored from the same tags and models",
    )

    checks = commands.add_parser(
        "check-scores",
        help="compare step 6's scores with the hand-labelled scoring batches; "
        "writes the labels (IDs only) and a report to eval/",
    )
    checks.add_argument("--labelling-dir", type=Path, default=LABELLING_DIR)
    checks.add_argument(
        "--answers-dir", type=Path, default=LABELLING_DIR / "answers_ousia"
    )
    checks.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    checks.add_argument(
        "--labels-output", type=Path, default=Path("eval/labels/dev/scores.csv")
    )
    checks.add_argument(
        "--report", type=Path, default=Path("eval/results/scores_m4.json")
    )
    checks.add_argument("--games-file", type=Path, default=GAMES_FILE)
    checks.add_argument("--game", type=int, default=None, help=argparse.SUPPRESS)

    count = commands.add_parser(
        "count-aspects",
        parents=[common],
        help="count how many reviews mention each aspect (step 7, first half)",
    )
    count.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    count.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    count.add_argument("--aspects-file", type=Path, default=ASPECTS_FILE)
    count.add_argument(
        "--keep-doubtful",
        action="store_true",
        help="also count tags the word-sense check flagged",
    )

    plot = commands.add_parser(
        "plot-results",
        parents=[common],
        help="draw the README's results chart, in light and dark versions",
    )
    plot.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    plot.add_argument("--aspects-file", type=Path, default=ASPECTS_FILE)
    plot.add_argument("--output-dir", type=Path, default=FIGURES)

    export = commands.add_parser(
        "export-prototype",
        parents=[common],
        help="write the counted games' numbers for the website prototype",
    )
    export.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    export.add_argument("--aspects-file", type=Path, default=ASPECTS_FILE)
    export.add_argument("--output", type=Path, default=PROTOTYPE_DATA)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request

    games = select_games(load_games(args.games_file), args.game)

    if args.command == "ingest-reviews":
        with httpx.Client(timeout=30) as client:
            for game in games:
                logging.info("Downloading reviews of %s (%d)", game.name, game.app_id)
                run_dir = download_reviews(
                    client, game.app_id, game.languages, args.raw_dir
                )
                logging.info("Done: %s", run_dir)

    if args.command == "clean-reviews":
        for game in games:
            logging.info("Cleaning reviews of %s (%d)", game.name, game.app_id)
            output = clean_reviews(
                game.app_id, game.languages, args.raw_dir, args.processed_dir
            )
            logging.info("Done: %s", output)

    if args.command == "check-aspects":
        settings = load_check_settings(args.check_file)
        aspects = load_aspects(args.aspects_file)
        names = {game.app_id: game.name for game in load_games(args.games_file)}
        if args.compare_only:
            resort_groups(settings, aspects, args.output_dir)
        else:
            check_aspects(settings, aspects, args.interim_dir, args.output_dir)
        logging.info("Report: %s", write_report(args.output_dir, aspects, names))
        return

    if args.command == "segment-reviews":
        for game in games:
            logging.info("Splitting reviews of %s (%d)", game.name, game.app_id)
            output = segment_reviews(game.app_id, args.processed_dir, args.interim_dir)
            logging.info("Done: %s", output)

    if args.command == "tag-sentences":
        aspects = load_aspects(args.aspects_file)
        tagger = Tagger(aspects, load_keywords(aspects, args.keywords_file))
        doubtful = load_doubtful(args.senses)
        for game in games:
            logging.info("Tagging sentences of %s (%d)", game.name, game.app_id)
            output = tag_sentences(
                game.app_id,
                args.interim_dir,
                tagger,
                doubtful.get(game.app_id, frozenset()),
            )
            if output:
                logging.info("Done: %s", output)

    if args.command == "score-tags":
        # Imported here: torch and transformers are heavy and not in CI.
        from feedback_analytics.sentiment.scoring import (
            PartFinder,
            TransformerModels,
            score_tags,
        )

        models = TransformerModels(args.aspect_model, batch_size=args.batch_size)
        with PartFinder(args.workers) as finder:
            for game in games:
                logging.info("Scoring tags of %s (%d)", game.name, game.app_id)
                output = score_tags(
                    game.app_id, args.interim_dir, models, finder, force=args.force
                )
                if output:
                    logging.info("Done: %s", output)

    if args.command == "check-scores":
        report = check_scores(
            args.labelling_dir,
            args.answers_dir,
            args.interim_dir,
            args.labels_output,
            args.report,
        )
        for person, m in report["by_person"].items():
            logging.info(
                "%s: %d pairs, direction right %.0f%%, strength right %.0f%%",
                person,
                m["pairs"],
                100 * m["direction_right"],
                100 * m["strength_right"],
            )
        logging.info("Written: %s and %s", args.labels_output, args.report)

    if args.command == "count-aspects":
        aspects = load_aspects(args.aspects_file)
        for game in games:
            logging.info("Counting aspects of %s (%d)", game.name, game.app_id)
            output = count_aspects(
                game.app_id,
                aspects,
                args.interim_dir,
                args.processed_dir,
                keep_doubtful=args.keep_doubtful,
            )
            if output:
                logging.info("Done: %s", output)

    if args.command == "plot-results":
        for path in plot_results(
            games, load_aspects(args.aspects_file), args.processed_dir, args.output_dir
        ):
            logging.info("Written: %s", path)

    if args.command == "export-prototype":
        aspects = load_aspects(args.aspects_file)
        output = write_prototype_data(games, aspects, args.processed_dir, args.output)
        logging.info("Written: %s", output)

    if args.command == "check-senses":
        aspects = load_aspects(args.aspects_file)
        keywords = load_keywords(aspects, args.keywords_file)
        output = check_senses(
            [game.app_id for game in games],
            args.interim_dir,
            args.output_dir,
            load_senses_settings(args.settings_file),
            keywords.aspect_of,
        )
        logging.info("Written: %s", output)

    if args.command == "make-label-batch":
        enabled = select_games(load_games(args.games_file))
        output = write_batch(
            args.batch,
            args.people,
            {game.app_id: game.name for game in enabled},
            load_aspects(args.aspects_file),
            args.interim_dir,
            args.labelling_dir,
            args.shared,
            args.own,
            args.seed,
            args.kind,
        )
        logging.info("Written: %s, pages in %s", output, args.labelling_dir / "www")

    if args.command == "build-label-pages":
        for page in write_pages(
            args.batch, load_aspects(args.aspects_file), args.labelling_dir
        ):
            logging.info("Written: %s", page)
