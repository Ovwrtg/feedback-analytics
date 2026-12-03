"""Command-line entry point: one subcommand per pipeline stage.

Run from the repo root, e.g. ``uv run feedback-analytics ingest-reviews``.
"""

import argparse
import logging
from pathlib import Path

import httpx

from feedback_analytics.config import GAMES_FILE, load_games, select_games
from feedback_analytics.ingest.reviews_download import download_reviews
from feedback_analytics.processing.clean_reviews import clean_reviews
from feedback_analytics.processing.segment_reviews import segment_reviews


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

    if args.command == "segment-reviews":
        for game in games:
            logging.info("Splitting reviews of %s (%d)", game.name, game.app_id)
            output = segment_reviews(game.app_id, args.processed_dir, args.interim_dir)
            logging.info("Done: %s", output)
