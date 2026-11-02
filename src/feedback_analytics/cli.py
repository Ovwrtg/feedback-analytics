"""Command-line entry point: one subcommand per pipeline stage.

Run from the repo root, e.g. ``uv run feedback-analytics ingest-reviews``.
"""

import argparse
import logging
from pathlib import Path

import httpx

from feedback_analytics.config import GAMES_FILE, load_games, select_games
from feedback_analytics.ingest.reviews_download import download_reviews


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="feedback-analytics")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser(
        "ingest-reviews", help="download all reviews into a new raw run folder"
    )
    ingest.add_argument(
        "--game", type=int, metavar="APP_ID", help="only this game, even if disabled"
    )
    ingest.add_argument("--games-file", type=Path, default=GAMES_FILE)
    ingest.add_argument("--raw-dir", type=Path, default=Path("data/raw"))

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request

    if args.command == "ingest-reviews":
        games = select_games(load_games(args.games_file), args.game)
        with httpx.Client(timeout=30) as client:
            for game in games:
                logging.info("Downloading reviews of %s (%d)", game.name, game.app_id)
                run_dir = download_reviews(
                    client, game.app_id, game.languages, args.raw_dir
                )
                logging.info("Done: %s", run_dir)
