# feedback-analytics

A batch pipeline that turns unstructured customer reviews into aspect-level
sentiment: which aspects of a product people mention, how they feel about each
one, and how that changes over time.

A single rating can't say that a customer loved the product but hated its
support. This pipeline works sentence by sentence to find that out, then counts
one opinion per review for each aspect. The first dataset is Steam reviews of one
game, but nothing in the code is specific to it, so the same approach can run on
other customer feedback.

## Status

Work in progress.

| Stage | State |
| --- | --- |
| Download reviews | Done |
| Clean and flag reviews | Done |
| Explore the data | Done ([notebooks](notebooks/)) |
| Discover aspects | Not started |
| Score sentiment and evaluate | Not started |
| Analyse changes around product updates | Not started |
| Summaries, API and dashboard | Not started |

## Design decisions

Comments in the code refer to decisions by number, such as D11. They are
explained in [docs/decisions.md](docs/decisions.md).

## Getting started

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync                          # install the package and dev tools
uv run nbstripout --install      # once per clone: keep notebook outputs out of Git
uv run pytest                    # run the tests
```

Run the pipeline from the repo root. [`config/games.yaml`](config/games.yaml) says
which games it covers.

```bash
uv run feedback-analytics ingest-reviews   # download reviews into data/raw/
uv run feedback-analytics clean-reviews    # build data/processed/<app_id>/reviews.parquet
```

Downloaded data and models are not in this repository, because a script can
regenerate them and review text isn't mine to redistribute. The first run of
`clean-reviews` downloads a language detection model of about 125 MB.

## How this was built

I made the design decisions and reviewed every change. Claude Code helped write
the code.

## Copyright

© 2026 ovwrtg. All rights reserved. No license is granted.
