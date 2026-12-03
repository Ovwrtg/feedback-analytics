"""Summary files: what one run of a stage took in and gave out.

Each stage saves ``<output name>.summary.json`` next to its output table, like
the download's ``manifest.json``. It holds the counts, including ones that exist
nowhere else (rows left out, pieces dropped), the versions of the tools that
mattered and how long the run took. Notebooks read it instead of working the
numbers out again.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


def summary_path(output: Path) -> Path:
    """Where the summary of an output file goes: ``reviews.summary.json``."""
    return output.with_name(f"{output.stem}.summary.json")


def write_with_summary(
    table: pd.DataFrame, output: Path, summary: dict[str, Any]
) -> Path:
    """Write a stage's table, then its summary; return the table's path.

    The old summary is removed first and the new one written last, so a summary
    always describes the table beside it: a run that fails halfway leaves none.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_path(output).unlink(missing_ok=True)
    table.to_parquet(output, index=False)
    finished = {"finished_at": datetime.now(UTC).isoformat(timespec="seconds")}
    summary_path(output).write_text(json.dumps(summary | finished, indent=2) + "\n")
    return output


def read_summary(output: Path) -> dict[str, Any]:
    """The summary written next to an output file."""
    return json.loads(summary_path(output).read_text())
