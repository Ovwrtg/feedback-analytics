import pandas as pd
import pytest

from feedback_analytics.summary import read_summary, summary_path, write_with_summary


def test_summary_sits_next_to_its_table(tmp_path):
    output = tmp_path / "1" / "reviews.parquet"
    assert summary_path(output) == tmp_path / "1" / "reviews.summary.json"


def test_writes_the_table_and_its_summary(tmp_path):
    output = tmp_path / "1" / "reviews.parquet"
    write_with_summary(pd.DataFrame({"a": [1, 2]}), output, {"rows": 2})
    assert len(pd.read_parquet(output)) == 2
    summary = read_summary(output)
    assert summary["rows"] == 2
    assert "finished_at" in summary


def test_a_failed_write_leaves_no_old_summary(tmp_path):
    # Otherwise the old counts would sit beside a half-written table.
    output = tmp_path / "reviews.parquet"
    write_with_summary(pd.DataFrame({"a": [1]}), output, {"rows": 1})
    with pytest.raises(Exception):  # noqa: B017 (whatever pyarrow raises)
        write_with_summary(pd.DataFrame({"a": [object()]}), output, {"rows": 1})
    assert not summary_path(output).exists()
