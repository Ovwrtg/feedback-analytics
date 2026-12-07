import pandas as pd

from feedback_analytics.api.prototype_data import feelings


def test_feelings_gives_the_average_and_each_level_hated_to_loved():
    row = pd.Series(
        {
            "mention_rate": 0.2,
            "average_score": 0.756,
            "share_-2": 0.05,
            "share_-1": 0.1,
            "share_0": 0.15,
            "share_1": 0.3,
            "share_2": 0.4,
            "share_mixed": 0.08,
        }
    )
    assert feelings(row) == {
        "average": 0.76,
        "levels": [0.05, 0.1, 0.15, 0.3, 0.4],
        "mixed": 0.08,
    }


def test_no_feelings_without_scores_or_mentions():
    assert feelings(pd.Series({"mention_rate": 0.2})) == {}
    assert feelings(pd.Series({"mention_rate": 0.0, "average_score": None})) == {}
