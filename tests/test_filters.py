import numpy as np
import pandas as pd

from mid1.filters import apply_filter_cascade


def test_filter_cascade_counts_definedness_and_retains_non_estimable_full_length() -> None:
    sequence = "A" * 99 + "*"
    short = "A" * 50 + "*"
    frame = pd.DataFrame(
        {
            "seq": [sequence, sequence, sequence, sequence, short, sequence, sequence],
            "fitness_sort1": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.nan],
            "fitness_sort2": [0.0, 0.0, 0.0, 0.0, 0.0, np.nan, np.nan],
            "fitness_sort3": [0.0, 0.0, 0.0, 0.0, 0.0, np.nan, np.nan],
            "fitness_average": [0.0, 0.0, 0.0, 0.0, 0.0, np.nan, np.nan],
            "fitness_std": [0.1, 0.2, 0.3, 10.0, 0.2, np.nan, np.nan],
            "fitness_estimable": [True, True, True, True, True, False, False],
            "count_sort1": [1, 1, 1, 1, 1, 1, 0],
            "count_sort2": [0, 0, 0, 0, 0, 0, 0],
            "count_sort3": [0, 0, 0, 0, 0, 0, 0],
        }
    )
    result = apply_filter_cascade(frame, round_id="r1", raw_rows=9)
    assert result.funnel["n_out"].tolist() == [7, 6, 5, 5, 4, 3, 4]
    assert result.funnel.iloc[-1]["filter_name"] == "retained_canonical"
    assert len(result.unfiltered) == 5
    assert len(result.filtered) == 4
    assert result.filtered["fitness_estimable"].tolist() == [True, True, True, False]


def test_retention_requires_read_evidence_in_at_least_one_sort() -> None:
    sequence = "A" * 99 + "*"
    frame = pd.DataFrame(
        {
            "seq": [sequence, sequence],
            "fitness_sort1": [np.nan, np.nan],
            "fitness_sort2": [np.nan, np.nan],
            "fitness_sort3": [np.nan, np.nan],
            "fitness_average": [np.nan, np.nan],
            "fitness_std": [np.nan, np.nan],
            "fitness_estimable": [False, False],
            "count_sort1": [0, 0],
            "count_sort2": [1, 0],
            "count_sort3": [0, 0],
        }
    )
    result = apply_filter_cascade(frame, round_id="r1", raw_rows=2)
    assert len(result.unfiltered) == 1
    assert len(result.filtered) == 1
