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
        }
    )
    result = apply_filter_cascade(frame, round_id="r1", raw_rows=9)
    assert result.funnel["n_out"].tolist() == [7, 6, 5, 5, 4, 3]
    assert len(result.unfiltered) == 6
    assert len(result.filtered) == 5
    assert result.filtered["fitness_estimable"].tolist() == [True, True, True, False, False]
