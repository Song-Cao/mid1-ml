import numpy as np
import pandas as pd

from mid1.filters import (
    apply_filter_cascade,
    noise_filter_fitness_bias,
    noise_filter_trend_composition,
)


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


def test_disabled_noise_filter_reports_counterfactual_but_retains_rows() -> None:
    sequence = "A" * 99 + "*"
    frame = pd.DataFrame(
        {
            "seq": [sequence] * 4,
            "fitness_sort1": [0.0] * 4,
            "fitness_sort2": [0.0] * 4,
            "fitness_sort3": [0.0] * 4,
            "fitness_average": [0.0] * 4,
            "fitness_std": [0.1, 0.2, 0.3, 10.0],
            "fitness_estimable": [True] * 4,
            "count_sort1": [1] * 4,
            "count_sort2": [1] * 4,
            "count_sort3": [1] * 4,
        }
    )
    result = apply_filter_cascade(
        frame, round_id="r1", raw_rows=4, apply_noise_filter=False
    )

    noise_row = result.funnel.loc[result.funnel["filter_name"].eq("noise_filter")].iloc[0]
    assert noise_row["n_out"] == 3
    assert not bool(noise_row["applied_to_output"])
    assert len(result.stages["noise_filter"]) == 3
    assert len(result.stages["final_analytical_dataset"]) == 4
    assert len(result.filtered) == 4


def test_noise_trend_composition_detects_non_monotone_enrichment() -> None:
    retained = pd.DataFrame(
        {
            "fitness_estimable": [True] * 100,
            "fitness_std": [0.1] * 100,
            "fitness_sort1": [2.0] * 90 + [1.0] * 10,
            "fitness_sort2": [1.0] * 90 + [2.0] * 10,
            "fitness_sort3": [0.0] * 100,
        }
    )
    removed = pd.DataFrame(
        {
            "fitness_estimable": [True] * 100,
            "fitness_std": [2.0] * 100,
            "fitness_sort1": [2.0] * 20 + [1.0] * 80,
            "fitness_sort2": [1.0] * 20 + [2.0] * 80,
            "fitness_sort3": [0.0] * 100,
        }
    )
    composition = noise_filter_trend_composition(
        pd.concat([retained, removed], ignore_index=True),
        round_id="r1",
        noise_cutoff=1.0,
    )

    assert len(composition) == 12
    assert composition["non_monotone_enriched_among_removed"].all()
    assert composition["trend_test_result"].eq(
        "non_monotone_enrichment_detected"
    ).all()
    assert composition["non_monotone_p_value"].max() < 0.01


def test_noise_filter_fitness_bias_reports_top_tail_removal() -> None:
    frame = pd.DataFrame(
        {
            "seq": [f"sequence-{index:03d}" for index in range(100)],
            "fitness_estimable": [True] * 100,
            "fitness_average": np.arange(100, dtype=float),
            "fitness_std": [0.1] * 90 + [2.0] * 10,
        }
    )
    bias = noise_filter_fitness_bias(frame, round_id="r1", noise_cutoff=1.0).iloc[0]

    assert bias["kept_n"] == 90
    assert bias["removed_n"] == 10
    assert bias["top_1_percent_removed_fraction"] == 1.0
    assert bias["top_5_percent_removed_fraction"] == 1.0
    assert bias["top_10_percent_removed_fraction"] == 1.0
    assert bias["fitness_average_std_correlation"] > 0
