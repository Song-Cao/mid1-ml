import numpy as np
import pandas as pd

from mid1.validation_analysis import epistasis_capture, suggestion_jaccard


def test_suggestion_jaccard_uses_sets_at_each_requested_depth():
    table = suggestion_jaccard(
        {("model", 1): ["a", "b", "c"], ("model", 2): ["a", "c", "d"]}, [1, 2],
    ).set_index("top_n")
    assert table.loc[1, "mean_jaccard"] == 1.0
    assert np.isclose(table.loc[2, "mean_jaccard"], 1 / 3)


def test_epistasis_capture_reports_variant_bootstrap_interval():
    predictions = pd.DataFrame(
        {
            "arm": ["model"] * 5,
            "seq": list("abcde"),
            "nham": [2] * 5,
            "fitness_average": [0.0, 1.0, 2.0, 3.0, 4.0],
            "prediction": [0.0, 1.1, 1.9, 3.2, 3.8],
            "expected_additive_fitness": [np.nan] * 5,
        }
    )
    additive = pd.DataFrame(
        {
            "seq": list("abcde"),
            "expected_additive_fitness": [0.0, 0.0, 0.0, 0.0, np.nan],
        }
    )
    summary, _ = epistasis_capture(
        predictions,
        additive,
        ["model"],
        iterations=100,
        confidence_level=0.95,
        seed=42,
    )
    assert summary.loc[0, "bootstrap_unit"] == "variant"
    assert summary.loc[0, "n_variants"] == 4
    assert (
        summary.loc[0, "improvement_over_measured_single_additivity_spearman_ci_low"]
        <= summary.loc[0, "improvement_over_measured_single_additivity_spearman"]
    )
