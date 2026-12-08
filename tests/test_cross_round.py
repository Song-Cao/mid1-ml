import numpy as np
import pandas as pd
import pytest

from mid1.cross_round import (
    deming_regression,
    pairwise_cross_round_diagnostics,
    shared_variant_table,
)


def test_deming_regression_recovers_exact_affine_line() -> None:
    intercept, slope = deming_regression([0, 1, 2, 3], [2, 5, 8, 11])
    assert intercept == pytest.approx(2.0)
    assert slope == pytest.approx(3.0)


def test_shared_variant_table_requires_two_estimable_rounds() -> None:
    frames = {
        "r1": pd.DataFrame(
            {"seq": ["a", "b"], "fitness_estimable": [True, True], "fitness_average": [1.0, 2.0], "fitness_std": [0.1, 0.2], "nham": [1, 1]}
        ),
        "r2": pd.DataFrame(
            {"seq": ["b", "c"], "fitness_estimable": [True, True], "fitness_average": [3.0, 4.0], "fitness_std": [0.3, 0.4], "nham": [2, 2]}
        ),
        "r3": pd.DataFrame(
            {"seq": ["c"], "fitness_estimable": [False], "fitness_average": [np.nan], "fitness_std": [np.nan], "nham": [3]}
        ),
    }
    shared = shared_variant_table(frames)
    assert shared["seq"].tolist() == ["b"]
    assert shared.loc[0, "rounds_present"] == "r1,r2"


def test_pairwise_diagnostics_describe_wide_intervals_as_uninformative() -> None:
    shared = pd.DataFrame(
        {
            "fitness_average_r1": [0.0, 1.0, 2.0, 3.0],
            "fitness_average_r2": [0.0, 0.05, 0.1, 0.15],
            "fitness_average_r3": [np.nan, np.nan, np.nan, np.nan],
        }
    )
    diagnostics = pairwise_cross_round_diagnostics(
        shared,
        bootstrap_iterations=50,
        confidence_level=0.95,
        error_variance_ratio=1.0,
        seed=42,
    )

    assert "identity_slope_in_ci" not in diagnostics.columns
    assert "identity_comparison" not in diagnostics.columns
    assert "ci_width" in diagnostics.columns
    assert (
        diagnostics.loc[0, "scale_relationship_assessment"]
        == "uninformative_insufficient_power"
    )
