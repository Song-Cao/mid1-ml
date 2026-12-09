import numpy as np
import pandas as pd

from mid1.benchmark_analysis import (
    assert_oof_coverage,
    select_models,
)


def test_model_selection_prefers_simpler_arm_when_intervals_overlap():
    headline = pd.DataFrame(
        {
            "arm": ["arm1_onehot", "arm2_augmented", "arm4_ridge", "arm5_mlp"],
            "spearman": [0.40, 0.42, 0.50, 0.52],
            "spearman_ci_low": [0.35, 0.37, 0.45, 0.46],
            "spearman_ci_high": [0.45, 0.47, 0.55, 0.58],
        }
    )
    selected = select_models(headline).set_index("model_class")
    assert selected.loc["linear", "selected_arm"] == "arm1_onehot"
    assert selected.loc["nonlinear_or_esm", "selected_arm"] == "arm4_ridge"


def test_oof_coverage_rejects_duplicate_or_missing_variants():
    valid = pd.DataFrame(
        {
            "arm": ["model"] * 3,
            "seq": ["parent", "a", "b"],
            "is_parent": [True, False, False],
        }
    )
    assert_oof_coverage(valid, ["parent", "a", "b"], parent_sequence="parent")
    invalid = pd.concat([valid.iloc[[0, 1]], valid.iloc[[1]]], ignore_index=True)
    with np.testing.assert_raises(AssertionError):
        assert_oof_coverage(invalid, ["parent", "a", "b"], parent_sequence="parent")
