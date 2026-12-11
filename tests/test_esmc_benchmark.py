"""Tests for the conditional ESM-C benchmark selection."""

from __future__ import annotations

import pandas as pd
import pytest

from mid1.esmc_benchmark import assert_required_arms


def test_conditional_esmc_selection_requires_arm4_and_arm8(tmp_path) -> None:
    table = pd.DataFrame(
        {
            "arm": [
                "arm4_esm2_mean_ridge",
                "arm5_esm2_mean_mlp",
                "arm6_esm2_mean_random_forest",
                "arm8_esm2_residue_cnn",
            ],
            "spearman": [0.72, 0.48, 0.59, 0.73],
        }
    )
    path = tmp_path / "headline.csv"
    table.to_csv(path, index=False)
    assert assert_required_arms(path) == (
        "arm4_esm2_mean_ridge",
        "arm8_esm2_residue_cnn",
    )

    table.loc[table["arm"].eq("arm5_esm2_mean_mlp"), "spearman"] = 0.8
    table.to_csv(path, index=False)
    with pytest.raises(AssertionError, match="conditional ESM-C arms changed"):
        assert_required_arms(path)
