from __future__ import annotations

import pandas as pd
import pytest

from mid1.evaluation import bootstrap_variant_metrics, variant_metrics


def test_metrics_are_exact_for_a_perfect_ranking():
    observed = [-2.0, -1.0, 1.0, 2.0]
    metrics = variant_metrics(observed, observed, top_k=(2,))
    assert metrics == pytest.approx(
        {
            "spearman": 1.0,
            "precision_above_reference": 1.0,
            "auroc": 1.0,
            "auprc": 1.0,
            "precision_at_2": 1.0,
            "ndcg_at_2": 1.0,
        }
    )


def test_top_k_precision_uses_fixed_k_denominator():
    metrics = variant_metrics([1.0, -1.0, 2.0, -2.0], [4.0, 3.0, 2.0, 1.0], top_k=(2,))
    assert metrics["precision_at_2"] == 0.5


def test_variant_bootstrap_is_byte_reproducible():
    first = bootstrap_variant_metrics(
        [-2, -1, 1, 2], [-1, -2, 2, 1], iterations=20, confidence_level=0.95, seed=7, top_k=(2,)
    )
    second = bootstrap_variant_metrics(
        [-2, -1, 1, 2], [-1, -2, 2, 1], iterations=20, confidence_level=0.95, seed=7, top_k=(2,)
    )
    pd.testing.assert_frame_equal(first, second)
