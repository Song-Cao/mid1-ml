"""Variant-level benchmark metrics and bootstrap intervals."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, ndcg_score, roc_auc_score

DEFAULT_TOP_K = (10, 20, 50)


def variant_metrics(
    observed: Iterable[float],
    predicted: Iterable[float],
    *,
    top_k: tuple[int, ...] = DEFAULT_TOP_K,
) -> dict[str, float]:
    """Compute rank and parent-threshold metrics over independent variants."""
    truth = np.asarray(list(observed), dtype=float)
    scores = np.asarray(list(predicted), dtype=float)
    if truth.shape != scores.shape or truth.ndim != 1 or not len(truth):
        raise ValueError("observed and predicted must be aligned non-empty vectors")
    if not np.isfinite(truth).all() or not np.isfinite(scores).all():
        raise ValueError("metrics require finite values")
    positive = truth > 0.0
    predicted_positive = scores > 0.0
    result = {
        "spearman": float(spearmanr(truth, scores)[0]),
        "precision_above_reference": (
            float(positive[predicted_positive].mean()) if predicted_positive.any() else np.nan
        ),
        "auroc": _binary_metric(roc_auc_score, positive, scores),
        "auprc": _binary_metric(average_precision_score, positive, scores),
    }
    order = np.argsort(-scores, kind="stable")
    relevance = truth - truth.min()
    for requested_k in top_k:
        k = min(int(requested_k), len(truth))
        result[f"precision_at_{requested_k}"] = float(positive[order[:k]].mean())
        result[f"ndcg_at_{requested_k}"] = float(
            ndcg_score(relevance[None, :], scores[None, :], k=k)
        )
    return result


def bootstrap_variant_metrics(
    observed: Iterable[float],
    predicted: Iterable[float],
    *,
    iterations: int,
    confidence_level: float,
    seed: int,
    top_k: tuple[int, ...] = DEFAULT_TOP_K,
) -> pd.DataFrame:
    """Return metric estimates and percentile intervals from variant resamples."""
    truth = np.asarray(list(observed), dtype=float)
    scores = np.asarray(list(predicted), dtype=float)
    estimate = variant_metrics(truth, scores, top_k=top_k)
    rng = np.random.default_rng(seed)
    samples = {metric: [] for metric in estimate}
    for _ in range(int(iterations)):
        rows = rng.integers(0, len(truth), size=len(truth))
        values = variant_metrics(truth[rows], scores[rows], top_k=top_k)
        for metric, value in values.items():
            samples[metric].append(value)
    alpha = (1.0 - confidence_level) / 2.0
    return pd.DataFrame(
        [
            {
                "metric": metric,
                "estimate": value,
                "ci_low": float(np.nanquantile(samples[metric], alpha)),
                "ci_high": float(np.nanquantile(samples[metric], 1.0 - alpha)),
                "bootstrap_unit": "variant",
                "bootstrap_iterations": int(iterations),
            }
            for metric, value in estimate.items()
        ]
    )


def _binary_metric(function, positive: np.ndarray, scores: np.ndarray) -> float:
    if np.unique(positive).size < 2:
        return np.nan
    return float(function(positive, scores))
