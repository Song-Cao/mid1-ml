"""Stored-prediction analyses for MID1 benchmark model ablations."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def assert_oof_coverage(
    predictions: pd.DataFrame,
    expected_sequences: Iterable[str],
    *,
    parent_sequence: str,
) -> None:
    """Assert exactly one out-of-fold prediction per non-parent r3 variant and arm."""
    expected = set(expected_sequences) - {parent_sequence}
    for arm, group in predictions.groupby("arm", sort=False):
        non_parent = group.loc[~group["is_parent"].astype(bool)]
        counts = non_parent["seq"].value_counts()
        if set(counts.index) != expected or not counts.eq(1).all():
            missing = len(expected - set(counts.index))
            duplicated = int(counts.gt(1).sum())
            raise AssertionError(
                f"{arm} OOF coverage failed: {missing} missing, {duplicated} duplicated"
            )
        parent = group.loc[group["is_parent"].astype(bool), "seq"]
        if len(parent) != 1 or parent.iloc[0] != parent_sequence:
            raise AssertionError(f"{arm} must carry exactly one parent anchor row")


def contrastive_pair_metrics(pair_predictions: pd.DataFrame) -> pd.DataFrame:
    """Compute pooled pair and median per-anchor Spearman for contrastive arms."""
    rows = []
    for arm, group in pair_predictions.groupby("arm", sort=True):
        pooled = float(spearmanr(group["observed_delta"], group["prediction_delta"])[0])
        directed = pd.concat(
            [
                group[["seq_A", "observed_delta", "prediction_delta"]].rename(
                    columns={"seq_A": "anchor"}
                ),
                group[["seq_B", "observed_delta", "prediction_delta"]]
                .rename(columns={"seq_B": "anchor"})
                .assign(
                    observed_delta=lambda table: -table["observed_delta"],
                    prediction_delta=lambda table: -table["prediction_delta"],
                ),
            ],
            ignore_index=True,
        )
        anchors = []
        for _, anchor in directed.groupby("anchor", sort=False):
            if len(anchor) >= 3 and anchor["observed_delta"].nunique() > 1:
                anchors.append(
                    float(spearmanr(anchor["observed_delta"], anchor["prediction_delta"])[0])
                )
        rows.append(
            {
                "arm": arm,
                "n_pairs": len(group),
                "n_anchors": len(anchors),
                "pair_spearman": pooled,
                "median_per_anchor_spearman": float(np.nanmedian(anchors)),
            }
        )
    return pd.DataFrame(rows)


def select_models(headline: pd.DataFrame) -> pd.DataFrame:
    """Select best linear and nonlinear arms, preferring simplicity for overlapping CIs."""
    candidates = headline[headline["arm"].str.startswith("arm")].copy()
    candidates["arm_number"] = candidates["arm"].str.extract(r"^arm(\d+)")[0].astype(int)
    rows = []
    for model_class, subset in (
        ("linear", candidates[candidates["arm_number"].le(3)]),
        ("nonlinear_or_esm", candidates[candidates["arm_number"].between(4, 10)]),
    ):
        best = subset.sort_values(["spearman", "arm_number"], ascending=[False, True]).iloc[0]
        overlapping = subset.loc[
            subset["spearman_ci_high"].ge(best["spearman_ci_low"])
            & subset["spearman_ci_low"].le(best["spearman_ci_high"])
        ].sort_values("arm_number")
        selected = overlapping.iloc[0]
        rows.append(
            {
                "model_class": model_class,
                "best_point_estimate_arm": best["arm"],
                "selected_arm": selected["arm"],
                "selection_rule": "simplest arm among overlapping 95% variant-bootstrap intervals",
                "spearman": selected["spearman"],
                "spearman_ci_low": selected["spearman_ci_low"],
                "spearman_ci_high": selected["spearman_ci_high"],
            }
        )
    return pd.DataFrame(rows)
