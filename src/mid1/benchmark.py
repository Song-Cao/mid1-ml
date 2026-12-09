"""Feature assembly and common result tables for the MID1 benchmark."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from mid1.evaluation import bootstrap_variant_metrics
from mid1.features.artifacts import load_feature, load_parent_feature


CPU_ARMS = {
    "arm1_onehot_ridge": ("ridge", ("onehot",)),
    "arm2_onehot_pll_if_ridge": ("ridge", ("onehot", "pll", "if_loglik")),
    "arm3_aaindex_pll_if_ridge": ("ridge", ("aaindex", "pll", "if_loglik")),
    "arm4_esm2_mean_ridge": ("ridge", ("esm2_mean",)),
    "arm6_esm2_mean_random_forest": ("random_forest", ("esm2_mean",)),
}


def load_benchmark_features(records: pd.DataFrame, feature_root: Path) -> dict[str, np.ndarray]:
    """Join CPU benchmark feature blocks by keys in requested record order."""
    requests = records[["seq", "parent", "parent_seq"]]
    return {
        "onehot": load_feature(feature_root / "onehot_sequence.npy", records["seq"]),
        "aaindex": load_feature(feature_root / "aaindex_sequence.npy", records["seq"]),
        "esm2_mean": load_feature(feature_root / "mean_esm2.npy", records["seq"]),
        "pll": load_parent_feature(feature_root / "pll_esm2.npy", requests),
        "if_loglik": load_parent_feature(
            feature_root / "if_loglik_ligandmpnn.npy", requests
        ),
    }


def concatenate_blocks(
    blocks: Mapping[str, np.ndarray], names: tuple[str, ...]
) -> np.ndarray:
    """Concatenate named N-by-d feature blocks as float32."""
    selected = [np.asarray(blocks[name], dtype=np.float32).reshape(len(blocks[name]), -1) for name in names]
    if len({len(block) for block in selected}) != 1:
        raise ValueError("feature blocks have different row counts")
    return np.concatenate(selected, axis=1)


def additive_null_predictions(records: pd.DataFrame, table_path: Path) -> pd.DataFrame:
    """Join the step-01 mature, non-tag additive expectation to eligible r3 variants."""
    additive = pd.read_csv(table_path)[["seq", "expected_additive_fitness"]]
    output = records[["seq", "parent", "parent_seq", "round_id", "nham", "tag_substitutions", "fitness_average"]].copy()
    output = output[output["tag_substitutions"].eq(0)].merge(additive, on="seq", how="left")
    output["prediction"] = output["expected_additive_fitness"]
    single_or_parent = output["nham"].le(1)
    output.loc[single_or_parent, "prediction"] = output.loc[single_or_parent, "fitness_average"]
    return output.dropna(subset=["prediction"])


def summarize_arms(
    predictions: pd.DataFrame,
    *,
    iterations: int,
    confidence_level: float,
    seed: int,
    top_k: tuple[int, ...],
) -> pd.DataFrame:
    """Create one headline row per arm with variant-bootstrap intervals."""
    rows = []
    for arm, group in predictions.groupby("arm", sort=False):
        measured = group.loc[~group["is_parent"].astype(bool)].dropna(
            subset=["fitness_average", "prediction"]
        )
        intervals = bootstrap_variant_metrics(
            measured["fitness_average"],
            measured["prediction"],
            iterations=iterations,
            confidence_level=confidence_level,
            seed=seed,
            top_k=top_k,
        )
        row: dict[str, object] = {
            "arm": arm,
            "n_variants": len(measured),
            "bootstrap_unit": "variant",
            "bootstrap_iterations": iterations,
        }
        for metric in intervals.itertuples(index=False):
            row[metric.metric] = metric.estimate
            row[f"{metric.metric}_ci_low"] = metric.ci_low
            row[f"{metric.metric}_ci_high"] = metric.ci_high
        rows.append(row)
    return pd.DataFrame(rows)
