#!/usr/bin/env python3
"""Run model ablations against stored MID1 split-A predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mid1.benchmark import (
    additive_null_predictions,
    concatenate_blocks,
    load_benchmark_features,
    summarize_arms,
)
from mid1.datasets import fold_rows
from mid1.features.pipeline import load_feature_records
from mid1.models.baselines import fit_ridge
from mid1.utils import PATHS, create_run_directory, load_config, seed_everything


def linear_subset_ablation(config_path: str) -> Path:
    """Refit arm 2 with PLL-only and IF-LL-only augmentation on r3 split A."""
    config = load_config(config_path)
    seed = int(config["seed"])
    seed_everything(seed)
    records = load_feature_records(PATHS.processed)
    records = records.loc[records["round_id"].eq("r3")].reset_index(drop=True)
    membership = pd.read_csv(PATHS.results / "tables" / "benchmark_split_membership.csv")
    membership = membership.loc[membership["round_id"].eq("r3")].reset_index(drop=True)
    membership["variant_row"] = np.arange(len(membership), dtype=np.int64)
    blocks = load_benchmark_features(records, PATHS.features)
    targets = records["fitness_average"].to_numpy(dtype=float)
    parent_row = int(np.flatnonzero(records["seq"].eq(records["parent_seq"]))[0])
    output_frames = []
    hyperparameters = []
    for arm, names in (
        ("arm2_ablation_onehot_pll", ("onehot", "pll")),
        ("arm2_ablation_onehot_if", ("onehot", "if_loglik")),
    ):
        features = concatenate_blocks(blocks, names)
        for fold in range(int(config["n_folds"])):
            training, test = fold_rows(membership, fold)
            model, selected = fit_ridge(
                features[training], targets[training], alphas=config["ridge_alphas"]
            )
            prediction = model.predict(features[test]) - model.predict(features[[parent_row]])[0]
            frame = records.iloc[test][
                ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
            ].copy()
            frame["prediction"] = prediction
            frame["fold"] = fold
            frame["arm"] = arm
            frame["is_parent"] = False
            output_frames.append(frame)
            hyperparameters.append({"arm": arm, "fold": fold, **selected})
        parent = records.iloc[[parent_row]][
            ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
        ].copy()
        parent["prediction"] = 0.0
        parent["fold"] = -1
        parent["arm"] = arm
        parent["is_parent"] = True
        output_frames.append(parent)
    additive = additive_null_predictions(
        records, PATHS.results / "tables" / "epistasis_variants_r3.csv"
    )
    additive["fold"] = additive["seq"].map(membership.set_index("seq")["fold"])
    additive["arm"] = "baseline_additive_null"
    additive["is_parent"] = additive["seq"].eq(additive["parent_seq"])
    output_frames.append(additive)
    predictions = pd.concat(output_frames, ignore_index=True)
    run = create_run_directory("model_ablation_linear_subsets")
    predictions.to_csv(run / "predictions.csv", index=False)
    pd.DataFrame(hyperparameters).to_csv(run / "hyperparameters.csv", index=False)
    summary = summarize_arms(
        predictions,
        iterations=int(config["bootstrap_iterations"]),
        confidence_level=float(config["confidence_level"]),
        seed=seed,
        top_k=tuple(config["top_k"]),
    )
    summary.to_csv(PATHS.results / "tables" / "model_ablation_linear_subsets.csv", index=False)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linear-subsets", action="store_true")
    parser.add_argument("--config", default="configs/benchmark.yaml")
    arguments = parser.parse_args()
    if not arguments.linear_subsets:
        parser.error("select --linear-subsets")
    print(linear_subset_ablation(arguments.config))


if __name__ == "__main__":
    main()
