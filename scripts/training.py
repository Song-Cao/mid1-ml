#!/usr/bin/env python3
"""Train and persist MID1 benchmark arms."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mid1.benchmark import (
    CPU_ARMS,
    additive_null_predictions,
    concatenate_blocks,
    load_benchmark_features,
    summarize_arms,
)
from mid1.datasets import fold_rows
from mid1.features.artifacts import load_parent_feature
from mid1.features.pipeline import load_feature_records
from mid1.models.baselines import fit_random_forest, fit_ridge
from mid1.utils import (
    PATHS,
    build_run_manifest,
    create_run_directory,
    load_config,
    seed_everything,
    write_run_manifest,
)


def train_cpu_arms(config_path: str) -> Path:
    """Train arms 1, 2, 3, 4 and 6 on r3 random five-fold split A."""
    started = time.perf_counter()
    config = load_config(config_path)
    seed = int(config["seed"])
    seed_everything(seed)
    records = load_feature_records(PATHS.processed)
    records = records.loc[records["round_id"].eq("r3")].reset_index(drop=True)
    membership_all = pd.read_csv(PATHS.results / "tables" / "benchmark_split_membership.csv")
    membership = membership_all.loc[membership_all["round_id"].eq("r3")].reset_index(drop=True)
    membership["variant_row"] = np.arange(len(membership), dtype=np.int64)
    if not membership["seq"].equals(records["seq"]):
        raise ValueError("r3 split membership and feature records are not row-aligned")
    feature_root = Path(os.environ.get("MID1_FEATURE_ROOT", str(PATHS.features)))
    blocks = load_benchmark_features(records, feature_root)
    targets = records["fitness_average"].to_numpy(dtype=float)
    parent_row = int(np.flatnonzero(records["seq"].eq(records["parent_seq"]))[0])
    prediction_frames = []
    hyperparameters = []
    for arm, (model_kind, block_names) in CPU_ARMS.items():
        features = concatenate_blocks(blocks, block_names)
        arm_predictions = []
        for fold in range(int(config["n_folds"])):
            train_rows, test_rows = fold_rows(membership, fold)
            if model_kind == "ridge":
                model, selected = fit_ridge(
                    features[train_rows], targets[train_rows], alphas=config["ridge_alphas"]
                )
            else:
                model, selected = fit_random_forest(
                    features[train_rows],
                    targets[train_rows],
                    grid=config["random_forest"],
                    seed=seed,
                )
            parent_prediction = float(model.predict(features[[parent_row]])[0])
            predicted = model.predict(features[test_rows]) - parent_prediction
            frame = records.iloc[test_rows][
                ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
            ].copy()
            frame["prediction"] = predicted
            frame["fold"] = fold
            frame["arm"] = arm
            frame["is_parent"] = False
            arm_predictions.append(frame)
            hyperparameters.append({"arm": arm, "fold": fold, **selected})
        parent = records.iloc[[parent_row]][
            ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
        ].copy()
        parent["prediction"] = 0.0
        parent["fold"] = -1
        parent["arm"] = arm
        parent["is_parent"] = True
        arm_frame = pd.concat([*arm_predictions, parent], ignore_index=True)
        if len(arm_frame) != len(records) or arm_frame["seq"].duplicated().any():
            raise AssertionError(f"{arm} does not cover every r3 variant exactly once")
        prediction_frames.append(arm_frame)

    requests = records[["seq", "parent", "parent_seq"]]
    for arm, filename in (
        ("baseline_pll_esm2", "pll_esm2.npy"),
        ("baseline_if_loglik", "if_loglik_ligandmpnn.npy"),
    ):
        frame = records[
            ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
        ].copy()
        frame["prediction"] = load_parent_feature(feature_root / filename, requests)[:, 0]
        frame["fold"] = membership["fold"].to_numpy()
        frame["arm"] = arm
        frame["is_parent"] = frame["seq"].eq(frame["parent_seq"])
        prediction_frames.append(frame)
    additive = additive_null_predictions(
        records, PATHS.results / "tables" / "epistasis_variants_r3.csv"
    )
    additive["fold"] = additive["seq"].map(membership.set_index("seq")["fold"])
    additive["arm"] = "baseline_additive_null"
    additive["is_parent"] = additive["seq"].eq(additive["parent_seq"])
    prediction_frames.append(additive)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    run_directory = create_run_directory("benchmark_cpu_arms")
    predictions.to_csv(run_directory / "predictions.csv", index=False)
    pd.DataFrame(hyperparameters).to_csv(run_directory / "hyperparameters.csv", index=False)
    resolved = run_directory / "resolved_config.json"
    resolved.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    write_run_manifest(
        run_directory,
        build_run_manifest(
            config=config,
            seed=seed,
            device="cpu",
            wall_clock_seconds=time.perf_counter() - started,
        ),
    )
    headline = summarize_arms(
        predictions,
        iterations=int(config["bootstrap_iterations"]),
        confidence_level=float(config["confidence_level"]),
        seed=seed,
        top_k=tuple(config["top_k"]),
    )
    headline.to_csv(PATHS.results / "tables" / "benchmark_main_cpu.csv", index=False)
    pd.DataFrame(hyperparameters).to_csv(
        PATHS.results / "tables" / "benchmark_cpu_hyperparameters.csv", index=False
    )
    return run_directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-arms", action="store_true")
    parser.add_argument("--config", default="configs/benchmark.yaml")
    arguments = parser.parse_args()
    if not arguments.cpu_arms:
        parser.error("select --cpu-arms")
    print(train_cpu_arms(arguments.config))


if __name__ == "__main__":
    main()
