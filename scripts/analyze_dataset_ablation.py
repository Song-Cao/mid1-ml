#!/usr/bin/env python3
"""Compare r3-only and pooled-round contrastive training on identical r3 folds."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from mid1.benchmark import summarize_arms
from mid1.features.pipeline import load_feature_records
from mid1.utils import PATHS, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r3-only", type=Path, required=True)
    parser.add_argument("--pooled", type=Path, required=True)
    parser.add_argument("--cpu-predictions", type=Path, required=True)
    parser.add_argument("--config", default="configs/benchmark.yaml")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    r3 = pd.read_csv(arguments.r3_only)
    r3 = r3.loc[
        r3["anchor_scheme"].eq("parent")
        & r3["arm"].isin(["arm7_esm2_mean_contrastive", "arm10_esm2_residue_ct"])
    ]
    pooled = pd.read_csv(arguments.pooled)
    pooled = pooled.loc[pooled["anchor_scheme"].eq("parent")]
    cpu = pd.read_csv(arguments.cpu_predictions)
    additive = cpu.loc[cpu["arm"].eq("baseline_additive_null")]
    predictions = pd.concat([r3, pooled, additive], ignore_index=True)
    summarize_arms(
        predictions,
        iterations=int(config["bootstrap_iterations"]),
        confidence_level=float(config["confidence_level"]),
        seed=int(config["seed"]),
        top_k=tuple(config["top_k"]),
    ).to_csv(PATHS.results / "tables" / "dataset_ablation.csv", index=False)
    _write_recurrent_sequences()


def _write_recurrent_sequences() -> None:
    records = load_feature_records(PATHS.processed)
    repeated = records.groupby("seq").filter(lambda group: group["round_id"].nunique() > 1)
    rows = []
    for sequence, group in repeated.groupby("seq", sort=True):
        ordered = group.sort_values("round_id")
        labels = ordered["fitness_average"].to_numpy(dtype=float)
        rows.append(
            {
                "seq": sequence,
                "n_rounds": ordered["round_id"].nunique(),
                "rounds": ";".join(ordered["round_id"]),
                "fitness_by_round": ";".join(
                    f"{round_id}:{fitness:.8g}"
                    for round_id, fitness in zip(
                        ordered["round_id"], ordered["fitness_average"]
                    )
                ),
                "fitness_range": labels.max() - labels.min(),
                "contradictory_label": not all(labels == labels[0]),
            }
        )
    table = pd.DataFrame(rows)
    if len(table) != 86:
        raise AssertionError(f"expected 86 recurring sequences, found {len(table)}")
    table.to_csv(
        PATHS.results / "tables" / "dataset_ablation_recurrent_sequences.csv", index=False
    )


if __name__ == "__main__":
    main()
