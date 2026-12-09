#!/usr/bin/env python3
"""Build deterministic, auditable benchmark split memberships."""

from __future__ import annotations

import argparse

from mid1.datasets import mutation_count_membership, random_kfold_membership
from mid1.features.pipeline import load_feature_records
from mid1.utils import PATHS, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/benchmark.yaml")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    records = load_feature_records(PATHS.processed).reset_index(drop=True)
    membership = random_kfold_membership(
        records,
        n_folds=int(config["n_folds"]),
        seed=int(config["seed"]),
    )
    membership["nham"] = records["nham"].to_numpy()
    for k in (1, 2, 3):
        membership[f"mutation_count_k{k}"] = mutation_count_membership(records, k)
    membership["analysis_convention"] = (
        "fitness_estimable=True; random folds within round; parent pinned to train"
    )
    destination = PATHS.results / "tables" / "benchmark_split_membership.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    membership.to_csv(destination, index=False)


if __name__ == "__main__":
    main()
