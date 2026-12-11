#!/usr/bin/env python3
"""Run and summarize the conditional ESM-C backbone comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from mid1.benchmark import summarize_arms
from mid1.esmc_benchmark import train_esmc_mean_random_forest, train_esmc_mean_ridge
from mid1.utils import PATHS, load_config


def summarize_esmc(
    esm2_cpu_predictions: str | Path,
    esm2_gpu_predictions: str | Path,
    esmc_ridge_predictions: str | Path,
    esmc_random_forest_predictions: str | Path,
    esmc_mlp_predictions: str | Path,
    output: str | Path,
) -> pd.DataFrame:
    """Write the six-cell pooled-mean learner-by-backbone comparison."""
    cpu = pd.read_csv(esm2_cpu_predictions)
    gpu = pd.read_csv(esm2_gpu_predictions)
    ridge = pd.read_csv(esmc_ridge_predictions)
    forest = pd.read_csv(esmc_random_forest_predictions)
    mlp = pd.read_csv(esmc_mlp_predictions)
    selected = pd.concat(
        [
            cpu.loc[
                cpu["arm"].isin(
                    ["arm4_esm2_mean_ridge", "arm6_esm2_mean_random_forest"]
                )
            ],
            gpu.loc[
                gpu["arm"].eq("arm5_esm2_mean_mlp")
                & gpu["anchor_scheme"].fillna("parent").eq("parent")
            ],
            ridge,
            forest,
            mlp,
        ],
        ignore_index=True,
    )
    config = load_config("configs/benchmark.yaml")
    table = summarize_arms(
        selected,
        iterations=int(config["bootstrap_iterations"]),
        confidence_level=float(config["confidence_level"]),
        seed=int(config["seed"]),
        top_k=tuple(config["top_k"]),
    )
    table.insert(
        1,
        "backbone",
        table["arm"].map(
            {
                "arm4_esm2_mean_ridge": "ESM-2",
                "arm4_esmc_mean_ridge": "ESM-C",
                "arm5_esm2_mean_mlp": "ESM-2",
                "arm5_esmc_mean_mlp": "ESM-C",
                "arm6_esm2_mean_random_forest": "ESM-2",
                "arm6_esmc_mean_random_forest": "ESM-C",
            }
        ),
    )
    table.insert(
        2,
        "learner",
        table["arm"].map(
            {
                "arm4_esm2_mean_ridge": "ridge",
                "arm4_esmc_mean_ridge": "ridge",
                "arm5_esm2_mean_mlp": "multilayer_perceptron",
                "arm5_esmc_mean_mlp": "multilayer_perceptron",
                "arm6_esm2_mean_random_forest": "random_forest",
                "arm6_esmc_mean_random_forest": "random_forest",
            }
        ),
    )
    table = table.sort_values(["learner", "backbone"]).reset_index(drop=True)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    plotting = table.copy()
    figure, axis = plt.subplots(figsize=(8, 4.5))
    labels = (
        plotting["arm"]
        .str.replace("_esm2_", "\nESM-2\n", regex=False)
        .str.replace("_esmc_", "\nESM-C\n", regex=False)
    )
    axis.errorbar(
        range(len(plotting)),
        plotting["spearman"],
        yerr=[
            plotting["spearman"] - plotting["spearman_ci_low"],
            plotting["spearman_ci_high"] - plotting["spearman"],
        ],
        fmt="o",
        capsize=4,
    )
    axis.set_xticks(range(len(plotting)), labels, rotation=15, ha="right")
    axis.set_ylabel("Spearman correlation")
    axis.set_title("Pooled-embedding learner and backbone comparison")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(PATHS.results / "figures" / "esmc_backbone_comparison.png", dpi=180)
    plt.close(figure)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("cpu", "analyze"), required=True)
    parser.add_argument("--feature-root", default="data/features")
    parser.add_argument("--output-root", default="results/runs/esmc_mean_ridge")
    parser.add_argument(
        "--rf-output-root", default="results/runs/esmc_mean_random_forest"
    )
    parser.add_argument(
        "--esm2-cpu-predictions",
        default="results/runs/20261209T214407Z_benchmark_cpu_arms/predictions.csv",
    )
    parser.add_argument(
        "--esm2-gpu-predictions",
        default="results/runs/benchmark_gpu_arms_modal/predictions.csv",
    )
    arguments = parser.parse_args()
    if arguments.mode == "cpu":
        print(train_esmc_mean_ridge(
            "configs/benchmark.yaml", arguments.feature_root, arguments.output_root
        ))
        print(
            train_esmc_mean_random_forest(
                "configs/benchmark.yaml", arguments.feature_root, arguments.rf_output_root
            )
        )
    else:
        table = summarize_esmc(
            arguments.esm2_cpu_predictions,
            arguments.esm2_gpu_predictions,
            "results/runs/esmc_mean_ridge/predictions.csv",
            "results/runs/esmc_mean_random_forest/predictions.csv",
            "results/runs/esmc_mean_mlp_modal/predictions.csv",
            PATHS.results / "tables" / "esmc_backbone_comparison.csv",
        )
        print(
            table[["arm", "spearman", "spearman_ci_low", "spearman_ci_high"]].to_string(
                index=False
            )
        )


if __name__ == "__main__":
    main()
