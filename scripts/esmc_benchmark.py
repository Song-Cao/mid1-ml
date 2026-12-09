#!/usr/bin/env python3
"""Run and summarize the conditional ESM-C backbone comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from mid1.benchmark import summarize_arms
from mid1.esmc_benchmark import assert_required_arms, train_esmc_mean_ridge
from mid1.utils import PATHS, load_config


def summarize_esmc(
    esm2_cpu_predictions: str | Path,
    esm2_gpu_predictions: str | Path,
    esmc_ridge_predictions: str | Path,
    esmc_cnn_predictions: str | Path,
    output: str | Path,
) -> pd.DataFrame:
    """Write the ESM-2/ESM-C comparison with the additive null alongside."""
    cpu = pd.read_csv(esm2_cpu_predictions)
    gpu = pd.read_csv(esm2_gpu_predictions)
    ridge = pd.read_csv(esmc_ridge_predictions)
    cnn = pd.read_csv(esmc_cnn_predictions)
    selected = pd.concat(
        [
            cpu.loc[
                cpu["arm"].isin(["arm4_esm2_mean_ridge", "baseline_additive_null"])
            ],
            gpu.loc[
                gpu["arm"].eq("arm8_esm2_residue_cnn")
                & gpu["anchor_scheme"].fillna("parent").eq("parent")
            ],
            ridge,
            cnn,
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
                "arm8_esm2_residue_cnn": "ESM-2",
                "arm8_esmc_residue_cnn": "ESM-C",
                "baseline_additive_null": "none",
            }
        ),
    )
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    plotting = table.loc[~table["arm"].eq("baseline_additive_null")].copy()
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
    axis.set_title("Conditional ESM-C backbone comparison")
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
    arguments = parser.parse_args()
    assert_required_arms(PATHS.results / "tables" / "benchmark_main.csv")
    if arguments.mode == "cpu":
        print(
            train_esmc_mean_ridge(
                "configs/benchmark.yaml", arguments.feature_root, arguments.output_root
            )
        )
    else:
        table = summarize_esmc(
            "results/runs/benchmark_cpu_arms_modal/predictions.csv",
            "results/runs/benchmark_gpu_arms_modal/predictions.csv",
            "results/runs/esmc_mean_ridge/predictions.csv",
            "results/runs/esmc_residue_cnn_modal/predictions.csv",
            PATHS.results / "tables" / "esmc_backbone_comparison.csv",
        )
        print(
            table[["arm", "spearman", "spearman_ci_low", "spearman_ci_high"]].to_string(
                index=False
            )
        )


if __name__ == "__main__":
    main()
