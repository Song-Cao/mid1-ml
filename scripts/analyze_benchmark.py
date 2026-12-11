#!/usr/bin/env python3
"""Assemble stored split-A predictions into benchmark and ablation outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from mid1.benchmark import summarize_arms
from mid1.benchmark_analysis import (
    assert_oof_coverage,
    contrastive_pair_metrics,
    select_models,
)
from mid1.features.pipeline import load_feature_records
from mid1.utils import PATHS, load_config


ABLATIONS = {
    "augmentation": ("arm1_onehot_ridge", "arm2_onehot_pll_if_ridge"),
    "encoding": (
        "arm2_onehot_pll_if_ridge",
        "arm3_aaindex_pll_if_ridge",
        "arm4_esm2_mean_ridge",
    ),
    "nonlinearity": (
        "arm4_esm2_mean_ridge",
        "arm5_esm2_mean_mlp",
        "arm6_esm2_mean_random_forest",
    ),
    "objective_capacity_fixed": ("arm5_esm2_mean_mlp", "arm7_esm2_mean_contrastive"),
    "residue_vs_pooled": ("arm4_esm2_mean_ridge", "arm8_esm2_residue_cnn"),
    "reference_representation": ("arm8_esm2_residue_cnn", "arm9_esm2_delta_cnn"),
}


def assemble(
    cpu_predictions_path: Path,
    gpu_predictions_path: Path,
    pair_predictions_path: Path,
    pair_sweep_predictions_path: Path,
    ct_ablation_predictions_path: Path,
    config_path: str,
) -> None:
    """Write headline, ablation, pair-task, selection and stratified tables."""
    config = load_config(config_path)
    cpu = pd.read_csv(cpu_predictions_path)
    gpu = pd.read_csv(gpu_predictions_path)
    if "anchor_scheme" in gpu:
        primary_gpu = gpu.loc[gpu["anchor_scheme"].eq("parent")].copy()
    else:
        primary_gpu = gpu
    r3 = load_feature_records(PATHS.processed)
    r3 = r3.loc[r3["round_id"].eq("r3")].reset_index(drop=True)
    parent_sequence = str(r3.loc[r3["seq"].eq(r3["parent_seq"]), "seq"].iloc[0])
    assert_oof_coverage(
        cpu.loc[~cpu["arm"].eq("baseline_additive_null")],
        r3["seq"],
        parent_sequence=parent_sequence,
    )
    assert_oof_coverage(
        primary_gpu,
        r3["seq"],
        parent_sequence=parent_sequence,
    )
    predictions = pd.concat([cpu, primary_gpu], ignore_index=True)
    headline = summarize_arms(
        predictions,
        iterations=int(config["bootstrap_iterations"]),
        confidence_level=float(config["confidence_level"]),
        seed=int(config["seed"]),
        top_k=tuple(config["top_k"]),
    )
    headline.to_csv(PATHS.results / "tables" / "benchmark_main.csv", index=False)
    headline[
        [
            "arm",
            "n_variants",
            "spearman",
            "spearman_ci_low",
            "spearman_ci_high",
            "precision_at_50",
            "precision_at_50_ci_low",
            "precision_at_50_ci_high",
            "precision_above_reference",
            "precision_above_reference_ci_low",
            "precision_above_reference_ci_high",
        ]
    ].to_csv(PATHS.results / "tables" / "benchmark_top_ranking.csv", index=False)
    anchor_predictions = pd.concat(
        [
            gpu.loc[
                gpu["arm"].isin(
                    ["arm7_esm2_mean_contrastive", "arm10_esm2_residue_ct"]
                )
            ],
            cpu.loc[cpu["arm"].eq("baseline_additive_null")],
        ],
        ignore_index=True,
    )
    anchor_predictions["arm"] = anchor_predictions["arm"].where(
        anchor_predictions["anchor_scheme"].isna(),
        anchor_predictions["arm"]
        + ":"
        + anchor_predictions["anchor_scheme"].fillna(""),
    )
    summarize_arms(
        anchor_predictions,
        iterations=int(config["bootstrap_iterations"]),
        confidence_level=float(config["confidence_level"]),
        seed=int(config["seed"]),
        top_k=tuple(config["top_k"]),
    ).to_csv(PATHS.results / "tables" / "contrastive_anchor_schemes.csv", index=False)
    select_models(headline).to_csv(
        PATHS.results / "tables" / "selected_models.csv", index=False
    )
    additive = headline.loc[headline["arm"].eq("baseline_additive_null")]
    comparisons = []
    for name, arms in ABLATIONS.items():
        selected = headline.loc[headline["arm"].isin((*arms, "baseline_additive_null"))].copy()
        if len(selected) != len(arms) + len(additive):
            missing = set(arms) - set(selected["arm"])
            raise ValueError(f"ablation {name} lacks arms {sorted(missing)}")
        selected.insert(0, "comparison", name)
        comparisons.append(selected)
    subset = pd.read_csv(PATHS.results / "tables" / "model_ablation_linear_subsets.csv")
    subset = pd.concat([subset.loc[~subset["arm"].eq("baseline_additive_null")], additive])
    subset.insert(0, "comparison", "PLL_vs_IF_LL")
    comparisons.append(subset)
    pair_sweep = pd.read_csv(pair_sweep_predictions_path)
    pair_sweep = pair_sweep.loc[pair_sweep["anchor_scheme"].eq("parent")]
    arm7_fold1 = primary_gpu.loc[
        primary_gpu["arm"].eq("arm7_esm2_mean_contrastive")
        & primary_gpu["fold"].isin([-1, 0])
    ]
    additive_fold1 = cpu.loc[
        cpu["arm"].eq("baseline_additive_null") & cpu["fold"].isin([-1, 0])
    ]
    pair_distance_predictions = pd.concat(
        [
            arm7_fold1,
            pair_sweep,
            additive_fold1,
        ],
        ignore_index=True,
    )
    pair_distance = summarize_arms(
        pair_distance_predictions,
        iterations=int(config["bootstrap_iterations"]),
        confidence_level=float(config["confidence_level"]),
        seed=int(config["seed"]),
        top_k=tuple(config["top_k"]),
    )
    pair_distance.insert(
        1,
        "pair_distance_threshold",
        pair_distance["arm"].map(
            {
                "arm7_esm2_mean_contrastive": "5",
                "arm7_pair_distance_3": "3",
                "arm7_pair_distance_10": "10",
                "arm7_pair_distance_unlimited": "unlimited",
                "baseline_additive_null": "not_applicable",
            }
        ),
    )
    pair_distance.insert(2, "analysis_scope", "fold_1_only_sensitivity")
    pair_distance.to_csv(
        PATHS.results / "tables" / "pair_distance_ablation.csv", index=False
    )
    pair_distance.insert(0, "comparison", "pair_distance_threshold")
    comparisons.append(pair_distance)

    ct_ablation = pd.read_csv(ct_ablation_predictions_path)
    ct_ablation = ct_ablation.loc[ct_ablation["anchor_scheme"].eq("parent")]
    arm10_fold1 = primary_gpu.loc[
        primary_gpu["arm"].eq("arm10_esm2_residue_ct")
        & primary_gpu["fold"].isin([-1, 0])
    ]
    ct_predictions = pd.concat(
        [
            arm10_fold1,
            ct_ablation,
            additive_fold1,
        ],
        ignore_index=True,
    )
    ct_summary = summarize_arms(
        ct_predictions,
        iterations=int(config["bootstrap_iterations"]),
        confidence_level=float(config["confidence_level"]),
        seed=int(config["seed"]),
        top_k=tuple(config["top_k"]),
    )
    ct_summary.insert(1, "analysis_scope", "fold_1_only_sensitivity")
    ct_summary.to_csv(PATHS.results / "tables" / "ct_fitness1_ablation.csv", index=False)
    ct_summary.insert(0, "comparison", "CT_fitness_1")
    comparisons.append(ct_summary)

    pd.concat(comparisons, ignore_index=True).to_csv(
        PATHS.results / "tables" / "model_ablations.csv", index=False
    )

    pairs = pd.read_parquet(pair_predictions_path)
    additive_scores = (
        cpu.loc[cpu["arm"].eq("baseline_additive_null"), ["seq", "prediction"]]
        .drop_duplicates("seq")
        .rename(columns={"prediction": "additive_prediction"})
    )
    additive_pairs = pairs.drop_duplicates(["seq_A", "seq_B"])[
        [
            "fold",
            "row_A",
            "row_B",
            "seq_A",
            "seq_B",
            "fitness_A",
            "fitness_B",
            "observed_delta",
        ]
    ]
    additive_pairs = additive_pairs.merge(
        additive_scores.rename(
            columns={"seq": "seq_A", "additive_prediction": "prediction_A"}
        ),
        on="seq_A",
    ).merge(
        additive_scores.rename(
            columns={"seq": "seq_B", "additive_prediction": "prediction_B"}
        ),
        on="seq_B",
    )
    additive_pairs["prediction_delta"] = (
        additive_pairs["prediction_B"] - additive_pairs["prediction_A"]
    )
    additive_pairs["arm"] = "baseline_additive_null"
    pair_comparison = pd.concat([pairs, additive_pairs], ignore_index=True)
    contrastive_pair_metrics(pair_comparison).to_csv(
        PATHS.results / "tables" / "contrastive_pair_metrics.csv", index=False
    )
    _persist_training_diagnostics(gpu_predictions_path.parent / "epoch_metrics.csv")
    _plot_headline(headline)


def _persist_training_diagnostics(history_path: Path) -> None:
    """Commit primary-arm epoch histories and one convergence plot per arm."""
    history = pd.read_csv(history_path)
    required = [
        "arm", "round_id", "fold", "epoch", "train_loss", "validation_loss",
        "pairs_seen",
    ]
    missing = set(required) - set(history.columns)
    if missing:
        raise ValueError(f"neural history lacks required columns: {sorted(missing)}")
    ordered = required + [column for column in history.columns if column not in required]
    history[ordered].to_csv(
        PATHS.results / "tables" / "neural_training_history.csv", index=False
    )
    selected_columns = [
        "arm", "round_id", "fold", "selected_epoch", "stopping_bound"
    ]
    history[selected_columns].drop_duplicates().sort_values(
        ["arm", "fold"]
    ).to_csv(PATHS.results / "tables" / "neural_selected_epochs.csv", index=False)

    output = PATHS.results / "figures" / "neural_training"
    output.mkdir(parents=True, exist_ok=True)
    for arm, arm_history in history.groupby("arm", sort=True):
        figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=False)
        selection = arm_history.loc[arm_history["phase"].eq("selection")]
        refit = arm_history.loc[arm_history["phase"].eq("full_fold_refit")]
        for fold, fold_history in selection.groupby("fold", sort=True):
            axes[0].plot(
                fold_history["epoch"], fold_history["train_loss"],
                alpha=0.65, label=f"fold {fold} train",
            )
            axes[0].plot(
                fold_history["epoch"], fold_history["validation_loss"],
                alpha=0.65, linestyle="--", label=f"fold {fold} validation",
            )
        for fold, fold_history in refit.groupby("fold", sort=True):
            axes[1].plot(
                fold_history["epoch"], fold_history["train_loss"],
                alpha=0.75, label=f"fold {fold}",
            )
        axes[0].set_title("Internal-reserve epoch selection")
        axes[1].set_title("Full-fold refit")
        for axis in axes:
            axis.set_xlabel("Epoch")
            axis.set_ylabel("MSE loss")
            axis.set_yscale("log")
        axes[1].legend(fontsize=7, ncol=2)
        figure.suptitle(arm)
        figure.tight_layout()
        figure.savefig(output / f"{arm}.png", dpi=200)
        plt.close(figure)


def _plot_headline(headline: pd.DataFrame) -> None:
    models = headline.loc[headline["arm"].str.startswith("arm")].copy()
    models = models.sort_values("spearman")
    figure, axis = plt.subplots(figsize=(8, 5))
    errors = [
        models["spearman"] - models["spearman_ci_low"],
        models["spearman_ci_high"] - models["spearman"],
    ]
    axis.errorbar(models["spearman"], models["arm"], xerr=errors, fmt="o", capsize=3)
    axis.set_xlabel("Spearman (95% variant-bootstrap interval)")
    axis.set_ylabel("")
    figure.tight_layout()
    figure.savefig(PATHS.results / "figures" / "benchmark_spearman_by_arm.png", dpi=200)
    plt.close(figure)

    metrics = (
        "spearman",
        "precision_above_reference",
        "precision_at_50",
        "ndcg_at_50",
        "auroc",
        "auprc",
    )
    figure, axes = plt.subplots(2, 3, figsize=(15, 10), sharey=True)
    for axis, metric in zip(axes.flat, metrics):
        error = [
            models[metric] - models[f"{metric}_ci_low"],
            models[f"{metric}_ci_high"] - models[metric],
        ]
        axis.errorbar(models[metric], models["arm"], xerr=error, fmt="o", capsize=2)
        axis.set_title(metric.replace("_", " "))
    figure.tight_layout()
    figure.savefig(PATHS.results / "figures" / "benchmark_metrics_by_arm.png", dpi=200)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-predictions", type=Path, required=True)
    parser.add_argument("--gpu-predictions", type=Path, required=True)
    parser.add_argument("--pair-predictions", type=Path, required=True)
    parser.add_argument("--pair-sweep-predictions", type=Path, required=True)
    parser.add_argument("--ct-ablation-predictions", type=Path, required=True)
    parser.add_argument("--config", default="configs/benchmark.yaml")
    arguments = parser.parse_args()
    assemble(
        arguments.cpu_predictions,
        arguments.gpu_predictions,
        arguments.pair_predictions,
        arguments.pair_sweep_predictions,
        arguments.ct_ablation_predictions,
        arguments.config,
    )


if __name__ == "__main__":
    main()
