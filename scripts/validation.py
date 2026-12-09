#!/usr/bin/env python3
"""Run the five stored-prediction in-silico validation analyses."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mid1.evaluation import bootstrap_variant_metrics
from mid1.external_validation import load_first24_rates
from mid1.features.artifacts import load_feature
from mid1.features.descriptors import onehot
from mid1.features.pipeline import load_feature_records
from mid1.models.baselines import fit_ridge
from mid1.ridge_extrapolation import RIDGE_FEATURES
from mid1.stability import run_suggestion_stability
from mid1.utils import (
    PATHS,
    build_run_manifest,
    create_run_directory,
    load_config,
    write_run_manifest,
)
from mid1.validation_analysis import (
    epistasis_capture,
    stratified_spearman,
    winner_recovery,
)


def prepare_external(workbook: Path) -> None:
    """Materialize the allowed first-24 rates and sequences without copying the workbook."""
    load_first24_rates(workbook).to_csv(
        PATHS.results / "tables" / "external_validation_candidates.csv", index=False
    )


def evaluate(
    config_path: str,
    selected_path: Path,
    cpu_predictions_path: Path,
    gpu_predictions_path: Path,
    round_predictions_path: Path,
) -> None:
    """Evaluate selected ridge models on first-24 rates and suggestion stability."""
    started = time.perf_counter()
    config = load_config(config_path)
    _evaluate_stored_predictions(cpu_predictions_path, gpu_predictions_path, config)
    winner_recovery(
        pd.read_csv(round_predictions_path), load_feature_records(PATHS.processed)
    ).to_csv(PATHS.results / "tables" / "winner_recovery.csv", index=False)
    selected = pd.read_csv(selected_path)["selected_arm"].tolist()
    unsupported = set(selected) - set(RIDGE_FEATURES)
    if unsupported:
        raise ValueError(
            f"validation runner lacks selected non-ridge arms: {sorted(unsupported)}"
        )
    candidates = pd.read_csv(
        PATHS.results / "tables" / "external_validation_candidates.csv"
    )
    records = load_feature_records(PATHS.processed)
    r3 = records.loc[records["round_id"].eq("r3")].reset_index(drop=True)
    targets = r3["fitness_average"].to_numpy(dtype=float)
    prediction_frames = []
    metric_rows = []
    for arm in selected:
        training = load_feature(
            PATHS.features / RIDGE_FEATURES[arm], r3["seq"]
        ).reshape(len(r3), -1)
        if arm == "arm1_onehot_ridge":
            external = onehot(candidates["seq"].str.rstrip("*").tolist())
        elif arm == "arm4_esm2_mean_ridge":
            external = load_feature(
                PATHS.features / "external_first24_mean_esm2.npy", candidates["seq"]
            ).reshape(len(candidates), -1)
        else:
            raise AssertionError(arm)
        model, selected_parameters = fit_ridge(
            training, targets, alphas=config["ridge_alphas"]
        )
        prediction = model.predict(external)
        parent_prediction = float(
            prediction[candidates["mutations"].fillna("").eq("")][0]
        )
        frame = candidates.copy()
        frame["arm"] = arm
        frame["prediction"] = prediction - parent_prediction
        frame["selected_alpha"] = selected_parameters["alpha"]
        prediction_frames.append(frame)
        interval = (
            bootstrap_variant_metrics(
                frame["normalized_rate_mean"],
                frame["prediction"],
                iterations=int(config["bootstrap_iterations"]),
                confidence_level=float(config["confidence_level"]),
                seed=int(config["seed"]),
                top_k=(),
            )
            .set_index("metric")
            .loc["spearman"]
        )
        metric_rows.append(
            {
                "arm": arm,
                "n_variants": len(frame),
                "spearman": interval["estimate"],
                "spearman_ci_low": interval["ci_low"],
                "spearman_ci_high": interval["ci_high"],
                "bootstrap_unit": "variant",
                "bootstrap_iterations": int(config["bootstrap_iterations"]),
                "scope": "first-24 plate only; range-restricted model-selected variants",
            }
        )
    metric_rows.append(
        {
            "arm": "baseline_additive_null",
            "n_variants": 0,
            "spearman": np.nan,
            "spearman_ci_low": np.nan,
            "spearman_ci_high": np.nan,
            "bootstrap_unit": "variant",
            "bootstrap_iterations": int(config["bootstrap_iterations"]),
            "scope": "not estimable: no MID1sc13-background single-mutant lookup table",
        }
    )
    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions.to_csv(
        PATHS.results / "tables" / "external_validation_predictions.csv", index=False
    )
    pd.DataFrame(metric_rows).to_csv(
        PATHS.results / "tables" / "external_validation_metrics.csv", index=False
    )
    _plot_external(predictions)
    stability_run = create_run_directory("suggestion_stability")
    run_suggestion_stability(
        selected_path, config_path, PATHS.features, stability_run,
    )
    _plot_stability()
    _plot_winner_recovery()
    run = create_run_directory("in_silico_validation")
    (run / "resolved_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n"
    )
    write_run_manifest(
        run,
        build_run_manifest(
            config=config,
            seed=int(config["seed"]),
            device="cpu",
            wall_clock_seconds=time.perf_counter() - started,
        ),
    )


def _evaluate_stored_predictions(
    cpu_predictions_path: Path, gpu_predictions_path: Path, config: dict[str, object],
) -> None:
    """Write mutation-stratified and epistasis-capture validation outputs."""
    cpu = pd.read_csv(cpu_predictions_path)
    gpu = pd.read_csv(gpu_predictions_path)
    gpu = gpu.loc[gpu["anchor_scheme"].eq("parent")]
    predictions = pd.concat([cpu, gpu], ignore_index=True)
    stratified = stratified_spearman(
        predictions,
        iterations=int(config["bootstrap_iterations"]),
        confidence_level=float(config["confidence_level"]),
        seed=int(config["seed"]),
    )
    stratified.to_csv(PATHS.results / "tables" / "benchmark_by_nham.csv", index=False)
    _plot_stratified(stratified)

    headline = pd.read_csv(PATHS.results / "tables" / "benchmark_main.csv")
    selected = pd.read_csv(PATHS.results / "tables" / "selected_models.csv").set_index(
        "model_class"
    )
    linear = str(selected.loc["linear", "selected_arm"])
    absolute_candidates = {
        "arm4_esm2_mean_ridge",
        "arm5_esm2_mean_mlp",
        "arm6_esm2_mean_random_forest",
        "arm8_esm2_residue_cnn",
        "arm9_esm2_delta_cnn",
    }
    contrastive_candidates = {"arm7_esm2_mean_contrastive", "arm10_esm2_residue_ct"}
    best_absolute = str(
        headline.loc[headline["arm"].isin(absolute_candidates)]
        .sort_values("spearman", ascending=False)
        .iloc[0]["arm"]
    )
    best_contrastive = str(
        headline.loc[headline["arm"].isin(contrastive_candidates)]
        .sort_values("spearman", ascending=False)
        .iloc[0]["arm"]
    )
    arms = [linear, best_absolute, best_contrastive]
    summary, details = epistasis_capture(
        predictions,
        pd.read_csv(PATHS.results / "tables" / "epistasis_variants_r3.csv"),
        arms,
        iterations=int(config["bootstrap_iterations"]),
        confidence_level=float(config["confidence_level"]),
        seed=int(config["seed"]),
    )
    summary = pd.concat(
        [
            summary,
            pd.DataFrame(
                [
                    {
                        "arm": "baseline_additive_null",
                        "n_variants": details["seq"].nunique(),
                        "improvement_over_measured_single_additivity_spearman": np.nan,
                        "improvement_over_measured_single_additivity_spearman_ci_low": np.nan,
                        "improvement_over_measured_single_additivity_spearman_ci_high": np.nan,
                        "bootstrap_unit": "variant",
                        "bootstrap_iterations": int(config["bootstrap_iterations"]),
                        "status": "not applicable: prediction equals measured-single additivity",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    summary.to_csv(PATHS.results / "tables" / "epistasis_capture.csv", index=False)
    _plot_epistasis(details, arms)


def _plot_stratified(stratified: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(9, 5))
    for arm, group in stratified.groupby("arm", sort=False):
        axis.plot(group["nham"], group["spearman"], marker="o", label=arm)
    axis.axhline(0.0, color="black", linewidth=0.7)
    axis.set_xlabel("Mature mutation count")
    axis.set_ylabel("Spearman")
    axis.legend(fontsize=6, ncol=2, frameon=False)
    figure.tight_layout()
    figure.savefig(
        PATHS.results / "figures" / "additive_null_vs_arms_by_nham.png", dpi=200
    )
    plt.close(figure)


def _plot_epistasis(details: pd.DataFrame, arms: list[str]) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    for axis, arm in zip(axes, arms):
        group = details.loc[details["arm"].eq(arm)]
        axis.scatter(
            group["expected_additive_fitness"], group["prediction"], s=7, alpha=0.35
        )
        axis.set_title(arm)
        axis.set_xlabel("Additive expectation")
    axes[0].set_ylabel("Model prediction")
    figure.tight_layout()
    figure.savefig(PATHS.results / "figures" / "epistasis_scatter.png", dpi=200)
    plt.close(figure)


def _plot_external(predictions: pd.DataFrame) -> None:
    arms = predictions["arm"].drop_duplicates().tolist()
    figure, axes = plt.subplots(1, len(arms), figsize=(5 * len(arms), 4), squeeze=False)
    for axis, arm in zip(axes[0], arms):
        group = predictions.loc[predictions["arm"].eq(arm)]
        axis.scatter(group["prediction"], group["normalized_rate_mean"], s=25)
        axis.set_title(arm)
        axis.set_xlabel("Predicted score")
        axis.set_ylabel("Corrected normalized rate")
    figure.tight_layout()
    figure.savefig(
        PATHS.results / "figures" / "external_validation_first24.png", dpi=200
    )
    plt.close(figure)


def _plot_stability() -> None:
    table = pd.read_csv(PATHS.results / "tables" / "suggestion_stability.csv")
    figure, axis = plt.subplots(figsize=(8, 5))
    for (arm, replicate_type), group in table.groupby(
        ["arm", "replicate_type"], sort=False
    ):
        axis.plot(
            group["top_n"],
            group["mean_jaccard"],
            marker="o",
            label=f"{arm} ({replicate_type})",
        )
    axis.set_xlabel("Top N")
    axis.set_ylabel("Mean pairwise Jaccard")
    axis.legend(fontsize=7, frameon=False)
    figure.tight_layout()
    figure.savefig(PATHS.results / "figures" / "suggestion_stability.png", dpi=200)
    plt.close(figure)


def _plot_winner_recovery() -> None:
    table = pd.read_csv(PATHS.results / "tables" / "winner_recovery.csv")
    figure, axis = plt.subplots(figsize=(8, 4))
    labels = table["arm"] + "\n" + table["winner"]
    axis.bar(labels, table["winner_percentile"])
    axis.set_ylim(0, 100)
    axis.set_ylabel("Winner percentile among candidates")
    axis.tick_params(axis="x", labelrotation=25)
    figure.tight_layout()
    figure.savefig(
        PATHS.results / "figures" / "winner_recovery_percentiles.png", dpi=200
    )
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-external", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument(
        "--workbook", type=Path, default=None,
    )
    parser.add_argument(
        "--selected",
        type=Path,
        default=PATHS.results / "tables" / "selected_models.csv",
    )
    parser.add_argument(
        "--cpu-predictions",
        type=Path,
        default=PATHS.results / "runs" / "benchmark_cpu_arms_modal" / "predictions.csv",
    )
    parser.add_argument(
        "--gpu-predictions",
        type=Path,
        default=PATHS.results / "runs" / "benchmark_gpu_arms_modal" / "predictions.csv",
    )
    parser.add_argument(
        "--round-predictions", type=Path, required=False,
    )
    parser.add_argument("--config", default="configs/benchmark.yaml")
    arguments = parser.parse_args()
    if arguments.prepare_external == arguments.evaluate:
        parser.error("select exactly one of --prepare-external and --evaluate")
    if arguments.prepare_external:
        config = load_config(arguments.config)
        workbook = (
            arguments.workbook
            or Path(str(config["external_validation_workbook"])).expanduser()
        )
        if not workbook.exists():
            raise FileNotFoundError(workbook)
        prepare_external(workbook)
    else:
        if arguments.round_predictions is None:
            parser.error("--evaluate requires --round-predictions")
        evaluate(
            arguments.config,
            arguments.selected,
            arguments.cpu_predictions,
            arguments.gpu_predictions,
            arguments.round_predictions,
        )


if __name__ == "__main__":
    main()
