#!/usr/bin/env python3
"""Generate section-3 MID1 variant statistics from canonical processed tables."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mid1.numbering import parse_mutation
from mid1.schema import adapt_legacy
from mid1.utils import PATHS, load_config
from mid1.variant_stats import (
    POSITIONAL_CONVENTION,
    additive_variant_tables,
    additivity_baseline,
    analytical_variants,
    coverage_matrix,
    coverage_summary,
    motif_epistasis_matrix,
    mutation_combinability_scores,
    position_set_overlap,
    top_variant_tables,
    trajectory_table,
)

ROUND_IDS = ("r1", "r2", "r3")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--round", choices=ROUND_IDS, dest="round_id")
    selection.add_argument("--all", action="store_true", dest="all_rounds")
    return parser.parse_args()


def _read_canonical(path: Path) -> pd.DataFrame:
    return adapt_legacy(pd.read_csv(path))


def _write_table(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.12g", line_terminator="\n")


def _plot_positional_scores(scores: pd.DataFrame, round_id: str, figures: Path) -> None:
    for column, label in (
        ("mutability_score", "Mutability score (median single-mutant fitness)"),
        ("combinability_score", "Combinability score (fraction combinable)"),
    ):
        figure, axis = plt.subplots(figsize=(11, 4))
        axis.bar(scores["position"], scores[column], width=0.8)
        axis.set(xlabel="Mature position", ylabel=label, title=POSITIONAL_CONVENTION)
        axis.set_xlim(0, 96)
        figure.tight_layout()
        figure.savefig(figures / f"{column.removesuffix('_score')}_{round_id}.png", dpi=180)
        plt.close(figure)


def _plot_coverage(matrix: pd.DataFrame, round_id: str, figures: Path) -> None:
    columns = [f"substitution_{index:02d}" for index in range(1, 20)]
    values = matrix[columns].to_numpy(dtype=float)
    figure, axis = plt.subplots(figsize=(9, 11))
    image = axis.imshow(values > 0, aspect="auto", interpolation="nearest", cmap="Blues")
    axis.set(
        xlabel="Ordered non-parent amino-acid substitution (1..19)",
        ylabel="Mature position",
        title=POSITIONAL_CONVENTION,
    )
    axis.set_yticks(np.arange(4, 95, 5), np.arange(5, 96, 5))
    figure.colorbar(image, ax=axis, label="Observed")
    figure.tight_layout()
    figure.savefig(figures / f"coverage_matrix_{round_id}.png", dpi=180)
    plt.close(figure)


def _plot_nham(
    before: pd.DataFrame,
    after: pd.DataFrame,
    round_id: str,
    figures: Path,
    *,
    noise_filter_applied: bool,
) -> None:
    before_counts = analytical_variants(before)["nham"].value_counts().sort_index()
    after_counts = analytical_variants(after)["nham"].value_counts().sort_index()
    orders = sorted(set(before_counts.index) | set(after_counts.index))
    x = np.arange(len(orders))
    figure, axis = plt.subplots(figsize=(7, 4))
    if noise_filter_applied:
        axis.bar(
            x - 0.2,
            [before_counts.get(order, 0) for order in orders],
            0.4,
            label="Before noise",
        )
        axis.bar(
            x + 0.2,
            [after_counts.get(order, 0) for order in orders],
            0.4,
            label="Model dataset",
        )
    else:
        axis.bar(
            x,
            [after_counts.get(order, 0) for order in orders],
            0.7,
            label="Model dataset; noise gate disabled",
        )
    axis.set_xticks(x, [int(order) for order in orders])
    axis.set(xlabel="Mature substitutions (nham)", ylabel="Variants", title=POSITIONAL_CONVENTION)
    axis.legend()
    figure.tight_layout()
    figure.savefig(figures / f"nham_distribution_{round_id}.png", dpi=180)
    plt.close(figure)


def _plot_additivity(variants: pd.DataFrame, round_id: str, figures: Path) -> None:
    complete = variants.dropna(subset=["expected_additive_fitness", "fitness_average"])
    figure, axis = plt.subplots(figsize=(6, 5))
    if not complete.empty:
        scatter = axis.scatter(
            complete["expected_additive_fitness"],
            complete["fitness_average"],
            c=complete["nham"],
            s=14,
            alpha=0.7,
            cmap="viridis",
        )
        limits = [
            min(complete["expected_additive_fitness"].min(), complete["fitness_average"].min()),
            max(complete["expected_additive_fitness"].max(), complete["fitness_average"].max()),
        ]
        axis.plot(limits, limits, "k--", linewidth=1, label="Identity")
        figure.colorbar(scatter, ax=axis, label="nham")
    axis.set(
        xlabel="Expected additive fitness",
        ylabel="Observed fitness",
        title=f"{round_id}: {POSITIONAL_CONVENTION}",
    )
    figure.tight_layout()
    figure.savefig(figures / f"additivity_baseline_{round_id}.png", dpi=180)
    plt.close(figure)


def _plot_set_overlap(sets: pd.DataFrame, round_id: str, figures: Path) -> None:
    columns = (
        "repeated_in_top20",
        "top_decile_mutability",
        "top_decile_combinability",
    )
    selected = sets.loc[sets["in_any_set"], ["position", *columns]]
    figure, axis = plt.subplots(figsize=(max(7, len(selected) * 0.35), 4))
    if not selected.empty:
        axis.imshow(selected[list(columns)].to_numpy(bool).T, aspect="auto", cmap="Greys")
        axis.set_xticks(np.arange(len(selected)), selected["position"].astype(int), rotation=90)
    axis.set_yticks(np.arange(len(columns)), [column.replace("_", " ") for column in columns])
    axis.set(xlabel="Mature position", title=POSITIONAL_CONVENTION)
    figure.tight_layout()
    figure.savefig(figures / f"position_set_overlap_{round_id}.png", dpi=180)
    plt.close(figure)


def _plot_epistasis_histograms(
    variants: pd.DataFrame,
    frame: pd.DataFrame,
    motifs: Sequence[str],
    round_id: str,
    figures: Path,
) -> None:
    analytical = analytical_variants(frame).set_index("seq")
    destination = figures / "epistasis"
    destination.mkdir(parents=True, exist_ok=True)
    for motif_text in motifs:
        motif = parse_mutation(motif_text)
        carrying_sequences = set(
            analytical.index[
                analytical.index.to_series().str[motif.position + 3].eq(motif.mutant)
            ]
        )
        values = variants.loc[
            variants["seq"].isin(carrying_sequences), "epistasis"
        ].dropna()
        figure, axis = plt.subplots(figsize=(6, 4))
        if not values.empty:
            axis.hist(values, bins=25)
        axis.axvline(0, color="black", linestyle="--", linewidth=1)
        axis.set(
            xlabel="Epistasis: observed - additive",
            ylabel="Variants",
            title=f"{round_id}, state {motif_text}; {POSITIONAL_CONVENTION}",
        )
        figure.tight_layout()
        figure.savefig(destination / f"{round_id}_{motif_text}.png", dpi=180)
        plt.close(figure)


def _plot_trajectory(trajectory: pd.DataFrame, figures: Path) -> None:
    cumulative = trajectory.loc[trajectory["set_type"].eq("cumulative_vs_MID1sc10")]
    figure, axis = plt.subplots(figsize=(11, 4))
    for row in cumulative.itertuples():
        positions = [parse_mutation(value).position for value in row.mutations.split(",")]
        axis.scatter(positions, [row.step] * len(positions), s=70, label=row.target)
    axis.axvline(6, color="orange", linestyle=":", label="Position 6 revisit")
    axis.axvline(43, color="red", linestyle=":", label="Position 43 reversion")
    axis.set(
        xlabel="Mature position",
        ylabel="Evolution step",
        yticks=(1, 2, 3),
        title="Cumulative mutations versus MID1sc10; mature numbering",
    )
    axis.legend(ncol=3, fontsize=8)
    figure.tight_layout()
    figure.savefig(figures / "trajectory.png", dpi=180)
    plt.close(figure)


def _run_round(round_id: str, config: Mapping[str, object]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    tables = PATHS.results / "tables"
    figures = PATHS.results / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    before = _read_canonical(PATHS.processed / f"variant_data_unfiltered_{round_id}.csv")
    after = _read_canonical(PATHS.processed / f"variant_data_{round_id}.csv")
    additive = additive_variant_tables(after, round_id)

    _write_table(additive.positions, tables / f"positional_scores_{round_id}.csv")
    combinability_columns = [
        "round", "seq", "mutations", "nham", "fitness_average", "fitness_std",
        "expected_additive_fitness", "expected_additive_std", "combinable",
        "missing_constituents", "analysis_convention",
    ]
    _write_table(
        additive.variants[combinability_columns],
        tables / f"combinability_variants_{round_id}.csv",
    )
    _write_table(additive.variants, tables / f"epistasis_variants_{round_id}.csv")

    statistics_config = config["statistics"]
    motifs = tuple(statistics_config["motif_mutations"]) + tuple(
        statistics_config["transient_motif_mutations"]
    )
    motif_matrix = motif_epistasis_matrix(additive.variants, after, motifs, round_id)
    if len(motif_matrix) != 95 * 8:
        raise AssertionError(f"{round_id}: epistasis motif matrix is not 95 x 8")
    _write_table(motif_matrix, tables / f"epistasis_motif_matrix_{round_id}.csv")

    matrix = coverage_matrix(after, round_id)
    _write_table(matrix, tables / f"coverage_matrix_{round_id}.csv")
    summary = coverage_summary(before, after, round_id)
    baseline = additivity_baseline(additive.variants, round_id)
    top_variants = top_variant_tables(
        after,
        round_id,
        top_variant_count=int(statistics_config["top_variant_count"]),
    )
    mutation_scores = mutation_combinability_scores(additive.variants, round_id)
    position_sets = position_set_overlap(
        after,
        additive.positions,
        top_variant_count=int(statistics_config["top_variant_count"]),
        top_decile_fraction=float(statistics_config["top_decile_fraction"]),
        round_id=round_id,
    )
    _write_table(top_variants.variants, tables / f"top_variants_{round_id}.csv")
    _write_table(
        top_variants.recurrent_positions,
        tables / f"top_variant_recurrent_positions_{round_id}.csv",
    )
    _write_table(
        mutation_scores,
        tables / f"mutation_combinability_{round_id}.csv",
    )
    _write_table(position_sets, tables / f"position_set_overlap_{round_id}.csv")

    _plot_positional_scores(additive.positions, round_id, figures)
    _plot_coverage(matrix, round_id, figures)
    _plot_nham(
        before,
        after,
        round_id,
        figures,
        noise_filter_applied=bool(config["noise_filter"]["apply"]),
    )
    _plot_additivity(additive.variants, round_id, figures)
    _plot_set_overlap(position_sets, round_id, figures)
    _plot_epistasis_histograms(additive.variants, after, motifs, round_id, figures)
    return summary, baseline


def main() -> None:
    """Generate requested round statistics and shared trajectory artefacts."""

    args = _parse_args()
    config = load_config("configs/data.yaml")
    rounds = ROUND_IDS if args.all_rounds else (args.round_id,)
    outputs = [_run_round(round_id, config) for round_id in rounds]
    _write_table(
        pd.concat([output[0] for output in outputs], ignore_index=True),
        PATHS.results / "tables" / "coverage_summary.csv",
    )
    _write_table(
        pd.concat([output[1] for output in outputs], ignore_index=True),
        PATHS.results / "tables" / "additivity_baseline.csv",
    )
    trajectory = trajectory_table()
    _write_table(trajectory, PATHS.results / "tables" / "trajectory.csv")
    _plot_trajectory(trajectory, PATHS.results / "figures")


if __name__ == "__main__":
    main()
