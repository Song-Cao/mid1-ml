#!/usr/bin/env python3
"""Regenerate canonical MID1 fitness tables and preprocessing QC outputs."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from mid1.filters import (
    TREND_CLASS_ORDER,
    FilterResult,
    apply_filter_cascade,
    noise_filter_fitness_bias,
    noise_filter_trend_composition,
)
from mid1.fitness import (
    CURVE_FUNCTIONS,
    add_variant_annotations,
    calculate_fitness,
    classify_fitness_trend,
    contains_proline_mutation,
    fit_sort_curves,
    merge_raw_variants,
)
from mid1.numbering import REFERENCE_SEQUENCES, reference_sequence
from mid1.provenance import write_preprocessing_manifest
from mid1.schema import CANONICAL_COLUMNS, validate
from mid1.utils import PATHS, load_config

LOGGER = logging.getLogger(__name__)
ROUND_IDS = ("r1", "r2", "r3")
REFERENCE_NAMES = tuple(REFERENCE_SEQUENCES)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--round", choices=ROUND_IDS, dest="round_id")
    selection.add_argument("--all", action="store_true", dest="all_rounds")
    return parser.parse_args()


def _canonicalize(frame: pd.DataFrame, round_id: str) -> pd.DataFrame:
    canonical = frame.copy()
    canonical["round_id"] = round_id
    canonical["nham"] = canonical["nham"].astype("int64")
    canonical["tag_substitutions"] = canonical["tag_substitutions"].astype("int64")
    canonical["mutations"] = canonical["mutations"].astype("string")
    canonical["seq"] = canonical["seq"].astype("string")
    canonical["round_id"] = canonical["round_id"].astype("string")
    for column in ("fitness_sort1", "fitness_sort2", "fitness_sort3", "fitness_average", "fitness_std"):
        canonical[column] = canonical[column].astype("float64")
    canonical = canonical.loc[:, CANONICAL_COLUMNS].reset_index(drop=True)
    validate(canonical)
    return canonical


def _write_table(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(
        destination,
        index=False,
        float_format="%.17g",
        line_terminator="\n",
    )


def _reference_tracking(
    round_id: str, stages: Mapping[str, pd.DataFrame]
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for stage_name, stage in stages.items():
        for reference_name in REFERENCE_NAMES:
            sequence = reference_sequence(reference_name, construct=True, stop=True)
            matches = stage.loc[stage["seq"].eq(sequence)]
            present = not matches.empty
            row: Dict[str, object] = {
                "round": round_id,
                "stage": stage_name,
                "reference_name": reference_name,
                "present": present,
                "fitness_average": np.nan,
                "fitness_std": np.nan,
                "nham": np.nan,
                "tag_substitutions": np.nan,
                "fitness_estimable": False,
            }
            if present:
                match = matches.iloc[0]
                row.update(
                    fitness_average=match["fitness_average"],
                    fitness_std=match["fitness_std"],
                    nham=match["nham"],
                    tag_substitutions=match["tag_substitutions"],
                    fitness_estimable=bool(match["fitness_estimable"]),
                )
            rows.append(row)
    return pd.DataFrame(rows)


def _assert_reference_and_winner(
    final: pd.DataFrame, round_id: str, reference_name: str, winner_name: str
) -> None:
    parent_sequence = reference_sequence(reference_name, construct=True, stop=True)
    parent = final.loc[final["seq"].eq(parent_sequence)]
    if len(parent) != 1:
        raise AssertionError(f"{round_id}: parent {reference_name} missing or duplicated")
    parent_row = parent.iloc[0]
    if not np.isclose(parent_row["fitness_average"], 0.0, atol=1e-12) or int(parent_row["nham"]) != 0:
        raise AssertionError(f"{round_id}: parent fitness or nham violates the contract")

    winner_sequence = reference_sequence(winner_name, construct=True, stop=True)
    winner = final.loc[final["seq"].eq(winner_sequence)]
    if len(winner) != 1:
        raise AssertionError(f"{round_id}: winner {winner_name} missing or duplicated")
    winner_row = winner.iloc[0]
    if round_id in ("r1", "r2"):
        if bool(winner_row["fitness_estimable"]) or not pd.isna(winner_row["fitness_average"]):
            raise AssertionError(f"{round_id}: winner must remain a fitness-free flagged record")
    elif not np.isclose(float(winner_row["fitness_average"]), 8.666, atol=0.0005):
        raise AssertionError("r3: MID1sc13 fitness does not round to 8.666")

    non_estimable = final.loc[~final["fitness_estimable"]]
    if non_estimable[["fitness_average", "fitness_std"]].notna().any().any():
        raise AssertionError(f"{round_id}: non-estimable rows have aggregate fitness")


def _plot_histogram(
    groups: Sequence[Tuple[str, Iterable[float]]],
    *,
    xlabel: str,
    destination: Path,
    title: str = "",
    bins: int = 30,
) -> None:
    figure, axis = plt.subplots(figsize=(6, 4))
    for label, values in groups:
        values_array = np.asarray(list(values), dtype=float)
        values_array = values_array[np.isfinite(values_array)]
        if values_array.size:
            axis.hist(values_array, bins=bins, alpha=0.5, label=label)
    axis.set(xlabel=xlabel, ylabel="Frequency", title=title)
    if groups:
        axis.legend()
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def _write_qc_figures(
    round_id: str,
    merged: pd.DataFrame,
    result: FilterResult,
    figures_root: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    qc_root = figures_root / "qc"
    qc_root.mkdir(parents=True, exist_ok=True)
    analytical = result.stages["full_construct_length"]
    counterfactual_filtered = result.stages["noise_filter"]
    final_analytical = result.stages["final_analytical_dataset"]
    retained_label = (
        "After noise filter"
        if result.noise_filter_applied
        else "Would remain under disabled noise filter"
    )

    _plot_histogram(
        (
            ("Before noise filter", analytical["fitness_average"]),
            (retained_label, counterfactual_filtered["fitness_average"]),
        ),
        xlabel="Fitness average",
        destination=figures_root / f"fitness_average_distribution_{round_id}.png",
    )

    figure, axis = plt.subplots(figsize=(6, 4))
    axis.hist(analytical["fitness_std"], bins=30, alpha=0.7)
    axis.axvline(result.noise_cutoff, color="red", linestyle="--")
    removed = len(analytical) - len(counterfactual_filtered)
    axis.set(xlabel="Fitness standard deviation", ylabel="Frequency")
    status = "applied" if result.noise_filter_applied else "disabled; would remove"
    axis.set_title(f"Cutoff {result.noise_cutoff:.3f}; {status} {removed}")
    figure.tight_layout()
    figure.savefig(figures_root / f"fitness_std_distribution_{round_id}.png", dpi=180)
    plt.close(figure)

    correlation_pairs = ((1, 2), (2, 3), (1, 3))
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, (left, right) in zip(axes, correlation_pairs):
        columns = [f"fitness_sort{left}", f"fitness_sort{right}"]
        pair = merged.loc[:, columns].dropna()
        coefficient = stats.spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])[0]
        axis.scatter(pair.iloc[:, 0], pair.iloc[:, 1], s=5, alpha=0.5)
        axis.set(
            xlabel=f"Sort {left} fitness",
            ylabel=f"Sort {right} fitness",
            title=f"Spearman {coefficient:.3f}",
        )
    figure.tight_layout()
    figure.savefig(qc_root / f"cross_sort_correlations_{round_id}.png", dpi=180)
    plt.close(figure)

    _plot_histogram(
        (("Translated variants", merged["seq"].str.len() - 1),),
        xlabel="Sequence length (excluding stop)",
        destination=qc_root / f"sequence_length_{round_id}.png",
        bins=20,
    )
    all_sorts = result.stages["all_three_sorts_estimable"]
    _plot_histogram(
        (
            ("Early stop", all_sorts.loc[all_sorts["seq"].str.len().ne(100), "fitness_average"]),
            ("Full length", all_sorts.loc[all_sorts["seq"].str.len().eq(100), "fitness_average"]),
        ),
        xlabel="Fitness average",
        destination=qc_root / f"stop_codon_fitness_{round_id}.png",
    )

    proline = analytical["mutations"].map(contains_proline_mutation)
    _plot_histogram(
        (
            ("Introduces proline", analytical.loc[proline, "fitness_average"]),
            ("No introduced proline", analytical.loc[~proline, "fitness_average"]),
        ),
        xlabel="Fitness average",
        destination=qc_root / f"proline_fitness_{round_id}.png",
    )

    tag_mutant = analytical["tag_substitutions"].gt(0)
    _plot_histogram(
        (
            ("Tag mutant", analytical.loc[tag_mutant, "fitness_average"]),
            ("Non-tag variant", analytical.loc[~tag_mutant, "fitness_average"]),
        ),
        xlabel="Fitness average",
        destination=qc_root / f"tag_mutant_fitness_{round_id}.png",
    )
    tag_summary_rows: List[Dict[str, object]] = []
    for label, group in (("tag_mutant", analytical.loc[tag_mutant]), ("non_tag", analytical.loc[~tag_mutant])):
        values = group["fitness_average"]
        tag_summary_rows.append(
            {
                "round": round_id,
                "group": label,
                "n": len(values),
                "mean": values.mean(),
                "median": values.median(),
                "minimum": values.min(),
                "maximum": values.max(),
            }
        )

    trends = final_analytical[["fitness_sort1", "fitness_sort2", "fitness_sort3"]].apply(
        lambda row: classify_fitness_trend(row.to_numpy(dtype=float)), axis=1
    )
    order = ("HML", "HLM", "MHL", "MLH", "LMH", "LHM")
    figure, axis = plt.subplots(figsize=(6, 4))
    counts = trends.value_counts().reindex(order, fill_value=0)
    axis.bar(counts.index, counts.values)
    axis.set(xlabel="Fitness trend", ylabel="Frequency")
    figure.tight_layout()
    figure.savefig(qc_root / f"fitness_trend_{round_id}.png", dpi=180)
    plt.close(figure)

    curve_fits, curve_summary = fit_sort_curves(final_analytical)
    figure, axis = plt.subplots(figsize=(6, 4))
    if not curve_summary.empty:
        errors = curve_summary.set_index("curve").reindex(CURVE_FUNCTIONS)["mean_squared_error"]
        axis.bar(errors.index, np.log(errors.values))
    axis.set(xlabel="Curve type", ylabel="Log mean squared error")
    figure.tight_layout()
    figure.savefig(qc_root / f"curve_fit_performance_{round_id}.png", dpi=180)
    plt.close(figure)

    if not curve_summary.empty:
        best_curve = curve_summary.sort_values("mean_squared_error").iloc[0]["curve"]
        selected = final_analytical.sort_values("fitness_sort3", ascending=False)
        selected = pd.concat([selected.head(10), selected.tail(10)]).drop_duplicates("seq")
        figure, axes = plt.subplots(4, 5, figsize=(14, 10), squeeze=False)
        x_values = np.array([0.0, 1.0, 2.0])
        x_line = np.arange(-1.0, 3.0, 0.2)
        for axis, (row_index, row) in zip(axes.flat, selected.iterrows()):
            fit = curve_fits.loc[
                curve_fits["row_index"].eq(row_index) & curve_fits["curve"].eq(best_curve)
            ]
            y_values = row[["fitness_sort1", "fitness_sort2", "fitness_sort3"]].to_numpy(float)
            axis.scatter(x_values, y_values, s=12)
            if not fit.empty and fit[["parameter_a", "parameter_b"]].notna().all(axis=None):
                parameters = fit.iloc[0][["parameter_a", "parameter_b"]].to_numpy(float)
                axis.plot(x_line, CURVE_FUNCTIONS[best_curve](x_line, *parameters), "r--")
            axis.set_xticks((0, 1, 2))
        for axis in axes.flat[len(selected) :]:
            axis.set_visible(False)
        figure.suptitle(f"{best_curve} fits: top and bottom sort-3 variants")
        figure.tight_layout()
        figure.savefig(qc_root / f"curve_fits_top_bottom_{round_id}.png", dpi=180)
        plt.close(figure)

    curve_summary.insert(0, "round", round_id)
    tag_summary = pd.DataFrame(tag_summary_rows)
    tag_numeric = ["mean", "median", "minimum", "maximum"]
    tag_summary[tag_numeric] = tag_summary[tag_numeric].round(12)
    if not curve_summary.empty:
        curve_summary["mean_squared_error"] = curve_summary[
            "mean_squared_error"
        ].round(12)
    return tag_summary, curve_summary


def _plot_noise_trend_composition(composition: pd.DataFrame, destination: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    available_rounds = tuple(composition["round"].drop_duplicates())
    for axis, round_id in zip(axes, available_rounds):
        round_table = composition.loc[composition["round"].eq(round_id)]
        bottom = np.zeros(2)
        for trend_class in TREND_CLASS_ORDER:
            values = (
                round_table.loc[round_table["trend_class"].eq(trend_class)]
                .set_index("filter_group")
                .reindex(("retained", "removed"))["proportion"]
                .to_numpy(float)
            )
            axis.bar(("Retained", "Removed"), values, bottom=bottom, label=trend_class)
            bottom += values
        p_value = float(round_table["non_monotone_p_value"].iloc[0])
        axis.set(title=f"{round_id}; non-monotone p={p_value:.3g}", ylabel="Proportion")
    for axis in axes[len(available_rounds) :]:
        axis.set_visible(False)
    axes[0].legend(title="Trend", fontsize=8)
    figure.suptitle("Fitness-trend composition at the noise-filter threshold")
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def _process_round(
    round_id: str, config: Mapping[str, object]
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    Dict[str, object],
]:
    rounds = config["rounds"]
    round_config = rounds[round_id]
    filters = config["filters"]
    noise_filter = config["noise_filter"]
    preprocessing = config["preprocessing"]
    raw_path = PATHS.raw / round_config["raw_summary"]
    LOGGER.info("%s: streaming %s", round_id, raw_path.name)
    merge_result = merge_raw_variants(raw_path, chunk_size=int(preprocessing["chunk_size"]))
    LOGGER.info(
        "%s read prefilter: %d raw rows -> %d translated AA variants",
        round_id,
        merge_result.raw_rows,
        len(merge_result.variants),
    )
    merged = add_variant_annotations(merge_result.variants, round_config["reference"])
    merged = calculate_fitness(
        merged,
        round_config["reference"],
        minimum_input_count=int(filters["minimum_input_count"]),
        minimum_sort_count=int(filters["minimum_sort_count"]),
    )
    result = apply_filter_cascade(
        merged,
        round_id=round_id,
        raw_rows=merge_result.raw_rows,
        full_construct_length=int(filters["full_construct_length"]),
        noise_iqr_coefficient=float(filters["noise_iqr_coefficient"]),
        apply_noise_filter=bool(noise_filter["apply"]),
    )
    unfiltered = _canonicalize(result.unfiltered, round_id)
    final = _canonicalize(result.filtered, round_id)
    _assert_reference_and_winner(
        final, round_id, round_config["reference"], round_config["winner"]
    )
    expected_tag_counts = {"r1": 11, "r2": 29, "r3": 79}
    observed_tag_count = int(
        result.stages["full_construct_length"]["tag_substitutions"].gt(0).sum()
    )
    if observed_tag_count != expected_tag_counts[round_id]:
        raise AssertionError(
            f"{round_id}: expected {expected_tag_counts[round_id]} tag mutants, "
            f"found {observed_tag_count}"
        )
    _write_table(unfiltered, PATHS.processed / f"variant_data_unfiltered_{round_id}.csv")
    _write_table(final, PATHS.processed / f"variant_data_{round_id}.csv")
    tag_summary, curve_summary = _write_qc_figures(
        round_id, merged, result, PATHS.results / "figures"
    )
    trend_composition = noise_filter_trend_composition(
        result.stages["full_construct_length"],
        round_id=round_id,
        noise_cutoff=result.noise_cutoff,
    )
    fitness_bias = noise_filter_fitness_bias(
        result.stages["full_construct_length"],
        round_id=round_id,
        noise_cutoff=result.noise_cutoff,
    )
    if not result.noise_filter_applied:
        expected_estimable = {"r1": 460, "r2": 799, "r3": 3255}[round_id]
        observed_estimable = int(final["fitness_estimable"].sum())
        if observed_estimable != expected_estimable:
            raise AssertionError(
                f"{round_id}: expected {expected_estimable} estimable variants, "
                f"found {observed_estimable}"
            )
    return (
        result.funnel,
        _reference_tracking(round_id, result.stages),
        tag_summary,
        curve_summary,
        trend_composition,
        fitness_bias,
        {"round_id": round_id, "path": raw_path, "row_count": merge_result.raw_rows},
    )


def main() -> None:
    """Run the selected round(s), validate outputs and write combined QC tables."""

    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config("configs/data.yaml")
    selected_rounds = ROUND_IDS if args.all_rounds else (args.round_id,)
    outputs = [_process_round(round_id, config) for round_id in selected_rounds]
    tables_root = PATHS.results / "tables"
    _write_table(pd.concat([output[0] for output in outputs], ignore_index=True), tables_root / "filter_funnel.csv")
    _write_table(
        pd.concat([output[1] for output in outputs], ignore_index=True),
        tables_root / "reference_and_winner_tracking.csv",
    )
    _write_table(
        pd.concat([output[2] for output in outputs], ignore_index=True),
        tables_root / "tag_mutant_fitness_summary.csv",
    )
    _write_table(
        pd.concat([output[3] for output in outputs], ignore_index=True),
        tables_root / "curve_fit_summary.csv",
    )
    trend_composition = pd.concat([output[4] for output in outputs], ignore_index=True)
    _write_table(
        trend_composition,
        tables_root / "noise_filter_trend_composition.csv",
    )
    _plot_noise_trend_composition(
        trend_composition,
        PATHS.results / "figures" / "noise_filter_trend_composition.png",
    )
    _write_table(
        pd.concat([output[5] for output in outputs], ignore_index=True),
        tables_root / "noise_filter_fitness_bias.csv",
    )
    write_preprocessing_manifest(
        [output[6] for output in outputs],
        config=config,
        destination=PATHS.processed / "manifest.json",
    )


if __name__ == "__main__":
    main()
