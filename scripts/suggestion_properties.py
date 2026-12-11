#!/usr/bin/env python3
"""Reconstruct MID1sc13 suggestions and analyse their biophysical properties."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from mid1.features.language_model import load_esm2
from mid1.features.structure import LigandMPNNScorer
from mid1.numbering import reference_sequence
from mid1.suggestion_properties import (
    activity_property_correlations,
    attach_simple_properties,
    deterministic_matched_controls,
    dms_position_properties,
    load_candidate_spaces,
    load_suggested_variants,
    parse_mutation_set,
    property_contrasts,
    rank_property_correlations,
    reconstruct_multi_selection_rule,
    reconstruct_single_selection_rule,
    resolve_suggestion_inputs,
    score_esm2_pll,
    score_inverse_folding,
    selection_group_tests,
    structure_position_properties,
)
from mid1.utils import load_config


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/suggestion_properties.yaml")
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-model-scores", action="store_true")
    parser.add_argument("--reuse-model-scores", action="store_true")
    return parser.parse_args()


def _write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _panel_axes(properties: list[str]):
    columns = 4
    rows = int(np.ceil(len(properties) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(15, 3.4 * rows), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for axis in axes[len(properties) :]:
        axis.set_visible(False)
    return figure, axes


def _plot_distributions(frame: pd.DataFrame, properties: list[str], path: Path) -> None:
    selected = frame["actually_suggested"].astype(bool)
    figure, axes = _panel_axes(properties)
    for axis, property_name in zip(axes, properties):
        values = frame[property_name].dropna()
        axis.hist(values, bins=30, color="#d8dde6", edgecolor="white")
        chosen = frame.loc[selected, property_name].dropna()
        axis.scatter(chosen, np.zeros(len(chosen)), marker="|", s=80, color="#b2182b")
        axis.set_title(property_name.replace("_", " "))
        axis.set_yticks([])
    figure.suptitle("Single-mutant candidate space; selected variants overlaid in red")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_forest(contrasts: pd.DataFrame, path: Path) -> None:
    frame = contrasts.loc[
        (contrasts["variant_type"] == "single")
        & (contrasts["contrast"] == "mutability_matched")
    ].copy()
    frame = frame.iloc[::-1]
    y = np.arange(len(frame))
    figure, axis = plt.subplots(figsize=(9, 7), constrained_layout=True)
    axis.errorbar(
        frame["cliffs_delta"], y,
        xerr=np.vstack([
            frame["cliffs_delta"] - frame["cliffs_delta_ci_low"],
            frame["cliffs_delta_ci_high"] - frame["cliffs_delta"],
        ]),
        fmt="o", color="#2166ac", capsize=3,
    )
    significant = frame["pvalue_bh"].lt(0.05)
    axis.scatter(frame.loc[significant, "cliffs_delta"], y[significant], color="#b2182b", zorder=3)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_yticks(y, frame["property"].str.replace("_", " "))
    axis.set_xlabel("Cliff's delta (suggested minus matched control), 95% bootstrap CI")
    axis.set_title("Single-mutant suggestions versus mutability-matched controls")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_groups(
    suggested: pd.DataFrame, properties: list[str], variant_type: str, path: Path
) -> None:
    suggested = suggested.loc[suggested["variant_type"].eq(variant_type)]
    figure, axes = _panel_axes(properties)
    groups = ["consensus", "ridge_only", "ct_only"]
    colors = ["#4d4d4d", "#2166ac", "#b2182b"]
    for axis, property_name in zip(axes, properties):
        for x, (group, color) in enumerate(zip(groups, colors)):
            values = suggested.loc[suggested["selection_group"] == group, property_name].dropna()
            axis.scatter(np.full(len(values), x), values, alpha=0.7, color=color, s=18)
        axis.set_xticks(range(3), ["consensus", "ridge", "CT"], rotation=25)
        axis.set_title(property_name.replace("_", " "))
    figure.suptitle(f"{variant_type.title()} suggestions by selection group")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _activity_table(paths: dict[str, Path], suggested: pd.DataFrame) -> pd.DataFrame:
    rates = pd.read_excel(paths["preliminary_rates"], sheet_name="rates")
    rate_column = "normalized rate concentration normalized"
    exclude = {"PBS_18Oct", "WT_monoclonal_AKTA"}
    rates = rates.loc[~rates["Sample"].isin(exclude)].copy()
    rates["mutation_set"] = rates["Sample"].replace({"WT_polyclonal": ""}).str.replace(
        "+", ",", regex=False
    )
    summary = rates.groupby("mutation_set")[rate_column].agg(
        preliminary_polyclonal_rate_mean="mean",
        preliminary_polyclonal_rate_std="std",
        replicate_n="count",
    ).reset_index()
    properties = suggested.drop_duplicates("mutation_set")
    merged = summary.merge(properties, on="mutation_set", how="left", validate="one_to_one")
    if len(merged) != 24 or merged.loc[merged["mutation_set"] != "", "sequence"].isna().any():
        raise AssertionError("first-plate rates must resolve 23 suggestions plus MID1sc13")
    reference = merged["mutation_set"].eq("")
    for column in (
        "pll_esm2", "if_loglik", "thermompnn_ddg", "delta_hydrophobicity", "delta_net_charge",
        "delta_sidechain_volume", "delta_helix_propensity",
    ):
        merged.loc[reference, column] = 0.0
    merged.loc[reference, "selection_group"] = "reference"
    merged["measurement"] = "preliminary polyclonal lysate rate"
    merged["d1s_absent"] = True
    return merged


def _plot_activity(
    activity: pd.DataFrame, properties: list[str], variant_type: str, path: Path
) -> None:
    activity = activity.loc[
        activity["variant_type"].eq(variant_type) | activity["mutation_set"].eq("")
    ]
    figure, axes = _panel_axes(properties)
    for axis, property_name in zip(axes, properties):
        data = activity[[property_name, "preliminary_polyclonal_rate_mean", "mutation_set"]].dropna()
        axis.scatter(data[property_name], data["preliminary_polyclonal_rate_mean"], s=24, alpha=0.75)
        reference = data["mutation_set"].eq("")
        axis.scatter(
            data.loc[reference, property_name],
            data.loc[reference, "preliminary_polyclonal_rate_mean"],
            marker="*", s=100, color="#b2182b",
        )
        axis.set_xlabel(property_name.replace("_", " "))
        axis.set_ylabel("preliminary polyclonal rate")
    figure.suptitle(
        f"{variant_type.title()}s, first plate only; preliminary polyclonal lysate (D1S absent)"
    )
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _attach_thermompnn(frame: pd.DataFrame, ssm_path: str | Path) -> pd.DataFrame:
    ssm = pd.read_csv(ssm_path)
    ssm["mature_position"] = ssm["position"].astype(int) + 1
    if len(ssm) != 1880 or ssm[["mature_position", "mutation"]].duplicated().any():
        raise AssertionError("ThermoMPNN SSM must contain 94 x 20 unique substitutions")
    lookup = ssm.set_index(["mature_position", "mutation"])["ddG_pred"]
    parent = reference_sequence("MID1sc13")
    output = frame.copy()
    output["thermompnn_ddg"] = np.nan
    singles = output["mutation_set"].str.count(",").eq(0)
    for row_index in output.index[singles]:
        mutation = parse_mutation_set(output.at[row_index, "mutation_set"])[0]
        parsed = re.fullmatch(r"([A-Z])(\d+)([A-Z])", mutation)
        position = int(parsed.group(2))
        if position == 95:
            continue
        destination = parsed.group(3)
        output.at[row_index, "thermompnn_ddg"] = (
            lookup.loc[(position, destination)] - lookup.loc[(position, parent[position - 1])]
        )
    missing_modeled = singles & ~output["mutation_set"].str.contains(r"[A-Z]95[A-Z]") & output["thermompnn_ddg"].isna()
    if missing_modeled.any():
        raise AssertionError("ThermoMPNN failed to resolve a modeled single substitution")
    if output.loc[output["mutation_set"].str.contains(r"[A-Z]95[A-Z]"), "thermompnn_ddg"].notna().any():
        raise AssertionError("ThermoMPNN must leave unmodeled position 95 as NaN")
    return output


def _plot_rank_correlations(
    correlations: pd.DataFrame, variant_type: str, path: Path
) -> None:
    correlations = correlations.loc[correlations["variant_type"].eq(variant_type)]
    properties = correlations["property"].drop_duplicates().tolist()[::-1]
    figure, axis = plt.subplots(figsize=(9, 7), constrained_layout=True)
    for offset, (model, color) in enumerate((("ridge", "#2166ac"), ("contrastive", "#b2182b"))):
        data = correlations.set_index(["model", "property"]).loc[model].loc[properties]
        y = np.arange(len(properties)) + (offset - 0.5) * 0.18
        axis.errorbar(
            data["spearman_rank_vs_property"], y,
            xerr=np.vstack([
                data["spearman_rank_vs_property"] - data["spearman_ci_low"],
                data["spearman_ci_high"] - data["spearman_rank_vs_property"],
            ]), fmt="o", color=color, capsize=2, label=model,
        )
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_yticks(np.arange(len(properties)), [value.replace("_", " ") for value in properties])
    axis.set_xlabel("Spearman(model rank, property), 95% bootstrap CI")
    axis.legend()
    axis.set_title(f"Model ranking associations across the shared {variant_type} space")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = _arguments()
    config = load_config(args.config)
    paths = resolve_suggestion_inputs(args.paths)
    table_root = Path("results/tables/suggestions")
    figure_root = Path("results/figures/suggestions")

    singles, multi_union, parent_rows = load_candidate_spaces(paths)
    suggested = load_suggested_variants(paths, singles, multi_union)
    dms = dms_position_properties("data/processed/variant_data_r3.csv")
    structure = structure_position_properties(
        "data/structures/5OD1_chainA_ligandmpnn.pdb", "data/structures/5OD1.cif"
    )
    positions = dms.merge(structure, on="position", validate="one_to_one")
    multi_intersection = multi_union.loc[
        multi_union["candidate_space"].eq("ridge_ct_intersection")
    ].copy()
    singles = attach_simple_properties(singles, positions)
    multi_intersection = attach_simple_properties(multi_intersection, positions)
    suggested = attach_simple_properties(suggested, positions)
    thermompnn_path = config["tier2"]["thermompnn_ssm"]
    singles = _attach_thermompnn(singles, thermompnn_path)
    multi_intersection = _attach_thermompnn(multi_intersection, thermompnn_path)
    suggested = _attach_thermompnn(suggested, thermompnn_path)

    if args.reuse_model_scores:
        score_columns = [
            "sequence", "mutation_set", "pll_esm2", "if_loglik", "if_unmodeled_mutations"
        ]
        singles = singles.merge(
            pd.read_csv(table_root / "single_candidate_properties.csv")[score_columns],
            on=["sequence", "mutation_set"], validate="one_to_one",
        )
        multi_intersection = multi_intersection.merge(
            pd.read_csv(table_root / "multi_candidate_intersection_properties.csv")[score_columns],
            on=["sequence", "mutation_set"], validate="one_to_one",
        )
        suggested = suggested.merge(
            pd.read_csv(table_root / "suggested_variant_properties.csv")[score_columns],
            on=["sequence", "mutation_set"], validate="one_to_one",
        )
        for frame in (singles, multi_intersection, suggested):
            frame.loc[frame["if_unmodeled_mutations"].gt(0), "if_loglik"] = np.nan
    elif not args.skip_model_scores:
        scoring = config["model_scoring"]
        score_targets = pd.concat(
            [
                singles[["sequence", "mutation_set"]],
                multi_intersection[["sequence", "mutation_set"]],
                suggested[["sequence", "mutation_set"]],
            ],
            ignore_index=True,
        ).drop_duplicates(["sequence", "mutation_set"])
        esm2 = load_esm2(scoring["esm2_checkpoint"], device=args.device)
        score_targets = score_esm2_pll(
            score_targets, esm2, batch_size=scoring["pll_batch_size"]
        )
        del esm2
        if args.device == "cuda":
            torch.cuda.empty_cache()
        inverse_folding = LigandMPNNScorer(
            scoring["ligandmpnn_repository"],
            "data/structures/5OD1_chainA_ligandmpnn.pdb",
            scoring["ligandmpnn_checkpoint"],
            model_type="ligand_mpnn", use_atom_context=True,
            batch_size=scoring["ligandmpnn_batch_size"], cutoff_angstrom=8.0,
            device=args.device,
        )
        score_targets = score_inverse_folding(score_targets, inverse_folding)
        score_columns = [
            "sequence", "mutation_set", "pll_esm2", "if_loglik", "if_unmodeled_mutations"
        ]
        singles = singles.merge(
            score_targets[score_columns], on=["sequence", "mutation_set"], validate="one_to_one"
        )
        multi_intersection = multi_intersection.merge(
            score_targets[score_columns], on=["sequence", "mutation_set"], validate="one_to_one"
        )
        suggested = suggested.merge(
            score_targets[score_columns], on=["sequence", "mutation_set"], validate="one_to_one"
        )
    else:
        for frame in (singles, multi_intersection, suggested):
            frame["pll_esm2"] = np.nan
            frame["if_loglik"] = np.nan
            frame["if_unmodeled_mutations"] = frame["mutation_set"].str.count(r"[A-Z]95[A-Z]")

    for frame in (singles, multi_intersection, suggested):
        missing_structure = frame["unmodeled_structure_mutations"].gt(0)
        structure_columns = [
            "mean_rsa", "min_distance_zn", "min_distance_ts", "fraction_helix", "if_loglik",
            "thermompnn_ddg",
        ]
        if frame.loc[missing_structure, structure_columns].notna().any().any():
            raise AssertionError("position-95 structure-derived properties must be NaN, never zero")

    properties = list(config["property_panel"])
    single_rule, single_rule_summary = reconstruct_single_selection_rule(
        singles, suggested, positions, rank_cutoff=int(config["rank_cutoff"])
    )
    multi_rule, multi_rule_summary = reconstruct_multi_selection_rule(
        multi_union, suggested, positions, rank_cutoff=int(config["rank_cutoff"])
    )
    rule = pd.concat(
        [single_rule.assign(variant_type="single"), multi_rule.assign(variant_type="multi")],
        ignore_index=True, sort=False,
    )
    rule_summaries = pd.DataFrame(
        [
            {"variant_type": "single", **single_rule_summary},
            {"variant_type": "multi", **multi_rule_summary},
            {
                "variant_type": "overall",
                "actual_n": single_rule_summary["actual_n"] + multi_rule_summary["actual_n"],
                "rule_n": single_rule_summary["rule_n"] + multi_rule_summary["rule_n"],
                "true_positive_n": (
                    single_rule_summary["true_positive_n"] + multi_rule_summary["true_positive_n"]
                ),
                "recall": (
                    single_rule_summary["true_positive_n"] + multi_rule_summary["true_positive_n"]
                ) / 48,
                "precision": (
                    single_rule_summary["true_positive_n"] + multi_rule_summary["true_positive_n"]
                ) / (single_rule_summary["rule_n"] + multi_rule_summary["rule_n"]),
                "unexplained": single_rule_summary["unexplained"] + multi_rule_summary["unexplained"],
                "extra": single_rule_summary["extra"] + multi_rule_summary["extra"],
            },
        ]
    )
    matched = deterministic_matched_controls(singles, suggested, seed=int(config["seed"]))
    contrasts = property_contrasts(
        suggested, {"single": singles, "multi": multi_intersection}, matched,
        properties, iterations=int(config["bootstrap_iterations"]), seed=int(config["seed"]),
    )
    group_tests = selection_group_tests(suggested, properties)
    correlations = pd.concat(
        [
            rank_property_correlations(
                frame, properties, iterations=int(config["bootstrap_iterations"]),
                seed=int(config["seed"]),
            ).assign(variant_type=variant_type)
            for variant_type, frame in (("single", singles), ("multi", multi_intersection))
        ],
        ignore_index=True,
    )
    activity = _activity_table(paths, suggested)
    activity_correlations = activity_property_correlations(
        activity, properties, iterations=int(config["bootstrap_iterations"]),
        seed=int(config["seed"]),
    )

    singles["actually_suggested"] = singles["sequence"].isin(suggested["sequence"])
    _write(parent_rows, table_root / "explicit_parent_rows.csv")
    _write(positions, table_root / "position_properties.csv")
    _write(singles, table_root / "single_candidate_properties.csv")
    _write(multi_intersection, table_root / "multi_candidate_intersection_properties.csv")
    _write(suggested, table_root / "suggested_variant_properties.csv")
    _write(matched, table_root / "mutability_matched_controls.csv")
    _write(rule, table_root / "selection_rule_reconstruction.csv")
    _write(rule_summaries, table_root / "selection_rule_summary.csv")
    _write(contrasts, table_root / "property_contrasts.csv")
    _write(group_tests, table_root / "selection_group_tests.csv")
    _write(correlations, table_root / "model_rank_property_correlations.csv")
    _write(activity, table_root / "preliminary_polyclonal_activity.csv")
    _write(activity_correlations, table_root / "preliminary_activity_correlations.csv")
    manifest_rows = [
        ("single_candidate_rows", len(singles)),
        ("ridge_tag_candidates_dropped", 76),
        ("multi_intersection_rows", len(multi_intersection)),
        ("suggested_rows", len(suggested)),
        ("position_95_structure_gap", True),
        ("property_panel", ",".join(properties)),
        ("model_scores_skipped", bool(args.skip_model_scores)),
    ]
    manifest_rows.extend(
        (
            f"selection_group_{variant_type}_{selection_group}",
            int(count),
        )
        for (variant_type, selection_group), count in suggested.groupby(
            ["variant_type", "selection_group"]
        ).size().items()
    )
    _write(pd.DataFrame(manifest_rows, columns=["field", "value"]), table_root / "analysis_manifest.csv")

    _plot_distributions(singles, properties, figure_root / "A_single_property_distributions.png")
    _plot_forest(contrasts, figure_root / "B_matched_control_forest.png")
    _plot_groups(suggested, properties, "single", figure_root / "C1_single_selection_groups.png")
    _plot_groups(suggested, properties, "multi", figure_root / "C2_multi_selection_groups.png")
    _plot_activity(activity, properties, "single", figure_root / "D1_single_preliminary_activity.png")
    _plot_activity(activity, properties, "multi", figure_root / "D2_multi_preliminary_activity.png")
    _plot_rank_correlations(
        correlations, "single", figure_root / "E1_single_model_rank_properties.png"
    )
    _plot_rank_correlations(
        correlations, "multi", figure_root / "E2_multi_model_rank_properties.png"
    )


if __name__ == "__main__":
    main()
