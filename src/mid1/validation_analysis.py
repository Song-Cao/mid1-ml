"""Variant-level analyses for in-silico validation of MID1 suggestions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

from mid1.evaluation import bootstrap_variant_metrics
from mid1.numbering import format_mutations, mutation_difference, reference_sequence
from mid1.utils import PATHS


def stratified_spearman(
    predictions: pd.DataFrame, *, iterations: int, confidence_level: float, seed: int,
) -> pd.DataFrame:
    """Report variant-bootstrap Spearman by arm and mature mutation count."""
    rows: list[dict[str, object]] = []
    for (arm, nham), group in predictions.groupby(["arm", "nham"], sort=True):
        if "is_parent" in group:
            group = group.loc[~group["is_parent"].astype(bool)]
        measured = group.dropna(subset=["fitness_average", "prediction"])
        if len(measured) < 3:
            continue
        interval = (
            bootstrap_variant_metrics(
                measured["fitness_average"],
                measured["prediction"],
                iterations=iterations,
                confidence_level=confidence_level,
                seed=seed + int(nham),
                top_k=(),
            )
            .set_index("metric")
            .loc["spearman"]
        )
        rows.append(
            {
                "arm": arm,
                "nham": int(nham),
                "n_variants": len(measured),
                "spearman": interval["estimate"],
                "spearman_ci_low": interval["ci_low"],
                "spearman_ci_high": interval["ci_high"],
                "bootstrap_unit": "variant",
                "bootstrap_iterations": iterations,
            }
        )
    return pd.DataFrame(rows)


def epistasis_capture(
    predictions: pd.DataFrame,
    additive: pd.DataFrame,
    arms: Iterable[str],
    *,
    iterations: int,
    confidence_level: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Correlate residuals from the additive null with variant-bootstrap intervals."""
    additive_values = additive[["seq", "expected_additive_fitness"]].drop_duplicates(
        "seq"
    )
    details = (
        predictions[predictions["arm"].isin(arms)]
        .drop(columns="expected_additive_fitness", errors="ignore")
        .merge(additive_values, on="seq")
    )
    details = (
        details.loc[details["nham"].ge(2)]
        .dropna(subset=["fitness_average", "prediction", "expected_additive_fitness"])
        .copy()
    )
    details["observed_epistasis"] = (
        details["fitness_average"] - details["expected_additive_fitness"]
    )
    details["predicted_epistasis"] = (
        details["prediction"] - details["expected_additive_fitness"]
    )
    summary = []
    for arm_index, (arm, group) in enumerate(details.groupby("arm", sort=True)):
        interval = (
            bootstrap_variant_metrics(
                group["observed_epistasis"],
                group["predicted_epistasis"],
                iterations=iterations,
                confidence_level=confidence_level,
                seed=seed + arm_index,
                top_k=(),
            )
            .set_index("metric")
            .loc["spearman"]
        )
        summary.append(
            {
                "arm": arm,
                "n_variants": len(group),
                "improvement_over_measured_single_additivity_spearman": interval["estimate"],
                "improvement_over_measured_single_additivity_spearman_ci_low": interval["ci_low"],
                "improvement_over_measured_single_additivity_spearman_ci_high": interval["ci_high"],
                "bootstrap_unit": "variant",
                "bootstrap_iterations": iterations,
            }
        )
    return pd.DataFrame(summary), details


def suggestion_jaccard(
    rankings: Mapping[tuple[str, int], Iterable[str]], top_n: Iterable[int]
) -> pd.DataFrame:
    """Compute pairwise Jaccard stability of top-N sets across folds or seeds."""
    rows = []
    by_arm: dict[str, list[tuple[int, list[str]]]] = {}
    for (arm, replicate), ordered in rankings.items():
        by_arm.setdefault(arm, []).append((replicate, list(ordered)))
    for arm, replicate_rankings in by_arm.items():
        for requested in top_n:
            overlaps = []
            for first in range(len(replicate_rankings)):
                for second in range(first + 1, len(replicate_rankings)):
                    left = set(replicate_rankings[first][1][:requested])
                    right = set(replicate_rankings[second][1][:requested])
                    overlaps.append(len(left & right) / len(left | right))
            rows.append(
                {
                    "arm": arm,
                    "top_n": int(requested),
                    "replicate_pairs": len(overlaps),
                    "mean_jaccard": float(np.mean(overlaps)),
                    "min_jaccard": float(np.min(overlaps)),
                    "max_jaccard": float(np.max(overlaps)),
                }
            )
    return pd.DataFrame(rows)


def winner_recovery(
    round_predictions: pd.DataFrame, records: pd.DataFrame
) -> pd.DataFrame:
    """Rank campaign winners from stored round-extrapolation predictions."""
    rows: list[dict[str, object]] = []
    specifications = {
        "r2": ("MID1sc11", "MID1sc12", "r1"),
        "r3": ("MID1sc12", "MID1sc13", "r1+r2"),
    }
    for target_round, (parent, winner, training_rounds) in specifications.items():
        winner_sequence = reference_sequence(winner, construct=True, stop=True)
        for arm, candidates in round_predictions.loc[
            round_predictions["target_round"].eq(target_round)
        ].groupby("arm", sort=True):
            winner_prediction = float(
                candidates.loc[
                    candidates["seq"].eq(winner_sequence), "prediction"
                ].iloc[0]
            )
            rows.append(
                {
                    "arm": arm,
                    "training_rounds": training_rounds,
                    "target_round": target_round,
                    "winner": winner,
                    "n_candidates": len(candidates),
                    "n_candidates_scored": len(candidates),
                    "winner_prediction": winner_prediction,
                    "winner_percentile": 100.0
                    * float((candidates["prediction"] <= winner_prediction).mean()),
                    "status": "ranked over every target-round candidate",
                }
            )
        rows.append(
            _additive_winner_recovery(
                records.loc[records["round_id"].eq(target_round)].copy(),
                target_round=target_round,
                parent=parent,
                winner=winner,
                training_rounds=training_rounds,
            )
        )
    return pd.DataFrame(rows)


def _additive_winner_recovery(
    candidates: pd.DataFrame,
    *,
    target_round: str,
    parent: str,
    winner: str,
    training_rounds: str,
) -> dict[str, object]:
    """Rank a winner with the additive lookup, or record a missing constituent."""
    analytical = candidates.loc[candidates["tag_substitutions"].eq(0)].copy()
    singles = analytical.loc[analytical["nham"].eq(1)]
    single_lookup = singles.set_index("mutations")["fitness_average"].to_dict()
    winner_mutations = format_mutations(mutation_difference(parent, winner)).split(",")
    missing = [
        mutation for mutation in winner_mutations if mutation not in single_lookup
    ]
    if missing:
        return {
            "arm": "baseline_additive_null",
            "training_rounds": training_rounds,
            "target_round": target_round,
            "winner": winner,
            "n_candidates": len(candidates),
            "n_candidates_scored": 0,
            "winner_prediction": np.nan,
            "winner_percentile": np.nan,
            "status": f"not estimable; missing constituent singles: {','.join(missing)}",
        }
    winner_prediction = float(
        sum(single_lookup[mutation] for mutation in winner_mutations)
    )
    additive = pd.read_csv(
        PATHS.results / "tables" / f"epistasis_variants_{target_round}.csv"
    )[["seq", "expected_additive_fitness"]]
    scores = analytical[["seq", "nham", "fitness_average"]].merge(
        additive, on="seq", how="left"
    )
    scores["prediction"] = scores["expected_additive_fitness"]
    scores.loc[scores["nham"].eq(1), "prediction"] = scores.loc[
        scores["nham"].eq(1), "fitness_average"
    ]
    scores.loc[scores["nham"].eq(0), "prediction"] = 0.0
    scored = scores["prediction"].dropna()
    return {
        "arm": "baseline_additive_null",
        "training_rounds": training_rounds,
        "target_round": target_round,
        "winner": winner,
        "n_candidates": len(candidates),
        "n_candidates_scored": len(scored),
        "winner_prediction": winner_prediction,
        "winner_percentile": 100.0 * float((scored <= winner_prediction).mean()),
        "status": "ranked among candidates with complete constituent-single coverage",
    }
