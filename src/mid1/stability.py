"""Suggestion-set stability for selected ridge models on a common r3 universe."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mid1.datasets import fold_rows, random_kfold_membership
from mid1.features.artifacts import load_feature
from mid1.features.pipeline import load_feature_records
from mid1.models.baselines import fit_ridge
from mid1.ridge_extrapolation import RIDGE_FEATURES
from mid1.utils import (
    PATHS,
    build_run_manifest,
    load_config,
    seed_everything,
    write_run_manifest,
)
from mid1.validation_analysis import suggestion_jaccard


def run_suggestion_stability(
    selected_models_path: str | Path,
    config_path: str | Path,
    feature_root: str | Path,
    output_root: str | Path,
) -> Path:
    """Persist all-candidate fold and seed predictions plus top-N overlaps."""
    started = time.perf_counter()
    config = load_config(config_path)
    seed = int(config["seed"])
    seed_everything(seed)
    selected = pd.read_csv(selected_models_path)["selected_arm"].tolist()
    unsupported = set(selected) - set(RIDGE_FEATURES)
    if unsupported:
        raise ValueError(
            f"stability runner lacks selected non-ridge arms: {sorted(unsupported)}"
        )
    records = load_feature_records(PATHS.processed)
    r3 = records.loc[records["round_id"].eq("r3")].reset_index(drop=True)
    targets = r3["fitness_average"].to_numpy(dtype=float)
    parent_row = int(np.flatnonzero(r3["seq"].eq(r3["parent_seq"]))[0])
    default_membership = pd.read_csv(
        PATHS.results / "tables" / "benchmark_split_membership.csv"
    )
    default_membership = default_membership.loc[
        default_membership["round_id"].eq("r3")
    ].reset_index(drop=True)
    default_membership["variant_row"] = np.arange(len(r3), dtype=np.int64)
    stability_seeds = [int(value) for value in config["stability_seeds"]]
    top_n = [int(value) for value in config["stability_top_n"]]
    raw_frames = []
    ranking_map: dict[tuple[str, int], list[str]] = {}
    observed_rows = []
    observed_order = r3.sort_values("fitness_average", ascending=False)["seq"].tolist()
    for arm in selected:
        features = load_feature(
            Path(feature_root) / RIDGE_FEATURES[arm], r3["seq"]
        ).reshape(len(r3), -1)
        fold_predictions = _fit_all_fold_predictions(
            features, targets, default_membership, parent_row, config, seed
        )
        for fold, values in enumerate(fold_predictions):
            ranking = (
                r3.assign(prediction=values)
                .sort_values("prediction", ascending=False)["seq"]
                .tolist()
            )
            key = (f"{arm}:fold", fold)
            ranking_map[key] = ranking
            raw_frames.append(_raw_prediction_frame(r3, values, arm, "fold", fold))
            _, test_rows = fold_rows(default_membership, fold)
            heldout = r3.iloc[test_rows].assign(prediction=values[test_rows])
            heldout_prediction_order = heldout.sort_values(
                "prediction", ascending=False
            )["seq"].tolist()
            heldout_observed_order = heldout.sort_values(
                "fitness_average", ascending=False
            )["seq"].tolist()
            observed_rows.extend(
                _observed_overlap(
                    arm,
                    "fold",
                    fold,
                    heldout_prediction_order,
                    heldout_observed_order,
                    top_n,
                )
            )
        for replicate, replicate_seed in enumerate(stability_seeds):
            membership = random_kfold_membership(
                r3[["seq", "parent", "parent_seq", "round_id"]],
                n_folds=int(config["n_folds"]),
                seed=replicate_seed,
            )
            seed_fold_predictions = _fit_all_fold_predictions(
                features, targets, membership, parent_row, config, replicate_seed
            )
            predictions = seed_fold_predictions.mean(axis=0)
            ranking = (
                r3.assign(prediction=predictions)
                .sort_values("prediction", ascending=False)["seq"]
                .tolist()
            )
            key = (f"{arm}:seed", replicate)
            ranking_map[key] = ranking
            raw_frames.append(
                _raw_prediction_frame(r3, predictions, arm, "seed", replicate_seed)
            )
            oof = np.empty(len(r3), dtype=float)
            for fold, fold_values in enumerate(seed_fold_predictions):
                _, test_rows = fold_rows(membership, fold)
                oof[test_rows] = fold_values[test_rows]
            non_parent = np.flatnonzero(np.arange(len(r3)) != parent_row)
            oof_table = r3.iloc[non_parent].assign(prediction=oof[non_parent])
            observed_rows.extend(
                _observed_overlap(
                    arm,
                    "seed",
                    replicate_seed,
                    oof_table.sort_values("prediction", ascending=False)[
                        "seq"
                    ].tolist(),
                    oof_table.sort_values("fitness_average", ascending=False)[
                        "seq"
                    ].tolist(),
                    top_n,
                )
            )
    additive = r3[["seq", "fitness_average", "nham"]].merge(
        pd.read_csv(PATHS.results / "tables" / "epistasis_variants_r3.csv")[
            ["seq", "expected_additive_fitness",]
        ],
        on="seq",
        how="inner",
    )
    additive = additive.rename(columns={"expected_additive_fitness": "prediction"})
    additive_ranking = additive.sort_values("prediction", ascending=False)[
        "seq"
    ].tolist()
    additive_observed = additive.sort_values("fitness_average", ascending=False)[
        "seq"
    ].tolist()
    for replicate_type, replicates in (
        ("fold", range(int(config["n_folds"]))),
        ("seed", stability_seeds),
    ):
        for replicate_index, replicate in enumerate(replicates):
            ranking_map[
                (f"baseline_additive_null:{replicate_type}", replicate_index)
            ] = additive_ranking
            baseline_frame = additive.copy()
            baseline_frame["arm"] = "baseline_additive_null"
            baseline_frame["replicate_type"] = replicate_type
            baseline_frame["replicate"] = replicate
            raw_frames.append(baseline_frame)
            observed_rows.extend(
                _observed_overlap(
                    "baseline_additive_null",
                    replicate_type,
                    replicate,
                    additive_ranking,
                    additive_observed,
                    top_n,
                )
            )
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    pd.concat(raw_frames, ignore_index=True).to_parquet(
        output / "stability_candidate_predictions.parquet", index=False
    )
    stability = suggestion_jaccard(ranking_map, top_n)
    stability[["arm", "replicate_type"]] = stability["arm"].str.rsplit(
        ":", n=1, expand=True
    )
    stability["n_candidates"] = stability["arm"].map(
        {**{arm: len(r3) for arm in selected}, "baseline_additive_null": len(additive)}
    )
    stability.to_csv(PATHS.results / "tables" / "suggestion_stability.csv", index=False)
    pd.DataFrame(observed_rows).to_csv(
        PATHS.results / "tables" / "suggestion_observed_overlap.csv", index=False
    )
    (output / "resolved_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n"
    )
    write_run_manifest(
        output,
        build_run_manifest(
            config=config,
            seed=seed,
            device="cpu",
            wall_clock_seconds=time.perf_counter() - started,
        ),
    )
    return output


def _fit_all_fold_predictions(
    features: np.ndarray,
    targets: np.ndarray,
    membership: pd.DataFrame,
    parent_row: int,
    config: dict[str, object],
    seed: int,
) -> np.ndarray:
    outputs = []
    for fold in range(int(config["n_folds"])):
        training, _ = fold_rows(membership, fold)
        model, _ = fit_ridge(
            features[training], targets[training], alphas=config["ridge_alphas"]
        )
        outputs.append(
            model.predict(features) - model.predict(features[[parent_row]])[0]
        )
    return np.asarray(outputs)


def _raw_prediction_frame(
    records: pd.DataFrame,
    prediction: np.ndarray,
    arm: str,
    replicate_type: str,
    replicate: int,
) -> pd.DataFrame:
    frame = records[["seq", "fitness_average", "nham"]].copy()
    frame["prediction"] = prediction
    frame["arm"] = arm
    frame["replicate_type"] = replicate_type
    frame["replicate"] = replicate
    return frame


def _observed_overlap(
    arm: str,
    replicate_type: str,
    replicate: int,
    predicted: list[str],
    observed: list[str],
    top_n: list[int],
) -> list[dict[str, object]]:
    rows = []
    for requested in top_n:
        predicted_set = set(predicted[:requested])
        observed_set = set(observed[:requested])
        rows.append(
            {
                "arm": arm,
                "replicate_type": replicate_type,
                "replicate": replicate,
                "top_n": requested,
                "n_candidates": len(predicted),
                "overlap_count": len(predicted_set & observed_set),
                "jaccard_with_observed": len(predicted_set & observed_set)
                / len(predicted_set | observed_set),
            }
        )
    return rows
