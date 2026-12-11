"""Round and mutation-count extrapolation for selected ridge benchmarks."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mid1.datasets import mutation_count_membership
from mid1.evaluation import bootstrap_variant_metrics
from mid1.features.artifacts import load_feature
from mid1.features.pipeline import load_feature_records
from mid1.models.baselines import fit_ridge
from mid1.numbering import reference_sequence
from mid1.utils import (
    PATHS,
    build_run_manifest,
    load_config,
    seed_everything,
    write_run_manifest,
)


RIDGE_FEATURES = {
    "arm1_onehot_ridge": "onehot_sequence.npy",
    "arm4_esm2_mean_ridge": "mean_esm2.npy",
}


def run_ridge_extrapolation(
    selected_models_path: str | Path,
    config_path: str | Path,
    feature_root: str | Path,
    output_root: str | Path,
) -> Path:
    """Persist selected-ridge round and mutation extrapolation predictions and metrics."""
    started = time.perf_counter()
    config = load_config(config_path)
    seed = int(config["seed"])
    seed_everything(seed)
    selected = pd.read_csv(selected_models_path)["selected_arm"].tolist()
    unsupported = set(selected) - set(RIDGE_FEATURES)
    if unsupported:
        raise ValueError(
            f"selected extrapolation models are not ridge arms: {sorted(unsupported)}"
        )
    records = load_feature_records(PATHS.processed).reset_index(drop=True)
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    round_predictions = []
    mutation_predictions = []
    mutation_summary = []
    additive = pd.read_csv(PATHS.results / "tables" / "epistasis_variants_r3.csv")[
        ["seq", "expected_additive_fitness"]
    ]
    for arm in selected:
        features = load_feature(
            Path(feature_root) / RIDGE_FEATURES[arm], records["seq"]
        ).reshape(len(records), -1)
        for train_rounds, target_round, winner in (
            (("r1",), "r2", "MID1sc12"),
            (("r1", "r2"), "r3", "MID1sc13"),
        ):
            training = np.flatnonzero(records["round_id"].isin(train_rounds).to_numpy())
            candidates = records.loc[records["round_id"].eq(target_round)].copy()
            winner_sequence = reference_sequence(winner, construct=True, stop=True)
            if not candidates["seq"].eq(winner_sequence).any():
                candidates = pd.concat(
                    [
                        candidates,
                        pd.DataFrame(
                            {
                                "seq": [winner_sequence],
                                "round_id": [target_round],
                                "fitness_average": [np.nan],
                                "nham": [np.nan],
                            }
                        ),
                    ],
                    ignore_index=True,
                )
            candidate_features = load_feature(
                Path(feature_root) / RIDGE_FEATURES[arm], candidates["seq"]
            ).reshape(len(candidates), -1)
            model, parameters = fit_ridge(
                features[training],
                records.iloc[training]["fitness_average"].to_numpy(dtype=float),
                alphas=config["ridge_alphas"],
            )
            candidates["prediction"] = model.predict(candidate_features)
            candidates["arm"] = arm
            candidates["training_rounds"] = "+".join(train_rounds)
            candidates["target_round"] = target_round
            candidates["selected_alpha"] = parameters["alpha"]
            round_predictions.append(candidates)

        r3_rows = np.flatnonzero(records["round_id"].eq("r3").to_numpy())
        r3 = records.iloc[r3_rows].reset_index(drop=True)
        r3_features = features[r3_rows]
        for k in (1, 2, 3):
            split = mutation_count_membership(r3, k)
            training = np.flatnonzero(split == 0)
            test = np.flatnonzero(split == 1)
            model, parameters = fit_ridge(
                r3_features[training],
                r3.iloc[training]["fitness_average"].to_numpy(dtype=float),
                alphas=config["ridge_alphas"],
            )
            frame = r3.iloc[test][
                ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
            ].copy()
            frame["prediction"] = model.predict(r3_features[test])
            frame["arm"] = arm
            frame["train_nham_lte"] = k
            frame["selected_alpha"] = parameters["alpha"]
            mutation_predictions.append(frame)
            mutation_summary.extend(
                _stratified_spearman_rows(
                    frame,
                    arm=arm,
                    k=k,
                    iterations=int(config["bootstrap_iterations"]),
                    confidence_level=float(config["confidence_level"]),
                    seed=seed + k,
                )
            )
    r3 = records.loc[records["round_id"].eq("r3")].reset_index(drop=True)
    for k in (1, 2, 3):
        split = mutation_count_membership(r3, k)
        additive_test = (
            r3.loc[split == 1, ["seq", "fitness_average", "nham"]]
            .merge(additive, on="seq", how="inner")
            .rename(columns={"expected_additive_fitness": "prediction"})
        )
        mutation_summary.extend(
            _stratified_spearman_rows(
                additive_test,
                arm="baseline_additive_null",
                k=k,
                iterations=int(config["bootstrap_iterations"]),
                confidence_level=float(config["confidence_level"]),
                seed=seed + k,
            )
        )
    round_table = pd.concat(round_predictions, ignore_index=True)
    round_table.to_csv(output / "round_extrapolation_predictions.csv", index=False)
    round_summary = []
    for (arm, training_rounds, target_round), group in round_table.groupby(
        ["arm", "training_rounds", "target_round"], sort=True
    ):
        measured = group.dropna(subset=["fitness_average", "prediction"])
        round_summary.append(
            _rank_row(
                measured,
                arm=arm,
                context={
                    "training_rounds": training_rounds,
                    "target_round": target_round,
                },
                iterations=int(config["bootstrap_iterations"]),
                confidence_level=float(config["confidence_level"]),
                seed=seed,
            )
        )
    for target_round, training_rounds in (("r2", "r1"), ("r3", "r1+r2")):
        observed = records.loc[
            records["round_id"].eq(target_round), ["seq", "fitness_average"]
        ]
        expected = pd.read_csv(
            PATHS.results / "tables" / f"epistasis_variants_{target_round}.csv"
        )[["seq", "expected_additive_fitness"]]
        additive_round = observed.merge(expected, on="seq").rename(
            columns={"expected_additive_fitness": "prediction"}
        )
        round_summary.append(
            _rank_row(
                additive_round,
                arm="baseline_additive_null",
                context={
                    "training_rounds": training_rounds,
                    "target_round": target_round,
                },
                iterations=int(config["bootstrap_iterations"]),
                confidence_level=float(config["confidence_level"]),
                seed=seed,
            )
        )
    pd.DataFrame(round_summary).to_csv(
        PATHS.results / "tables" / "round_extrapolation.csv", index=False
    )
    pd.concat(mutation_predictions, ignore_index=True).to_csv(
        output / "mutation_extrapolation_predictions.csv", index=False
    )
    pd.DataFrame(mutation_summary).to_csv(
        PATHS.results / "tables" / "mutation_count_extrapolation.csv", index=False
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


def _spearman_row(
    frame: pd.DataFrame,
    *,
    arm: str,
    k: int,
    test_nham: int | str,
    iterations: int,
    confidence_level: float,
    seed: int,
) -> dict[str, object]:
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["fitness_average", "prediction"]
    )
    interval = (
        bootstrap_variant_metrics(
            frame["fitness_average"],
            frame["prediction"],
            iterations=iterations,
            confidence_level=confidence_level,
            seed=seed,
            top_k=(),
        )
        .set_index("metric")
        .loc["spearman"]
    )
    return {
        "arm": arm,
        "train_nham_lte": k,
        "test_nham": test_nham,
        "n_test_variants": len(frame),
        "spearman": interval["estimate"],
        "spearman_ci_low": interval["ci_low"],
        "spearman_ci_high": interval["ci_high"],
        "bootstrap_unit": "variant",
        "bootstrap_iterations": iterations,
    }


def _stratified_spearman_rows(
    frame: pd.DataFrame,
    *,
    arm: str,
    k: int,
    iterations: int,
    confidence_level: float,
    seed: int,
) -> list[dict[str, object]]:
    """Return overall and mature-mutation-count Spearman rows for one test set."""
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["fitness_average", "prediction"]
    )
    groups: list[tuple[int | str, pd.DataFrame]] = [("all", frame)]
    groups.extend(
        (int(nham), group) for nham, group in frame.groupby("nham", sort=True)
    )
    return [
        _spearman_row(
            group,
            arm=arm,
            k=k,
            test_nham=test_nham,
            iterations=iterations,
            confidence_level=confidence_level,
            seed=seed + (0 if test_nham == "all" else int(test_nham)),
        )
        for test_nham, group in groups
        if len(group) >= 3
    ]


def _rank_row(
    frame: pd.DataFrame,
    *,
    arm: str,
    context: dict[str, object],
    iterations: int,
    confidence_level: float,
    seed: int,
) -> dict[str, object]:
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["fitness_average", "prediction"]
    )
    interval = (
        bootstrap_variant_metrics(
            frame["fitness_average"],
            frame["prediction"],
            iterations=iterations,
            confidence_level=confidence_level,
            seed=seed,
            top_k=(),
        )
        .set_index("metric")
        .loc["spearman"]
    )
    return {
        **context,
        "arm": arm,
        "n_test_variants": len(frame),
        "spearman": interval["estimate"],
        "spearman_ci_low": interval["ci_low"],
        "spearman_ci_high": interval["ci_high"],
        "bootstrap_unit": "variant",
        "bootstrap_iterations": iterations,
    }
