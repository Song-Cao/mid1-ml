"""Pair-distance sensitivity training for the arm-7 contrastive MLP."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mid1.datasets import construct_hamming_distance, fold_rows
from mid1.features.artifacts import load_feature
from mid1.features.pipeline import load_feature_records
from mid1.models.neural import CTContrastive, DifferenceMLP
from mid1.neural_training import (
    contrastive_predict,
    fit_contrastive_epochs,
    internal_variant_split,
    selected_epoch,
    stopping_bound,
    train_contrastive,
)
from mid1.utils import (
    PATHS,
    build_run_manifest,
    load_config,
    seed_everything,
    write_run_manifest,
)


def train_pair_distance_sweep(
    config_path: str | Path,
    feature_root: str | Path,
    selected_hyperparameters: str | Path,
    output_root: str | Path,
    folds: tuple[int, ...] = (0,),
) -> Path:
    """Refit arm 7 thresholds as a fold-1-only sensitivity check by default."""
    started = time.perf_counter()
    config = load_config(config_path)
    seed = int(config["seed"])
    seed_everything(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("pair-distance sweep requires CUDA")
    device = torch.device("cuda")
    records = load_feature_records(PATHS.processed)
    records = records.loc[records["round_id"].eq("r3")].reset_index(drop=True)
    membership = pd.read_csv(PATHS.results / "tables" / "benchmark_split_membership.csv")
    membership = membership.loc[membership["round_id"].eq("r3")].reset_index(drop=True)
    membership["variant_row"] = np.arange(len(membership), dtype=np.int64)
    features = torch.as_tensor(
        load_feature(Path(feature_root) / "mean_esm2.npy", records["seq"]), device=device
    )
    targets = records["fitness_average"].to_numpy(dtype=np.float32)
    sequences = records["seq"].astype(str).to_numpy()
    parent_row = int(np.flatnonzero(records["seq"].eq(records["parent_seq"]))[0])
    parameters = json.loads(Path(selected_hyperparameters).read_text())[
        "arm7_esm2_mean_contrastive"
    ]
    neural = config["neural"]
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    prediction_frames = []
    histories = []
    epoch_selections = []
    for threshold_raw in config["pair_distance_thresholds"]:
        threshold = None if threshold_raw is None else int(threshold_raw)
        if threshold == 5:
            continue  # the primary arm-7 run is the threshold-5 member of this sweep
        threshold_label = "unlimited" if threshold is None else str(threshold)
        arm = f"arm7_pair_distance_{threshold_label}"
        for fold in folds:
            if fold < 0 or fold >= int(config["n_folds"]):
                raise ValueError(f"fold index out of range: {fold}")
            training, test = fold_rows(membership, fold)
            fitting, validation = internal_variant_split(
                training,
                parent_row=parent_row,
                validation_fraction=0.2,
                seed=seed + fold,
            )
            torch.manual_seed(seed + fold)
            selection_model = DifferenceMLP(
                features.shape[-1], int(parameters["hidden_dim"]), float(parameters["dropout"])
            )
            _, selection_history, _, _ = train_contrastive(
                selection_model,
                features,
                targets,
                sequences,
                fitting,
                validation,
                max_distance=threshold,
                use_first_fitness=False,
                parameters=parameters,
                maximum_epochs=int(neural["maximum_epochs"]),
                minimum_epochs=int(neural["minimum_epochs"]),
                patience=int(neural["patience"]),
                batch_size=int(neural["batch_size"]),
                pair_epoch_fraction=float(neural["pair_epoch_fraction"]),
                seed=seed + fold,
                device=device,
            )
            best_epoch = selected_epoch(selection_history)
            torch.manual_seed(seed + fold)
            model = DifferenceMLP(
                features.shape[-1], int(parameters["hidden_dim"]), float(parameters["dropout"])
            )
            model, refit_history, pair_count = fit_contrastive_epochs(
                model,
                features,
                targets,
                sequences,
                training,
                max_distance=threshold,
                use_first_fitness=False,
                parameters=parameters,
                epochs=best_epoch,
                batch_size=int(neural["batch_size"]),
                pair_epoch_fraction=float(neural["pair_epoch_fraction"]),
                seed=seed + fold,
                device=device,
            )
            bound = stopping_bound(
                selection_history,
                minimum_epochs=int(neural["minimum_epochs"]),
                maximum_epochs=int(neural["maximum_epochs"]),
            )
            epoch_selections.append(
                {"arm": arm, "round_id": "r3", "fold": fold,
                 "selected_epoch": best_epoch, "stopping_bound": bound,
                 "analysis_scope": "single_fold_sensitivity"}
            )
            for phase, phase_history in (
                ("selection", selection_history), ("full_fold_refit", refit_history)
            ):
                history = phase_history.copy()
                history["arm"] = arm
                history["round_id"] = "r3"
                history["fold"] = fold
                history["phase"] = phase
                history["selected_epoch"] = best_epoch
                history["stopping_bound"] = bound
                history["eligible_training_pairs"] = pair_count
                history["analysis_scope"] = "single_fold_sensitivity"
                histories.append(history)
            torch.save(model.state_dict(), output / f"{arm}_fold{fold}.pt")
            parent_rows = np.full(len(test), parent_row, dtype=np.int64)
            schemes = {
                "parent": contrastive_predict(
                    model,
                    features,
                    targets,
                    parent_rows,
                    test,
                    use_first_fitness=False,
                    batch_size=int(neural["batch_size"]),
                    device=device,
                )
            }
            for scheme, prediction in schemes.items():
                frame = records.iloc[test][
                    ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
                ].copy()
                frame["prediction"] = prediction
                frame["fold"] = fold
                frame["arm"] = arm
                frame["anchor_scheme"] = scheme
                frame["is_parent"] = False
                frame["analysis_scope"] = "single_fold_sensitivity"
                prediction_frames.append(frame)
        for scheme in ("parent",):
            parent = records.iloc[[parent_row]][
                ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
            ].copy()
            parent["prediction"] = 0.0
            parent["fold"] = -1
            parent["arm"] = arm
            parent["anchor_scheme"] = scheme
            parent["is_parent"] = True
            parent["analysis_scope"] = "single_fold_sensitivity"
            prediction_frames.append(parent)
    pd.concat(prediction_frames, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    pd.concat(histories, ignore_index=True).to_csv(output / "epoch_metrics.csv", index=False)
    pd.DataFrame(epoch_selections).to_csv(output / "selected_epochs.csv", index=False)
    (output / "resolved_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n"
    )
    write_run_manifest(
        output,
        build_run_manifest(
            config=config,
            seed=seed,
            device=str(torch.cuda.get_device_name()),
            wall_clock_seconds=time.perf_counter() - started,
        ),
    )
    return output


def train_ct_without_fitness(
    config_path: str | Path,
    feature_root: str | Path,
    selected_hyperparameters: str | Path,
    output_root: str | Path,
) -> Path:
    """Refit arm 10 without fitness_1 and emit both anchoring schemes."""
    started = time.perf_counter()
    config = load_config(config_path)
    seed = int(config["seed"])
    seed_everything(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CT ablation requires CUDA")
    device = torch.device("cuda")
    records = load_feature_records(PATHS.processed)
    records = records.loc[records["round_id"].eq("r3")].reset_index(drop=True)
    membership = pd.read_csv(PATHS.results / "tables" / "benchmark_split_membership.csv")
    membership = membership.loc[membership["round_id"].eq("r3")].reset_index(drop=True)
    membership["variant_row"] = np.arange(len(membership), dtype=np.int64)
    features = torch.as_tensor(
        load_feature(Path(feature_root) / "residue_esm2.npy", records["seq"]), device=device
    )
    targets = records["fitness_average"].to_numpy(dtype=np.float32)
    sequences = records["seq"].astype(str).to_numpy()
    parent_row = int(np.flatnonzero(records["seq"].eq(records["parent_seq"]))[0])
    parameters = json.loads(Path(selected_hyperparameters).read_text())["arm10_esm2_residue_ct"]
    neural = config["neural"]
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    prediction_frames = []
    histories = []
    epoch_selections = []
    arm = "arm10_ablation_without_fitness1"
    for fold in range(int(config["n_folds"])):
        training, test = fold_rows(membership, fold)
        fitting, validation = internal_variant_split(
            training,
            parent_row=parent_row,
            validation_fraction=0.2,
            seed=seed + fold,
        )
        torch.manual_seed(seed + fold)
        selection_model = CTContrastive(
            features.shape[-1],
            stem=str(parameters["stem"]),
            d_model=int(parameters["d_model"]),
            nhead=int(parameters["nhead"]),
            dim_ff=int(parameters["dim_ff"]),
            blocks=int(parameters["blocks"]),
            dropout=float(parameters["dropout"]),
            use_first_fitness=False,
        )
        _, selection_history, _, _ = train_contrastive(
            selection_model,
            features,
            targets,
            sequences,
            fitting,
            validation,
            max_distance=5,
            use_first_fitness=False,
            parameters=parameters,
            maximum_epochs=int(neural["maximum_epochs"]),
            minimum_epochs=int(neural["minimum_epochs"]),
            patience=int(neural["patience"]),
            batch_size=int(neural["batch_size"]),
            pair_epoch_fraction=float(neural["pair_epoch_fraction"]),
            seed=seed + fold,
            device=device,
        )
        best_epoch = selected_epoch(selection_history)
        torch.manual_seed(seed + fold)
        model = CTContrastive(
            features.shape[-1], stem=str(parameters["stem"]),
            d_model=int(parameters["d_model"]), nhead=int(parameters["nhead"]),
            dim_ff=int(parameters["dim_ff"]), blocks=int(parameters["blocks"]),
            dropout=float(parameters["dropout"]), use_first_fitness=False,
        )
        model, refit_history, pair_count = fit_contrastive_epochs(
            model, features, targets, sequences, training, max_distance=5,
            use_first_fitness=False, parameters=parameters, epochs=best_epoch,
            batch_size=int(neural["batch_size"]),
            pair_epoch_fraction=float(neural["pair_epoch_fraction"]),
            seed=seed + fold, device=device,
        )
        bound = stopping_bound(
            selection_history, minimum_epochs=int(neural["minimum_epochs"]),
            maximum_epochs=int(neural["maximum_epochs"]),
        )
        epoch_selections.append(
            {"arm": arm, "round_id": "r3", "fold": fold,
             "selected_epoch": best_epoch, "stopping_bound": bound}
        )
        for phase, phase_history in (
            ("selection", selection_history), ("full_fold_refit", refit_history)
        ):
            history = phase_history.copy()
            history["arm"] = arm
            history["round_id"] = "r3"
            history["fold"] = fold
            history["phase"] = phase
            history["selected_epoch"] = best_epoch
            history["stopping_bound"] = bound
            history["eligible_training_pairs"] = pair_count
            histories.append(history)
        torch.save(model.state_dict(), output / f"{arm}_fold{fold}.pt")
        parent_rows = np.full(len(test), parent_row, dtype=np.int64)
        schemes = {
            "parent": contrastive_predict(
                model,
                features,
                targets,
                parent_rows,
                test,
                use_first_fitness=False,
                batch_size=int(neural["batch_size"]),
                device=device,
            ),
            "mean_training_anchors": _mean_anchor(
                model,
                features,
                targets,
                sequences,
                training,
                test,
                threshold=5,
                batch_size=int(neural["batch_size"]),
                device=device,
            ),
        }
        for scheme, prediction in schemes.items():
            frame = records.iloc[test][
                ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
            ].copy()
            frame["prediction"] = prediction
            frame["fold"] = fold
            frame["arm"] = arm
            frame["anchor_scheme"] = scheme
            frame["is_parent"] = False
            prediction_frames.append(frame)
    for scheme in ("parent", "mean_training_anchors"):
        parent = records.iloc[[parent_row]][
            ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
        ].copy()
        parent["prediction"] = 0.0
        parent["fold"] = -1
        parent["arm"] = arm
        parent["anchor_scheme"] = scheme
        parent["is_parent"] = True
        prediction_frames.append(parent)
    pd.concat(prediction_frames, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    pd.concat(histories, ignore_index=True).to_csv(output / "epoch_metrics.csv", index=False)
    pd.DataFrame(epoch_selections).to_csv(output / "selected_epochs.csv", index=False)
    (output / "resolved_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n"
    )
    write_run_manifest(
        output,
        build_run_manifest(
            config=config,
            seed=seed,
            device=str(torch.cuda.get_device_name()),
            wall_clock_seconds=time.perf_counter() - started,
        ),
    )
    return output


def _mean_anchor(
    model: torch.nn.Module,
    features: np.ndarray,
    targets: np.ndarray,
    sequences: np.ndarray,
    training: np.ndarray,
    test: np.ndarray,
    *,
    threshold: int | None,
    batch_size: int,
    device: torch.device,
    use_first_fitness: bool = False,
) -> np.ndarray:
    values = np.empty(len(test), dtype=np.float32)
    for output_row, target in enumerate(test):
        anchors = training
        if threshold is not None:
            anchors = np.asarray(
                [
                    row
                    for row in training
                    if construct_hamming_distance(sequences[row], sequences[target]) <= threshold
                ],
                dtype=np.int64,
            )
        if not len(anchors):
            raise ValueError(f"no anchor within threshold for row {target}")
        target_rows = np.full(len(anchors), target, dtype=np.int64)
        delta = contrastive_predict(
            model,
            features,
            targets,
            anchors,
            target_rows,
            use_first_fitness=use_first_fitness,
            batch_size=batch_size,
            device=device,
        )
        values[output_row] = float(np.mean(targets[anchors] + delta))
    return values
