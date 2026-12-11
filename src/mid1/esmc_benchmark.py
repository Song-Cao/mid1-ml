"""Conditional ESM-C backbone comparison for selected benchmark arms."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mid1.datasets import fold_rows
from mid1.features.artifacts import load_feature
from mid1.features.pipeline import load_feature_records
from mid1.models.baselines import fit_random_forest, fit_ridge
from mid1.models.neural import MLPRegressor, ResidueCNN
from mid1.neural_training import (
    absolute_predict,
    fit_absolute_epochs,
    internal_variant_split,
    selected_epoch,
    stopping_bound,
    train_absolute,
)
from mid1.run_cache import (
    feature_content_hash,
    load_phase_checkpoint,
    phase_checkpoint_writer,
    read_work_unit,
    work_unit_identity,
    write_work_unit,
)
from mid1.utils import (
    PATHS,
    build_run_manifest,
    load_config,
    seed_everything,
    write_run_manifest,
)


def assert_required_arms(headline_path: str | Path) -> tuple[str, str]:
    """Verify that the plan's conditional ESM-C arms are arm 4 and arm 8."""
    headline = pd.read_csv(headline_path)
    candidates_4_6 = headline.loc[
        headline["arm"].isin(
            [
                "arm4_esm2_mean_ridge",
                "arm5_esm2_mean_mlp",
                "arm6_esm2_mean_random_forest",
            ]
        )
    ]
    candidates_4_10 = headline.loc[
        headline["arm"].str.match(r"arm(?:[4-9]|10)_", na=False)
    ]
    best_4_6 = str(candidates_4_6.loc[candidates_4_6["spearman"].idxmax(), "arm"])
    best_overall = str(candidates_4_10.loc[candidates_4_10["spearman"].idxmax(), "arm"])
    if (best_4_6, best_overall) != ("arm4_esm2_mean_ridge", "arm8_esm2_residue_cnn",):
        raise AssertionError(
            f"conditional ESM-C arms changed: best 4-6={best_4_6}, best 4-10={best_overall}"
        )
    return best_4_6, best_overall


def _r3_records_and_membership() -> tuple[pd.DataFrame, pd.DataFrame]:
    records = load_feature_records(PATHS.processed)
    records = records.loc[records["round_id"].eq("r3")].reset_index(drop=True)
    membership = pd.read_csv(
        PATHS.results / "tables" / "benchmark_split_membership.csv"
    )
    membership = membership.loc[membership["round_id"].eq("r3")].reset_index(drop=True)
    membership["variant_row"] = np.arange(len(membership), dtype=np.int64)
    if not membership["seq"].equals(records["seq"]):
        raise ValueError("r3 split membership and feature records are not row-aligned")
    return records, membership


def _prediction_frame(
    records: pd.DataFrame,
    rows: np.ndarray,
    predictions: np.ndarray,
    *,
    fold: int,
    arm: str,
) -> pd.DataFrame:
    frame = records.iloc[rows][
        ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
    ].copy()
    frame["prediction"] = predictions
    frame["fold"] = fold
    frame["arm"] = arm
    frame["anchor_scheme"] = "parent"
    frame["is_parent"] = False
    return frame


def train_esmc_mean_ridge(
    config_path: str | Path, feature_root: str | Path, output_root: str | Path,
) -> Path:
    """Train ESM-C mean RidgeCV over the unchanged r3 folds on CPU."""
    started = time.perf_counter()
    config = load_config(config_path)
    seed = int(config["seed"])
    seed_everything(seed)
    records, membership = _r3_records_and_membership()
    features = load_feature(Path(feature_root) / "mean_esmc.npy", records["seq"])
    targets = records["fitness_average"].to_numpy(dtype=float)
    parent_row = int(np.flatnonzero(records["seq"].eq(records["parent_seq"]))[0])
    frames: list[pd.DataFrame] = []
    selections: list[dict[str, object]] = []
    for fold in range(int(config["n_folds"])):
        training_rows, test_rows = fold_rows(membership, fold)
        model, selected = fit_ridge(
            features[training_rows],
            targets[training_rows],
            alphas=config["ridge_alphas"],
        )
        parent_prediction = float(model.predict(features[[parent_row]])[0])
        frames.append(
            _prediction_frame(
                records,
                test_rows,
                model.predict(features[test_rows]) - parent_prediction,
                fold=fold,
                arm="arm4_esmc_mean_ridge",
            )
        )
        selections.append({"fold": fold, **selected})
    parent = _prediction_frame(
        records,
        np.asarray([parent_row]),
        np.asarray([0.0]),
        fold=-1,
        arm="arm4_esmc_mean_ridge",
    )
    parent["is_parent"] = True
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    pd.concat([*frames, parent], ignore_index=True).to_csv(
        output / "predictions.csv", index=False
    )
    pd.DataFrame(selections).to_csv(
        output / "selected_hyperparameters.csv", index=False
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


def train_esmc_mean_random_forest(
    config_path: str | Path, feature_root: str | Path, output_root: str | Path,
) -> Path:
    """Train ESM-C mean random forests over the unchanged r3 folds on CPU."""
    started = time.perf_counter()
    config = load_config(config_path)
    seed = int(config["seed"])
    seed_everything(seed)
    records, membership = _r3_records_and_membership()
    features = load_feature(Path(feature_root) / "mean_esmc.npy", records["seq"])
    targets = records["fitness_average"].to_numpy(dtype=float)
    parent_row = int(np.flatnonzero(records["seq"].eq(records["parent_seq"]))[0])
    frames: list[pd.DataFrame] = []
    selections: list[dict[str, object]] = []
    for fold in range(int(config["n_folds"])):
        training_rows, test_rows = fold_rows(membership, fold)
        model, selected = fit_random_forest(
            features[training_rows],
            targets[training_rows],
            grid=config["random_forest"],
            seed=seed,
        )
        parent_prediction = float(model.predict(features[[parent_row]])[0])
        frames.append(
            _prediction_frame(
                records,
                test_rows,
                model.predict(features[test_rows]) - parent_prediction,
                fold=fold,
                arm="arm6_esmc_mean_random_forest",
            )
        )
        selections.append({"fold": fold, **selected})
    parent = _prediction_frame(
        records,
        np.asarray([parent_row]),
        np.asarray([0.0]),
        fold=-1,
        arm="arm6_esmc_mean_random_forest",
    )
    parent["is_parent"] = True
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    pd.concat([*frames, parent], ignore_index=True).to_csv(
        output / "predictions.csv", index=False
    )
    pd.DataFrame(selections).to_csv(output / "selected_hyperparameters.csv", index=False)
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


def train_esmc_mean_mlp(
    config_path: str | Path,
    feature_root: str | Path,
    selected_path: str | Path,
    output_root: str | Path,
    *,
    persist: Callable[[], None] | None = None,
    cache_root: str | Path | None = None,
    force: bool = False,
    folds: tuple[int, ...] | None = None,
) -> Path:
    """Train the selected arm-5 MLP schedule on ESM-C mean states on CUDA."""
    if not torch.cuda.is_available():
        raise RuntimeError("ESM-C mean MLP requires CUDA")
    started = time.perf_counter()
    config = load_config(config_path)
    seed = int(config["seed"])
    seed_everything(seed)
    records, membership = _r3_records_and_membership()
    feature_directory = Path(feature_root)
    features = torch.as_tensor(
        load_feature(feature_directory / "mean_esmc.npy", records["seq"]),
        device="cuda",
    )
    targets = records["fitness_average"].to_numpy(dtype=np.float32)
    parameters = json.loads(Path(selected_path).read_text())["arm5_esm2_mean_mlp"]
    parent_row = int(np.flatnonzero(records["seq"].eq(records["parent_seq"]))[0])
    neural = config["neural"]
    device = torch.device("cuda")
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    cache_directory = Path(cache_root) if cache_root is not None else output.parent / "cache"
    phase_root = cache_directory / "intra_fold"
    representation_hash = feature_content_hash(
        [
            feature_directory / "mean_esmc.npy",
            feature_directory / "mean_esmc.index.parquet",
        ]
    )
    requested_folds = tuple(range(int(config["n_folds"]))) if folds is None else folds
    frames: list[pd.DataFrame] = []
    histories: list[pd.DataFrame] = []
    epoch_selections: list[dict[str, object]] = []
    arm = "arm5_esmc_mean_mlp"
    for fold in requested_folds:
        if fold < 0 or fold >= int(config["n_folds"]):
            raise ValueError(f"fold index out of range: {fold}")
        unit_parameters = {
            "selected": parameters,
            "backbone": "esmc_mean",
            "batch_size": neural["batch_size"],
            "maximum_epochs": neural["maximum_epochs"],
            "minimum_epochs": neural["minimum_epochs"],
            "patience": neural["patience"],
        }
        identity = work_unit_identity(
            arm,
            "r3",
            fold,
            hyperparameters=unit_parameters,
            feature_hash=representation_hash,
            split_seed=seed,
        )
        history_path = output / f"{arm}_fold{fold}_history.csv"
        cached = None if force else read_work_unit(cache_directory, identity)
        if cached is not None:
            if not history_path.exists():
                raise RuntimeError(f"cache {identity.key} exists without training history")
            print(f"cache hit: {identity.key}", flush=True)
            frames.append(cached)
            history = pd.read_csv(history_path)
            histories.append(history)
            epoch_selections.append(
                {
                    "arm": arm,
                    "round_id": "r3",
                    "fold": fold,
                    "selected_epoch": int(history["selected_epoch"].iloc[0]),
                    "stopping_bound": str(history["stopping_bound"].iloc[0]),
                    "cache_key": identity.key,
                }
            )
            continue
        torch.manual_seed(seed + fold)
        training_rows, test_rows = fold_rows(membership, fold)
        fitting, validation = internal_variant_split(
            training_rows,
            parent_row=parent_row,
            validation_fraction=0.2,
            seed=seed + fold,
        )
        selection_model = MLPRegressor(
            features.shape[-1], int(parameters["hidden_dim"]), float(parameters["dropout"])
        )
        _, selection_history, _ = train_absolute(
            selection_model,
            features,
            targets,
            fitting,
            validation,
            parameters=parameters,
            maximum_epochs=int(neural["maximum_epochs"]),
            minimum_epochs=int(neural["minimum_epochs"]),
            patience=int(neural["patience"]),
            batch_size=int(neural["batch_size"]),
            seed=seed + fold,
            device=device,
            resume_state=load_phase_checkpoint(
                phase_root / f"{identity.key}__selection.pt", device=device, force=force
            ),
            checkpoint_callback=phase_checkpoint_writer(
                phase_root / f"{identity.key}__selection.pt", persist
            ),
        )
        best_epoch = selected_epoch(selection_history)
        torch.manual_seed(seed + fold)
        model = MLPRegressor(
            features.shape[-1], int(parameters["hidden_dim"]), float(parameters["dropout"])
        )
        model, refit_history = fit_absolute_epochs(
            model,
            features,
            targets,
            training_rows,
            parameters=parameters,
            epochs=best_epoch,
            batch_size=int(neural["batch_size"]),
            seed=seed + fold,
            device=device,
            resume_state=load_phase_checkpoint(
                phase_root / f"{identity.key}__refit.pt", device=device, force=force
            ),
            checkpoint_callback=phase_checkpoint_writer(
                phase_root / f"{identity.key}__refit.pt", persist
            ),
        )
        parent_prediction = absolute_predict(
            model,
            features,
            np.asarray([parent_row]),
            batch_size=int(neural["batch_size"]),
            device=device,
        )[0]
        prediction = absolute_predict(
            model,
            features,
            test_rows,
            batch_size=int(neural["batch_size"]),
            device=device,
        ) - parent_prediction
        frame = _prediction_frame(
            records, test_rows, prediction, fold=fold, arm=arm
        )
        frame["cache_key"] = identity.key
        frames.append(frame)
        bound = stopping_bound(
            selection_history,
            minimum_epochs=int(neural["minimum_epochs"]),
            maximum_epochs=int(neural["maximum_epochs"]),
        )
        epoch_selections.append(
            {
                "arm": arm,
                "round_id": "r3",
                "fold": fold,
                "selected_epoch": best_epoch,
                "stopping_bound": bound,
                "cache_key": identity.key,
            }
        )
        fold_histories = []
        for phase, phase_history in (
            ("selection", selection_history),
            ("full_fold_refit", refit_history),
        ):
            history = phase_history.copy()
            history["fold"] = fold
            history["round_id"] = "r3"
            history["arm"] = arm
            history["phase"] = phase
            history["selected_epoch"] = best_epoch
            history["stopping_bound"] = bound
            history["cache_key"] = identity.key
            fold_histories.append(history)
        fold_history = pd.concat(fold_histories, ignore_index=True)
        fold_history.to_csv(history_path, index=False)
        histories.append(fold_history)
        torch.save(model.state_dict(), output / f"{arm}_fold{fold}.pt")
        write_work_unit(
            cache_directory,
            identity,
            frame,
            selected_hyperparameters=parameters,
            selected_epoch=best_epoch,
            fitted_metrics={
                "best_validation_loss": float(selection_history["validation_loss"].min()),
                "stopping_bound": bound,
                "refit_training_variants": int(len(training_rows)),
            },
        )
        (phase_root / f"{identity.key}__selection.pt").unlink(missing_ok=True)
        (phase_root / f"{identity.key}__refit.pt").unlink(missing_ok=True)
        if persist is not None:
            persist()
    parent = _prediction_frame(
        records,
        np.asarray([parent_row]),
        np.asarray([0.0]),
        fold=-1,
        arm=arm,
    )
    parent["is_parent"] = True
    parent["cache_key"] = "parent_reference"
    pd.concat([*frames, parent], ignore_index=True).to_csv(output / "predictions.csv", index=False)
    pd.concat(histories, ignore_index=True).to_csv(output / "epoch_metrics.csv", index=False)
    pd.DataFrame(epoch_selections).to_csv(output / "selected_epochs.csv", index=False)
    (output / "selected_hyperparameters.json").write_text(
        json.dumps(parameters, indent=2, sort_keys=True) + "\n"
    )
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


def train_esmc_residue_cnn(
    config_path: str | Path,
    feature_root: str | Path,
    selected_path: str | Path,
    output_root: str | Path,
) -> Path:
    """Train the selected arm-8 CNN on ESM-C residue states on CUDA."""
    if not torch.cuda.is_available():
        raise RuntimeError("ESM-C residue CNN requires CUDA")
    started = time.perf_counter()
    config = load_config(config_path)
    seed = int(config["seed"])
    seed_everything(seed)
    records, membership = _r3_records_and_membership()
    features = torch.as_tensor(
        load_feature(Path(feature_root) / "residue_esmc.npy", records["seq"]),
        device="cuda",
    )
    targets = records["fitness_average"].to_numpy(dtype=np.float32)
    parameters = json.loads(Path(selected_path).read_text())["arm8_esm2_residue_cnn"]
    parent_row = int(np.flatnonzero(records["seq"].eq(records["parent_seq"]))[0])
    neural = config["neural"]
    device = torch.device("cuda")
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    histories: list[pd.DataFrame] = []
    epoch_selections: list[dict[str, object]] = []
    for fold in range(int(config["n_folds"])):
        torch.manual_seed(seed + fold)
        training_rows, test_rows = fold_rows(membership, fold)
        fitting, validation = internal_variant_split(
            training_rows,
            parent_row=parent_row,
            validation_fraction=0.2,
            seed=seed + fold,
        )
        selection_model = ResidueCNN(
            features.shape[-1],
            int(parameters["hidden_dim"]),
            float(parameters["dropout"]),
        )
        _, selection_history, _ = train_absolute(
            selection_model,
            features,
            targets,
            fitting,
            validation,
            parameters=parameters,
            maximum_epochs=int(neural["maximum_epochs"]),
            minimum_epochs=int(neural["minimum_epochs"]),
            patience=int(neural["patience"]),
            batch_size=int(neural["batch_size"]),
            seed=seed + fold,
            device=device,
        )
        best_epoch = selected_epoch(selection_history)
        torch.manual_seed(seed + fold)
        model = ResidueCNN(
            features.shape[-1],
            int(parameters["hidden_dim"]),
            float(parameters["dropout"]),
        )
        model, refit_history = fit_absolute_epochs(
            model,
            features,
            targets,
            training_rows,
            parameters=parameters,
            epochs=best_epoch,
            batch_size=int(neural["batch_size"]),
            seed=seed + fold,
            device=device,
        )
        parent_prediction = absolute_predict(
            model,
            features,
            np.asarray([parent_row]),
            batch_size=int(neural["batch_size"]),
            device=device,
        )[0]
        prediction = (
            absolute_predict(
                model,
                features,
                test_rows,
                batch_size=int(neural["batch_size"]),
                device=device,
            )
            - parent_prediction
        )
        frames.append(
            _prediction_frame(
                records, test_rows, prediction, fold=fold, arm="arm8_esmc_residue_cnn",
            )
        )
        bound = stopping_bound(
            selection_history,
            minimum_epochs=int(neural["minimum_epochs"]),
            maximum_epochs=int(neural["maximum_epochs"]),
        )
        epoch_selections.append(
            {"arm": "arm8_esmc_residue_cnn", "round_id": "r3", "fold": fold,
             "selected_epoch": best_epoch, "stopping_bound": bound}
        )
        for phase, phase_history in (
            ("selection", selection_history), ("full_fold_refit", refit_history)
        ):
            history = phase_history.copy()
            history["fold"] = fold
            history["round_id"] = "r3"
            history["arm"] = "arm8_esmc_residue_cnn"
            history["phase"] = phase
            history["selected_epoch"] = best_epoch
            history["stopping_bound"] = bound
            histories.append(history)
        torch.save(model.state_dict(), output / f"arm8_esmc_residue_cnn_fold{fold}.pt")
    parent = _prediction_frame(
        records,
        np.asarray([parent_row]),
        np.asarray([0.0]),
        fold=-1,
        arm="arm8_esmc_residue_cnn",
    )
    parent["is_parent"] = True
    pd.concat([*frames, parent], ignore_index=True).to_csv(
        output / "predictions.csv", index=False
    )
    pd.concat(histories, ignore_index=True).to_csv(
        output / "epoch_metrics.csv", index=False
    )
    pd.DataFrame(epoch_selections).to_csv(output / "selected_epochs.csv", index=False)
    (output / "selected_hyperparameters.json").write_text(
        json.dumps(parameters, indent=2, sort_keys=True) + "\n"
    )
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
