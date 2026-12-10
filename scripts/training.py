#!/usr/bin/env python3
"""Train and persist MID1 benchmark arms."""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

from mid1.benchmark import (
    CPU_ARMS,
    additive_null_predictions,
    concatenate_blocks,
    load_benchmark_features,
    summarize_arms,
    validate_neural_config,
)
from mid1.datasets import fold_rows, pair_index_arrays
from mid1.features.artifacts import load_parent_feature
from mid1.features.pipeline import load_feature_records
from mid1.models.baselines import assert_interior_ridge_alpha, fit_random_forest, fit_ridge
from mid1.models.neural import CTContrastive, DifferenceMLP, MLPRegressor, ResidueCNN
from mid1.neural_training import (
    absolute_predict,
    contrastive_predict,
    fit_absolute_epochs,
    fit_contrastive_epochs,
    internal_variant_split,
    selected_epoch,
    stopping_bound,
    train_absolute,
    train_contrastive,
)
from mid1.run_cache import (
    feature_content_hash,
    read_work_unit,
    work_unit_identity,
    write_work_unit,
)
from mid1.utils import (
    PATHS,
    build_run_manifest,
    create_run_directory,
    load_config,
    seed_everything,
    write_run_manifest,
)


_FEATURE_FILES = {
    "onehot": "onehot_sequence.npy",
    "aaindex": "aaindex_sequence.npy",
    "esm2_mean": "mean_esm2.npy",
    "pll": "pll_esm2.npy",
    "if_loglik": "if_loglik_ligandmpnn.npy",
    "mean": "mean_esm2.npy",
    "residue": "residue_esm2.npy",
    "delta": "residue_delta_esm2.npy",
}


def _load_phase_checkpoint(
    path: Path, *, device: torch.device, force: bool
) -> Mapping[str, object] | None:
    """Load an incomplete or completed intra-fold phase checkpoint."""
    if force or not path.exists():
        return None
    print(f"resuming phase checkpoint: {path.name}", flush=True)
    state = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(state, dict):
        raise ValueError(f"invalid phase checkpoint: {path}")
    return state


def _phase_checkpoint_writer(
    path: Path, persist: Callable[[], None] | None
) -> Callable[[Mapping[str, object]], None]:
    """Return an atomic writer that immediately commits a phase checkpoint."""
    def write(state: Mapping[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".tmp-{os.getpid()}.pt")
        torch.save(dict(state), temporary)
        os.replace(temporary, path)
        if persist is not None:
            persist()

    return write


def _block_content_hash(feature_root: Path, block_names: tuple[str, ...]) -> str:
    """Hash arrays and sequence indexes used by one benchmark representation."""
    paths = []
    for block in block_names:
        array = feature_root / _FEATURE_FILES[block]
        paths.extend([array, array.with_suffix(".index.parquet")])
    return feature_content_hash(paths)


def train_cpu_arms(
    config_path: str,
    *,
    force: bool = False,
    cache_root: str | Path | None = None,
) -> Path:
    """Train arms 1, 2, 3, 4 and 6 on r3 random five-fold split A."""
    started = time.perf_counter()
    config = load_config(config_path)
    validate_neural_config(config)
    seed = int(config["seed"])
    seed_everything(seed)
    records = load_feature_records(PATHS.processed)
    records = records.loc[records["round_id"].eq("r3")].reset_index(drop=True)
    membership_all = pd.read_csv(PATHS.results / "tables" / "benchmark_split_membership.csv")
    membership = membership_all.loc[membership_all["round_id"].eq("r3")].reset_index(drop=True)
    membership["variant_row"] = np.arange(len(membership), dtype=np.int64)
    if not membership["seq"].equals(records["seq"]):
        raise ValueError("r3 split membership and feature records are not row-aligned")
    feature_root = Path(os.environ.get("MID1_FEATURE_ROOT", str(PATHS.features)))
    cache_directory = Path(cache_root) if cache_root is not None else PATHS.results / "cache"
    blocks = load_benchmark_features(records, feature_root)
    targets = records["fitness_average"].to_numpy(dtype=float)
    parent_row = int(np.flatnonzero(records["seq"].eq(records["parent_seq"]))[0])
    prediction_frames = []
    hyperparameters = []
    for arm, (model_kind, block_names) in CPU_ARMS.items():
        features = concatenate_blocks(blocks, block_names)
        representation_hash = _block_content_hash(feature_root, block_names)
        search_parameters = (
            {"model_kind": model_kind, "ridge_alphas": config["ridge_alphas"]}
            if model_kind == "ridge"
            else {"model_kind": model_kind, "random_forest": config["random_forest"]}
        )
        arm_predictions = []
        for fold in range(int(config["n_folds"])):
            identity = work_unit_identity(
                arm,
                "r3",
                fold,
                hyperparameters=search_parameters,
                feature_hash=representation_hash,
                split_seed=seed,
            )
            cached = None if force else read_work_unit(cache_directory, identity)
            if cached is not None:
                print(f"cache hit: {identity.key}", flush=True)
                frame = cached[
                    [
                        "seq", "parent", "parent_seq", "round_id", "nham",
                        "fitness_average", "prediction", "fold", "arm", "is_parent",
                        "cache_key",
                    ]
                ].copy()
                selected = json.loads(str(cached["selected_hyperparameters"].iloc[0]))
                arm_predictions.append(frame)
                hyperparameters.append(
                    {"arm": arm, "fold": fold, "cache_key": identity.key, **selected}
                )
                continue
            train_rows, test_rows = fold_rows(membership, fold)
            if model_kind == "ridge":
                model, selected = fit_ridge(
                    features[train_rows], targets[train_rows], alphas=config["ridge_alphas"]
                )
                assert_interior_ridge_alpha(selected["alpha"], config["ridge_alphas"])
            else:
                model, selected = fit_random_forest(
                    features[train_rows],
                    targets[train_rows],
                    grid=config["random_forest"],
                    seed=seed,
                )
            parent_prediction = float(model.predict(features[[parent_row]])[0])
            predicted = model.predict(features[test_rows]) - parent_prediction
            frame = records.iloc[test_rows][
                ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
            ].copy()
            frame["prediction"] = predicted
            frame["fold"] = fold
            frame["arm"] = arm
            frame["is_parent"] = False
            frame["cache_key"] = identity.key
            arm_predictions.append(frame)
            hyperparameters.append(
                {"arm": arm, "fold": fold, "cache_key": identity.key, **selected}
            )
            write_work_unit(
                cache_directory,
                identity,
                frame,
                selected_hyperparameters=selected,
                selected_epoch=None,
                fitted_metrics={
                    "training_r_squared": float(model.score(features[train_rows], targets[train_rows])),
                    **({"oob_r_squared": selected["oob_r_squared"]} if "oob_r_squared" in selected else {}),
                },
            )
        parent = records.iloc[[parent_row]][
            ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
        ].copy()
        parent["prediction"] = 0.0
        parent["fold"] = -1
        parent["arm"] = arm
        parent["is_parent"] = True
        parent["cache_key"] = "parent_reference"
        arm_frame = pd.concat([*arm_predictions, parent], ignore_index=True)
        if len(arm_frame) != len(records) or arm_frame["seq"].duplicated().any():
            raise AssertionError(f"{arm} does not cover every r3 variant exactly once")
        prediction_frames.append(arm_frame)

    requests = records[["seq", "parent", "parent_seq"]]
    for arm, filename in (
        ("baseline_pll_esm2", "pll_esm2.npy"),
        ("baseline_if_loglik", "if_loglik_ligandmpnn.npy"),
    ):
        frame = records[
            ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
        ].copy()
        frame["prediction"] = load_parent_feature(feature_root / filename, requests)[:, 0]
        frame["fold"] = membership["fold"].to_numpy()
        frame["arm"] = arm
        frame["is_parent"] = frame["seq"].eq(frame["parent_seq"])
        frame["cache_key"] = "not_applicable_deterministic_baseline"
        prediction_frames.append(frame)
    additive = additive_null_predictions(
        records, PATHS.results / "tables" / "epistasis_variants_r3.csv"
    )
    additive["fold"] = additive["seq"].map(membership.set_index("seq")["fold"])
    additive["arm"] = "baseline_additive_null"
    additive["is_parent"] = additive["seq"].eq(additive["parent_seq"])
    additive["cache_key"] = "not_applicable_deterministic_baseline"
    prediction_frames.append(additive)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    run_directory = create_run_directory("benchmark_cpu_arms")
    predictions.to_csv(run_directory / "predictions.csv", index=False)
    pd.DataFrame(hyperparameters).to_csv(run_directory / "hyperparameters.csv", index=False)
    resolved = run_directory / "resolved_config.json"
    resolved.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    write_run_manifest(
        run_directory,
        build_run_manifest(
            config=config,
            seed=seed,
            device="cpu",
            wall_clock_seconds=time.perf_counter() - started,
        ),
    )
    headline = summarize_arms(
        predictions,
        iterations=int(config["bootstrap_iterations"]),
        confidence_level=float(config["confidence_level"]),
        seed=seed,
        top_k=tuple(config["top_k"]),
    )
    headline.to_csv(PATHS.results / "tables" / "benchmark_main_cpu.csv", index=False)
    pd.DataFrame(hyperparameters).to_csv(
        PATHS.results / "tables" / "benchmark_cpu_hyperparameters.csv", index=False
    )
    return run_directory


def _load_neural_features(records: pd.DataFrame, feature_root: Path) -> dict[str, np.ndarray]:
    """Join the ESM-2 arrays to r3 by their declared artefact keys."""
    requests = records[["seq", "parent", "parent_seq"]]
    from mid1.features.artifacts import load_feature

    return {
        "mean": load_feature(feature_root / "mean_esm2.npy", records["seq"]),
        "residue": load_feature(feature_root / "residue_esm2.npy", records["seq"]),
        "delta": load_parent_feature(feature_root / "residue_delta_esm2.npy", requests),
    }


def _absolute_model(arm: str, input_dim: int, parameters: dict[str, object]) -> torch.nn.Module:
    if arm == "arm5_esm2_mean_mlp":
        return MLPRegressor(input_dim, int(parameters["hidden_dim"]), float(parameters["dropout"]))
    if arm in {"arm8_esm2_residue_cnn", "arm9_esm2_delta_cnn"}:
        return ResidueCNN(input_dim, int(parameters["hidden_dim"]), float(parameters["dropout"]))
    raise ValueError(f"unknown absolute arm {arm}")


def _contrastive_model(
    arm: str, input_dim: int, parameters: dict[str, object], *, use_first_fitness: bool
) -> torch.nn.Module:
    if arm == "arm7_esm2_mean_contrastive":
        return DifferenceMLP(input_dim, int(parameters["hidden_dim"]), float(parameters["dropout"]))
    if arm == "arm10_esm2_residue_ct":
        return CTContrastive(
            input_dim,
            stem=str(parameters["stem"]),
            d_model=int(parameters["d_model"]),
            nhead=int(parameters["nhead"]),
            dim_ff=int(parameters["dim_ff"]),
            blocks=int(parameters["blocks"]),
            dropout=float(parameters["dropout"]),
            use_first_fitness=use_first_fitness,
        )
    raise ValueError(f"unknown contrastive arm {arm}")


def _select_neural_parameters(
    arm: str,
    features: np.ndarray,
    records: pd.DataFrame,
    membership: pd.DataFrame,
    config: dict[str, object],
    device: torch.device,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Select one neural configuration on fold 1 training variants only."""
    seed = int(config["seed"])
    neural = config["neural"]
    training_rows, _ = fold_rows(membership, 0)
    parent_row = int(np.flatnonzero(records["seq"].eq(records["parent_seq"]))[0])
    fitting, validation = internal_variant_split(
        training_rows,
        parent_row=parent_row,
        validation_fraction=0.2,
        seed=seed,
    )
    targets = records["fitness_average"].to_numpy(dtype=np.float32)
    sequences = records["seq"].astype(str).to_numpy()
    if arm == "arm10_esm2_residue_ct":
        grid = neural["ct_grid"]
    elif arm == "arm5_esm2_mean_mlp":
        grid = [*neural["grid"], *neural["mlp_grid_extension"]]
    else:
        grid = neural["grid"]
    rows = []
    histories = []
    best: tuple[float, dict[str, object]] | None = None
    for grid_index, candidate_raw in enumerate(grid):
        candidate = dict(candidate_raw)
        torch.manual_seed(seed + grid_index)
        if arm in {"arm5_esm2_mean_mlp", "arm8_esm2_residue_cnn"}:
            model = _absolute_model(arm, features.shape[-1], candidate)
            _, history, loss = train_absolute(
                model,
                features,
                targets,
                fitting,
                validation,
                parameters=candidate,
                maximum_epochs=int(neural["maximum_epochs"]),
                minimum_epochs=int(neural["minimum_epochs"]),
                patience=int(neural["patience"]),
                batch_size=int(neural["batch_size"]),
                seed=seed,
                device=device,
            )
        else:
            model = _contrastive_model(arm, features.shape[-1], candidate, use_first_fitness=True)
            _, history, loss, _ = train_contrastive(
                model,
                features,
                targets,
                sequences,
                fitting,
                validation,
                max_distance=5,
                use_first_fitness=True,
                parameters=candidate,
                maximum_epochs=int(neural["maximum_epochs"]),
                minimum_epochs=int(neural["minimum_epochs"]),
                patience=int(neural["patience"]),
                batch_size=int(neural["batch_size"]),
                pair_epoch_fraction=float(neural["pair_epoch_fraction"]),
                seed=seed,
                device=device,
            )
        rows.append(
            {
                "arm": arm,
                "grid_index": grid_index,
                "validation_loss": loss,
                "epochs": len(history),
                **candidate,
            }
        )
        history["arm"] = arm
        history["grid_index"] = grid_index
        histories.append(history)
        if best is None or loss < best[0]:
            best = (loss, candidate)
    assert best is not None
    return best[1], pd.DataFrame(rows), pd.concat(histories, ignore_index=True)


def _mean_anchor_prediction(
    model: torch.nn.Module,
    features: np.ndarray,
    targets: np.ndarray,
    sequences: np.ndarray,
    training_rows: np.ndarray,
    test_rows: np.ndarray,
    *,
    use_first_fitness: bool,
    max_distance: int | None,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Average f(anchor)+delta(anchor,target) over eligible training anchors."""
    output = np.empty(len(test_rows), dtype=np.float32)
    for output_row, target_row in enumerate(test_rows):
        if max_distance is None:
            anchors = training_rows
        else:
            target_sequence = str(sequences[target_row]).rstrip("*")
            anchors = np.asarray(
                [
                    row
                    for row in training_rows
                    if sum(a != b for a, b in zip(str(sequences[row]).rstrip("*"), target_sequence))
                    <= max_distance
                ],
                dtype=np.int64,
            )
        if not len(anchors):
            raise ValueError(f"no eligible training anchor for variant row {target_row}")
        target = np.full(len(anchors), target_row, dtype=np.int64)
        differences = contrastive_predict(
            model,
            features,
            targets,
            anchors,
            target,
            use_first_fitness=use_first_fitness,
            batch_size=batch_size,
            device=device,
        )
        output[output_row] = float(np.mean(targets[anchors] + differences))
    return output


def train_gpu_arms(
    config_path: str,
    output_root: str,
    persist: Callable[[], None] | None = None,
    *,
    arms_to_run: tuple[str, ...] | None = None,
    force: bool = False,
    cache_root: str | Path | None = None,
    folds_to_run: tuple[int, ...] | None = None,
    selection_root: str | Path | None = None,
) -> Path:
    """Train arms 5, 7, 8, 9 and 10 in one CUDA process and persist all outputs."""
    started = time.perf_counter()
    config = load_config(config_path)
    validate_neural_config(config)
    seed = int(config["seed"])
    seed_everything(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("--gpu-arms requires CUDA after CPU-side validation")
    device = torch.device("cuda")
    records = load_feature_records(PATHS.processed)
    records = records.loc[records["round_id"].eq("r3")].reset_index(drop=True)
    membership = pd.read_csv(PATHS.results / "tables" / "benchmark_split_membership.csv")
    membership = membership.loc[membership["round_id"].eq("r3")].reset_index(drop=True)
    membership["variant_row"] = np.arange(len(membership), dtype=np.int64)
    if not membership["seq"].equals(records["seq"]):
        raise ValueError("r3 split membership and feature records are not row-aligned")
    feature_root = Path(os.environ.get("MID1_FEATURE_ROOT", str(PATHS.features)))
    cpu_features = _load_neural_features(records, feature_root)
    features = {
        name: torch.as_tensor(values, device=device)
        for name, values in cpu_features.items()
    }
    del cpu_features
    targets = records["fitness_average"].to_numpy(dtype=np.float32)
    sequences = records["seq"].astype(str).to_numpy()
    parent_row = int(np.flatnonzero(records["seq"].eq(records["parent_seq"]))[0])
    neural = config["neural"]
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    cache_directory = Path(cache_root) if cache_root is not None else output.parent / "cache"
    block_hashes = {
        block: _block_content_hash(feature_root, (block,))
        for block in ("mean", "residue", "delta")
    }
    resolved_path = output / "resolved_config.json"
    if resolved_path.exists() and json.loads(resolved_path.read_text()) != config:
        shutil.rmtree(output)
        output.mkdir(parents=True, exist_ok=True)
    selected_path = output / "selected_hyperparameters.json"
    grid_path = output / "hyperparameter_grid.csv"
    selection_provenance_path = output / "selection_provenance.json"
    if selection_root is not None:
        selection_source = Path(selection_root)
        required_selection_files = (
            "selected_hyperparameters.json",
            "hyperparameter_grid.csv",
            "selection_provenance.json",
        )
        missing_selection_files = [
            name for name in required_selection_files if not (selection_source / name).exists()
        ]
        if missing_selection_files:
            raise FileNotFoundError(
                "selection_root is incomplete: " + ", ".join(missing_selection_files)
            )
        for name in (
            "selected_hyperparameters.json",
            "hyperparameter_grid.csv",
            "hyperparameter_history.csv",
            "selection_provenance.json",
        ):
            source = selection_source / name
            destination = output / name
            if source.exists() and source.resolve() != destination.resolve():
                shutil.copy2(source, destination)
    selection_identity = work_unit_identity(
        "neural_hyperparameter_selection",
        "r3",
        0,
        hyperparameters=neural,
        feature_hash=feature_content_hash(
            [
                feature_root / _FEATURE_FILES[block]
                for block in ("mean", "residue", "delta")
            ]
        ),
        split_seed=seed,
    )
    selection_matches = (
        selection_provenance_path.exists()
        and json.loads(selection_provenance_path.read_text()).get("config_hash")
        == selection_identity.config_hash
    )
    if selected_path.exists() and grid_path.exists() and selection_matches:
        selected = json.loads(selected_path.read_text())
        print("resuming with persisted hyperparameter selection", flush=True)
    else:
        selected = {}
    all_arms = (
        ("arm5_esm2_mean_mlp", "mean", "absolute", False),
        ("arm7_esm2_mean_contrastive", "mean", "contrastive", False),
        ("arm8_esm2_residue_cnn", "residue", "absolute", False),
        ("arm9_esm2_delta_cnn", "delta", "absolute", False),
        ("arm10_esm2_residue_ct", "residue", "contrastive", True),
    )
    requested = set(arms_to_run or tuple(arm for arm, _, _, _ in all_arms))
    unknown = requested.difference(arm for arm, _, _, _ in all_arms)
    if unknown:
        raise ValueError("unknown neural arms: " + ", ".join(sorted(unknown)))
    selection_requirements = []
    if requested.intersection({"arm5_esm2_mean_mlp", "arm7_esm2_mean_contrastive"}):
        selection_requirements.append(("arm5_esm2_mean_mlp", "mean"))
    if requested.intersection({"arm8_esm2_residue_cnn", "arm9_esm2_delta_cnn"}):
        selection_requirements.append(("arm8_esm2_residue_cnn", "residue"))
    if "arm10_esm2_residue_ct" in requested:
        selection_requirements.append(("arm10_esm2_residue_ct", "residue"))
    grids = [pd.read_csv(grid_path)] if grid_path.exists() and selection_matches else []
    history_grid_path = output / "hyperparameter_history.csv"
    grid_histories = (
        [pd.read_csv(history_grid_path)]
        if history_grid_path.exists() and selection_matches
        else []
    )
    for arm, block in selection_requirements:
        if arm not in selected:
            print(f"selecting hyperparameters for {arm}", flush=True)
            selected[arm], grid, grid_history = _select_neural_parameters(
                arm, features[block], records, membership, config, device
            )
            grids.append(grid)
            grid_histories.append(grid_history)
    if "arm5_esm2_mean_mlp" in selected:
        selected["arm7_esm2_mean_contrastive"] = dict(selected["arm5_esm2_mean_mlp"])
    if "arm8_esm2_residue_cnn" in selected:
        selected["arm9_esm2_delta_cnn"] = dict(selected["arm8_esm2_residue_cnn"])
    if grids:
        pd.concat(grids, ignore_index=True).to_csv(grid_path, index=False)
    if grid_histories:
        pd.concat(grid_histories, ignore_index=True).to_csv(
            history_grid_path, index=False
        )
    selected_path.write_text(json.dumps(selected, indent=2, sort_keys=True) + "\n")
    selection_provenance_path.write_text(
        json.dumps(
            {"config_hash": selection_identity.config_hash, "cache_key": selection_identity.key},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    if persist is not None:
        persist()

    histories = []
    predictions = []
    pair_predictions = []
    epoch_selections = []
    arms = tuple(specification for specification in all_arms if specification[0] in requested)
    requested_folds = tuple(
        range(int(config["n_folds"])) if folds_to_run is None else folds_to_run
    )
    invalid_folds = [
        fold for fold in requested_folds if fold < 0 or fold >= int(config["n_folds"])
    ]
    if invalid_folds:
        raise ValueError(f"fold indices out of range: {invalid_folds}")
    for arm, block, objective, use_first_fitness in arms:
        print(f"training {arm}", flush=True)
        arm_features = features[block]
        parameters = selected[arm]
        for fold in requested_folds:
            print(f"{arm} fold {fold + 1}/{config['n_folds']}", flush=True)
            fold_stem = output / f"{arm}_fold{fold}"
            prediction_path = Path(f"{fold_stem}_predictions.csv")
            history_path = Path(f"{fold_stem}_history.csv")
            pair_path = Path(f"{fold_stem}_pairs.parquet")
            checkpoint_path = Path(f"{fold_stem}.pt")
            required = [prediction_path, history_path, checkpoint_path]
            if objective == "contrastive":
                required.append(pair_path)
            unit_parameters = {
                "selected": parameters,
                "objective": objective,
                "use_first_fitness": use_first_fitness,
                "max_distance": 5 if objective == "contrastive" else None,
                "batch_size": neural["batch_size"],
                "maximum_epochs": neural["maximum_epochs"],
                "minimum_epochs": neural["minimum_epochs"],
                "patience": neural["patience"],
                "pair_epoch_fraction": neural["pair_epoch_fraction"],
            }
            identity = work_unit_identity(
                arm,
                "r3",
                fold,
                hyperparameters=unit_parameters,
                feature_hash=block_hashes[block],
                split_seed=seed,
            )
            phase_root = cache_directory / "intra_fold"
            selection_phase_path = phase_root / f"{identity.key}__selection.pt"
            refit_phase_path = phase_root / f"{identity.key}__refit.pt"
            cached = None if force else read_work_unit(cache_directory, identity)
            if cached is not None:
                if not history_path.exists():
                    raise RuntimeError(
                        f"cache {identity.key} exists without its training history"
                    )
                print(f"cache hit: {identity.key}", flush=True)
                fold_prediction_table = cached[
                    [
                        "seq", "parent", "parent_seq", "round_id", "nham",
                        "fitness_average", "prediction", "fold", "arm",
                        "anchor_scheme", "is_parent", "cache_key",
                    ]
                ].copy()
                predictions.append(fold_prediction_table)
                resumed_history = pd.read_csv(history_path)
                histories.append(resumed_history)
                epoch_selections.append(
                    {
                        "arm": arm,
                        "round_id": "r3",
                        "fold": fold,
                        "selected_epoch": int(resumed_history["selected_epoch"].iloc[0]),
                        "stopping_bound": str(resumed_history["stopping_bound"].iloc[0]),
                        "cache_key": identity.key,
                    }
                )
                if objective == "contrastive":
                    pair_predictions.append(pd.read_parquet(pair_path))
                continue
            torch.manual_seed(seed + fold)
            fold_started = time.perf_counter()
            usage_started = resource.getrusage(resource.RUSAGE_SELF)
            training_rows, test_rows = fold_rows(membership, fold)
            fitting, validation = internal_variant_split(
                training_rows,
                parent_row=parent_row,
                validation_fraction=0.2,
                seed=seed + fold,
            )
            if objective == "absolute":
                selection_model = _absolute_model(arm, arm_features.shape[-1], parameters)
                _, selection_history, _ = train_absolute(
                    selection_model,
                    arm_features,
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
                    resume_state=_load_phase_checkpoint(
                        selection_phase_path, device=device, force=force
                    ),
                    checkpoint_callback=_phase_checkpoint_writer(
                        selection_phase_path, persist
                    ),
                )
                best_epoch = selected_epoch(selection_history)
                torch.manual_seed(seed + fold)
                model = _absolute_model(arm, arm_features.shape[-1], parameters)
                model, refit_history = fit_absolute_epochs(
                    model,
                    arm_features,
                    targets,
                    training_rows,
                    parameters=parameters,
                    epochs=best_epoch,
                    batch_size=int(neural["batch_size"]),
                    seed=seed + fold,
                    device=device,
                    resume_state=_load_phase_checkpoint(
                        refit_phase_path, device=device, force=force
                    ),
                    checkpoint_callback=_phase_checkpoint_writer(
                        refit_phase_path, persist
                    ),
                )
                parent_prediction = absolute_predict(
                    model,
                    arm_features,
                    np.asarray([parent_row]),
                    batch_size=int(neural["batch_size"]),
                    device=device,
                )[0]
                predicted = absolute_predict(
                    model,
                    arm_features,
                    test_rows,
                    batch_size=int(neural["batch_size"]),
                    device=device,
                ) - parent_prediction
                schemes = {"parent": predicted}
            else:
                selection_model = _contrastive_model(
                    arm,
                    arm_features.shape[-1],
                    parameters,
                    use_first_fitness=use_first_fitness,
                )
                _, selection_history, _, _ = train_contrastive(
                    selection_model,
                    arm_features,
                    targets,
                    sequences,
                    fitting,
                    validation,
                    max_distance=5,
                    use_first_fitness=use_first_fitness,
                    parameters=parameters,
                    maximum_epochs=int(neural["maximum_epochs"]),
                    minimum_epochs=int(neural["minimum_epochs"]),
                    patience=int(neural["patience"]),
                    batch_size=int(neural["batch_size"]),
                    pair_epoch_fraction=float(neural["pair_epoch_fraction"]),
                    seed=seed + fold,
                    device=device,
                    resume_state=_load_phase_checkpoint(
                        selection_phase_path, device=device, force=force
                    ),
                    checkpoint_callback=_phase_checkpoint_writer(
                        selection_phase_path, persist
                    ),
                )
                best_epoch = selected_epoch(selection_history)
                torch.manual_seed(seed + fold)
                model = _contrastive_model(
                    arm,
                    arm_features.shape[-1],
                    parameters,
                    use_first_fitness=use_first_fitness,
                )
                model, refit_history, pair_count = fit_contrastive_epochs(
                    model,
                    arm_features,
                    targets,
                    sequences,
                    training_rows,
                    max_distance=5,
                    use_first_fitness=use_first_fitness,
                    parameters=parameters,
                    epochs=best_epoch,
                    batch_size=int(neural["batch_size"]),
                    pair_epoch_fraction=float(neural["pair_epoch_fraction"]),
                    seed=seed + fold,
                    device=device,
                    resume_state=_load_phase_checkpoint(
                        refit_phase_path, device=device, force=force
                    ),
                    checkpoint_callback=_phase_checkpoint_writer(
                        refit_phase_path, persist
                    ),
                )
                first = np.full(len(test_rows), parent_row, dtype=np.int64)
                parent_prediction = contrastive_predict(
                    model,
                    arm_features,
                    targets,
                    first,
                    test_rows,
                    use_first_fitness=use_first_fitness,
                    batch_size=int(neural["batch_size"]),
                    device=device,
                )
                mean_prediction = _mean_anchor_prediction(
                    model,
                    arm_features,
                    targets,
                    sequences,
                    training_rows,
                    test_rows,
                    use_first_fitness=use_first_fitness,
                    max_distance=5,
                    batch_size=int(neural["batch_size"]),
                    device=device,
                )
                schemes = {"parent": parent_prediction, "mean_training_anchors": mean_prediction}
                pair_first, pair_second = pair_index_arrays(
                    sequences, test_rows, max_distance=5
                )
                direct_pair = contrastive_predict(
                    model,
                    arm_features,
                    targets,
                    pair_first,
                    pair_second,
                    use_first_fitness=use_first_fitness,
                    batch_size=int(neural["batch_size"]),
                    device=device,
                )
                pair_frame = pd.DataFrame(
                        {
                            "arm": arm,
                            "fold": fold,
                            "row_A": pair_first,
                            "row_B": pair_second,
                            "seq_A": sequences[pair_first],
                            "seq_B": sequences[pair_second],
                            "fitness_A": targets[pair_first],
                            "fitness_B": targets[pair_second],
                            "observed_delta": targets[pair_second] - targets[pair_first],
                            "prediction_delta": direct_pair,
                            "cache_key": identity.key,
                        }
                    )
                pair_predictions.append(pair_frame)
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
                history["arm"] = arm
                history["round_id"] = "r3"
                history["fold"] = fold
                history["phase"] = phase
                history["selected_epoch"] = best_epoch
                history["stopping_bound"] = bound
                history["cache_key"] = identity.key
                if objective == "contrastive":
                    history["eligible_training_pairs"] = pair_count
                fold_histories.append(history)
            fold_history = pd.concat(fold_histories, ignore_index=True)
            fold_wall_clock_seconds = time.perf_counter() - fold_started
            usage_finished = resource.getrusage(resource.RUSAGE_SELF)
            cpu_seconds = (
                usage_finished.ru_utime
                + usage_finished.ru_stime
                - usage_started.ru_utime
                - usage_started.ru_stime
            )
            peak_rss_gib = usage_finished.ru_maxrss / (1024.0**2)
            fold_history["fold_wall_clock_seconds"] = fold_wall_clock_seconds
            fold_history["peak_rss_gib"] = peak_rss_gib
            fold_history["average_cpu_cores"] = cpu_seconds / fold_wall_clock_seconds
            histories.append(fold_history)
            torch.save(model.state_dict(), checkpoint_path)
            fold_predictions = []
            for scheme, values in schemes.items():
                frame = records.iloc[test_rows][
                    ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
                ].copy()
                frame["prediction"] = values
                frame["fold"] = fold
                frame["arm"] = arm
                frame["anchor_scheme"] = scheme
                frame["is_parent"] = False
                frame["cache_key"] = identity.key
                fold_predictions.append(frame)
            fold_prediction_table = pd.concat(fold_predictions, ignore_index=True)
            predictions.append(fold_prediction_table)
            fold_prediction_table.to_csv(prediction_path, index=False)
            fold_history.to_csv(history_path, index=False)
            if objective == "contrastive":
                pair_frame.to_parquet(pair_path, index=False)
            write_work_unit(
                cache_directory,
                identity,
                fold_prediction_table,
                selected_hyperparameters=parameters,
                selected_epoch=best_epoch,
                fitted_metrics={
                    "best_validation_loss": float(selection_history["validation_loss"].min()),
                    "stopping_bound": bound,
                    "selection_epochs": int(selection_history["epoch"].max()),
                    "refit_training_variants": int(len(training_rows)),
                    "fold_wall_clock_seconds": fold_wall_clock_seconds,
                    "peak_rss_gib": peak_rss_gib,
                    "average_cpu_cores": cpu_seconds / fold_wall_clock_seconds,
                },
            )
            selection_phase_path.unlink(missing_ok=True)
            refit_phase_path.unlink(missing_ok=True)
            if persist is not None:
                persist()
        for scheme in (["parent", "mean_training_anchors"] if objective == "contrastive" else ["parent"]):
            parent = records.iloc[[parent_row]][
                ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
            ].copy()
            parent["prediction"] = 0.0
            parent["fold"] = -1
            parent["arm"] = arm
            parent["anchor_scheme"] = scheme
            parent["is_parent"] = True
            parent["cache_key"] = "parent_reference"
            predictions.append(parent)
    persisted_prediction_paths = sorted(output.glob("arm*_fold*_predictions.csv"))
    persisted_history_paths = sorted(output.glob("arm*_fold*_history.csv"))
    persisted_pair_paths = sorted(output.glob("arm*_fold*_pairs.parquet"))
    persisted_predictions = [
        frame
        for path in persisted_prediction_paths
        for frame in [pd.read_csv(path)]
        if "cache_key" in frame.columns
    ]
    if not persisted_predictions:
        raise RuntimeError("no content-addressed neural fold predictions were completed")
    completed_arms = sorted({str(frame["arm"].iloc[0]) for frame in persisted_predictions})
    parent_tables = []
    for completed_arm in completed_arms:
        arm_tables = [frame for frame in persisted_predictions if frame["arm"].eq(completed_arm).all()]
        schemes = sorted(set(pd.concat(arm_tables)["anchor_scheme"].astype(str)))
        for scheme in schemes:
            parent = records.iloc[[parent_row]][
                ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
            ].copy()
            parent["prediction"] = 0.0
            parent["fold"] = -1
            parent["arm"] = completed_arm
            parent["anchor_scheme"] = scheme
            parent["is_parent"] = True
            parent["cache_key"] = "parent_reference"
            parent_tables.append(parent)
    prediction_table = pd.concat([*persisted_predictions, *parent_tables], ignore_index=True)
    prediction_table.to_csv(output / "predictions.csv", index=False)
    if persisted_pair_paths:
        pd.concat(
            [pd.read_parquet(path) for path in persisted_pair_paths], ignore_index=True
        ).to_parquet(output / "pair_predictions.parquet", index=False)
    persisted_histories = [pd.read_csv(path) for path in persisted_history_paths]
    pd.concat(persisted_histories, ignore_index=True).to_csv(
        output / "epoch_metrics.csv", index=False
    )
    selections = (
        pd.concat(persisted_histories, ignore_index=True)[
            ["arm", "round_id", "fold", "selected_epoch", "stopping_bound", "cache_key"]
        ]
        .drop_duplicates()
        .sort_values(["arm", "fold"])
    )
    selections.to_csv(output / "selected_epochs.csv", index=False)
    resolved_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-arms", action="store_true")
    parser.add_argument("--gpu-arms", action="store_true")
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--output-root", default="results/runs/benchmark_gpu_arms")
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--force", action="store_true")
    arguments = parser.parse_args()
    if arguments.cpu_arms == arguments.gpu_arms:
        parser.error("select exactly one of --cpu-arms and --gpu-arms")
    if arguments.cpu_arms:
        print(train_cpu_arms(arguments.config, force=arguments.force))
    else:
        print(
            train_gpu_arms(
                arguments.config,
                arguments.output_root,
                arms_to_run=tuple(arguments.arms) if arguments.arms else None,
                force=arguments.force,
            )
        )


if __name__ == "__main__":
    main()
