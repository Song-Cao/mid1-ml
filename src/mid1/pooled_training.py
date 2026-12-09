"""Cross-round pooled training for contrastive MID1 dataset ablations."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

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
from mid1.pair_sweep import _mean_anchor
from mid1.utils import (
    PATHS,
    build_run_manifest,
    load_config,
    seed_everything,
    write_run_manifest,
)


def train_pooled_contrastive_arms(
    config_path: str | Path,
    feature_root: str | Path,
    selected_hyperparameters: str | Path,
    output_root: str | Path,
) -> Path:
    """Train arms 7 and 10 on r1+r2+r3 while evaluating identical r3 OOF rows."""
    started = time.perf_counter()
    config = load_config(config_path)
    seed = int(config["seed"])
    seed_everything(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("pooled contrastive ablation requires CUDA")
    device = torch.device("cuda")
    records = load_feature_records(PATHS.processed).reset_index(drop=True)
    membership = pd.read_csv(PATHS.results / "tables" / "benchmark_split_membership.csv")
    if not membership["seq"].equals(records["seq"]):
        raise ValueError("split membership and pooled feature records are not aligned")
    targets = records["fitness_average"].to_numpy(dtype=np.float32)
    sequences = records["seq"].astype(str).to_numpy()
    round_ids = records["round_id"].astype(str).to_numpy()
    parent_rows = np.flatnonzero(
        records["round_id"].eq("r3") & records["seq"].eq(records["parent_seq"])
    )
    if len(parent_rows) != 1:
        raise ValueError("pooled records must contain one r3 parent")
    parent_row = int(parent_rows[0])
    parameters = json.loads(Path(selected_hyperparameters).read_text())
    mean_features = torch.as_tensor(
        load_feature(Path(feature_root) / "mean_esm2.npy", records["seq"]), device=device
    )
    residue_features = torch.as_tensor(
        load_feature(Path(feature_root) / "residue_esm2.npy", records["seq"]), device=device
    )
    neural = config["neural"]
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    predictions = []
    histories = []
    epoch_selections = []
    specifications = (
        (
            "arm7_pooled_rounds",
            mean_features,
            parameters["arm7_esm2_mean_contrastive"],
            False,
        ),
        ("arm10_pooled_rounds", residue_features, parameters["arm10_esm2_residue_ct"], True),
    )
    for arm, features, arm_parameters, use_first_fitness in specifications:
        for fold in range(int(config["n_folds"])):
            test = np.flatnonzero(
                records["round_id"].eq("r3").to_numpy()
                & membership["fold"].eq(fold).to_numpy()
            )
            training = np.setdiff1d(np.arange(len(records), dtype=np.int64), test)
            fitting, validation = internal_variant_split(
                training,
                parent_row=parent_row,
                validation_fraction=0.2,
                seed=seed + fold,
            )
            torch.manual_seed(seed + fold)
            if arm.startswith("arm7"):
                selection_model = DifferenceMLP(
                    features.shape[-1],
                    int(arm_parameters["hidden_dim"]),
                    float(arm_parameters["dropout"]),
                )
            else:
                selection_model = CTContrastive(
                    features.shape[-1],
                    stem=str(arm_parameters["stem"]),
                    d_model=int(arm_parameters["d_model"]),
                    nhead=int(arm_parameters["nhead"]),
                    dim_ff=int(arm_parameters["dim_ff"]),
                    blocks=int(arm_parameters["blocks"]),
                    dropout=float(arm_parameters["dropout"]),
                    use_first_fitness=True,
                )
            _, selection_history, _, _ = train_contrastive(
                selection_model,
                features,
                targets,
                sequences,
                fitting,
                validation,
                max_distance=5,
                group_ids=round_ids,
                use_first_fitness=use_first_fitness,
                parameters=arm_parameters,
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
            if arm.startswith("arm7"):
                model = DifferenceMLP(
                    features.shape[-1],
                    int(arm_parameters["hidden_dim"]),
                    float(arm_parameters["dropout"]),
                )
            else:
                model = CTContrastive(
                    features.shape[-1], stem=str(arm_parameters["stem"]),
                    d_model=int(arm_parameters["d_model"]),
                    nhead=int(arm_parameters["nhead"]),
                    dim_ff=int(arm_parameters["dim_ff"]),
                    blocks=int(arm_parameters["blocks"]),
                    dropout=float(arm_parameters["dropout"]),
                    use_first_fitness=True,
                )
            model, refit_history, pair_count = fit_contrastive_epochs(
                model,
                features,
                targets,
                sequences,
                training,
                max_distance=5,
                group_ids=round_ids,
                use_first_fitness=use_first_fitness,
                parameters=arm_parameters,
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
                {"arm": arm, "round_id": "r1+r2+r3", "fold": fold,
                 "selected_epoch": best_epoch, "stopping_bound": bound}
            )
            for phase, phase_history in (
                ("selection", selection_history), ("full_fold_refit", refit_history)
            ):
                history = phase_history.copy()
                history["arm"] = arm
                history["round_id"] = "r1+r2+r3"
                history["fold"] = fold
                history["phase"] = phase
                history["selected_epoch"] = best_epoch
                history["stopping_bound"] = bound
                history["eligible_training_pairs"] = pair_count
                histories.append(history)
            torch.save(model.state_dict(), output / f"{arm}_fold{fold}.pt")
            parent = np.full(len(test), parent_row, dtype=np.int64)
            schemes = {
                "parent": contrastive_predict(
                    model,
                    features,
                    targets,
                    parent,
                    test,
                    use_first_fitness=use_first_fitness,
                    batch_size=int(neural["batch_size"]),
                    device=device,
                ),
                "mean_training_anchors": _mean_anchor(
                    model,
                    features,
                    targets,
                    sequences,
                    training[round_ids[training] == "r3"],
                    test,
                    threshold=5,
                    batch_size=int(neural["batch_size"]),
                    device=device,
                    use_first_fitness=use_first_fitness,
                ),
            }
            for scheme, values in schemes.items():
                frame = records.iloc[test][
                    ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
                ].copy()
                frame["prediction"] = values
                frame["fold"] = fold
                frame["arm"] = arm
                frame["anchor_scheme"] = scheme
                frame["is_parent"] = False
                predictions.append(frame)
        for scheme in ("parent", "mean_training_anchors"):
            parent = records.iloc[[parent_row]][
                ["seq", "parent", "parent_seq", "round_id", "nham", "fitness_average"]
            ].copy()
            parent["prediction"] = 0.0
            parent["fold"] = -1
            parent["arm"] = arm
            parent["anchor_scheme"] = scheme
            parent["is_parent"] = True
            predictions.append(parent)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)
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
