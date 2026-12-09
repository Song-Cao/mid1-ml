"""Deterministic PyTorch loops for absolute and pairwise MID1 models."""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from typing import Union

import numpy as np
import pandas as pd
import torch
from torch import nn

from mid1.datasets import pair_index_arrays

FeatureArray = Union[np.ndarray, torch.Tensor]


def _pair_epoch_slices(pair_count: int, fraction: float, seed: int) -> list[np.ndarray]:
    """Partition one fixed pair permutation into a complete epoch cycle."""
    if not 0 < fraction <= 1:
        raise ValueError("pair_epoch_fraction must lie in (0, 1]")
    slices_per_pass = int(round(1.0 / fraction))
    if not np.isclose(fraction, 1.0 / slices_per_pass):
        raise ValueError("pair_epoch_fraction must be the reciprocal of an integer")
    permutation = np.random.default_rng(seed).permutation(pair_count)
    return list(np.array_split(permutation, slices_per_pass))


def _feature_batch(
    features: FeatureArray, rows: np.ndarray, device: torch.device
) -> torch.Tensor:
    """Select feature rows on their resident device and compute in float32."""
    if isinstance(features, torch.Tensor):
        index = torch.as_tensor(rows, dtype=torch.long, device=features.device)
        return features.index_select(0, index).to(device=device, dtype=torch.float32)
    return torch.as_tensor(
        np.asarray(features[rows], dtype=np.float32), dtype=torch.float32, device=device
    )


def internal_variant_split(
    rows: np.ndarray, *, parent_row: int, validation_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Reserve variants for early stopping while keeping the round parent in fitting."""
    assignable = np.asarray([row for row in rows if row != parent_row], dtype=np.int64)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(assignable)
    count = max(1, int(round(validation_fraction * len(shuffled))))
    validation = shuffled[:count]
    fitting = np.concatenate(([parent_row], shuffled[count:]))
    return fitting, validation


def train_absolute(
    model: nn.Module,
    features: FeatureArray,
    targets: np.ndarray,
    fitting_rows: np.ndarray,
    validation_rows: np.ndarray,
    *,
    parameters: Mapping[str, float],
    maximum_epochs: int,
    minimum_epochs: int,
    patience: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> tuple[nn.Module, pd.DataFrame, float]:
    """Fit an absolute model and retain the lowest variant-validation MSE state."""
    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(parameters["learning_rate"]),
        weight_decay=float(parameters["weight_decay"]),
    )
    rng = np.random.default_rng(seed)
    best_loss = np.inf
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    history = []
    for epoch in range(1, maximum_epochs + 1):
        model.train()
        order = rng.permutation(fitting_rows)
        total_loss, total_count = 0.0, 0
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            batch_features = _feature_batch(features, rows, device)
            batch_targets = torch.as_tensor(targets[rows], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_features)
            loss = nn.functional.mse_loss(prediction, batch_targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(rows)
            total_count += len(rows)
        validation_loss = absolute_mse(
            model, features, targets, validation_rows, batch_size=batch_size, device=device
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / total_count,
                "validation_loss": validation_loss,
                "pairs_seen": total_count,
            }
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch > minimum_epochs and stale >= patience:
            break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), float(best_loss)


@torch.inference_mode()
def absolute_predict(
    model: nn.Module,
    features: FeatureArray,
    rows: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Predict one scalar per requested variant row."""
    model.eval()
    outputs = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        values = _feature_batch(features, batch, device)
        outputs.append(model(values).float().cpu().numpy())
    return np.concatenate(outputs)


def absolute_mse(
    model: nn.Module,
    features: FeatureArray,
    targets: np.ndarray,
    rows: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> float:
    """Return mean squared error over independent validation variants."""
    prediction = absolute_predict(model, features, rows, batch_size=batch_size, device=device)
    return float(np.mean(np.square(prediction - targets[rows])))


def train_contrastive(
    model: nn.Module,
    features: FeatureArray,
    targets: np.ndarray,
    sequences: np.ndarray,
    fitting_rows: np.ndarray,
    validation_rows: np.ndarray,
    *,
    max_distance: int | None,
    group_ids: np.ndarray | None = None,
    use_first_fitness: bool,
    parameters: Mapping[str, float],
    maximum_epochs: int,
    minimum_epochs: int,
    patience: int,
    batch_size: int,
    pair_epoch_fraction: float,
    seed: int,
    device: torch.device,
) -> tuple[nn.Module, pd.DataFrame, float, int]:
    """Fit on globally shuffled within-training pairs and early-stop on validation pairs."""
    train_first, train_second = pair_index_arrays(
        sequences, fitting_rows, max_distance=max_distance, group_ids=group_ids
    )
    validation_first, validation_second = pair_index_arrays(
        sequences, validation_rows, max_distance=max_distance, group_ids=group_ids
    )
    if not len(train_first) or not len(validation_first):
        raise ValueError("contrastive training requires fitting and validation pairs")
    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(parameters["learning_rate"]),
        weight_decay=float(parameters["weight_decay"]),
    )
    pair_slices = _pair_epoch_slices(len(train_first), pair_epoch_fraction, seed)
    best_loss = np.inf
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    history = []
    for epoch in range(1, maximum_epochs + 1):
        model.train()
        selected = pair_slices[(epoch - 1) % len(pair_slices)]
        total_loss, total_count = 0.0, 0
        for start in range(0, len(selected), batch_size):
            pair_rows = selected[start : start + batch_size]
            first = train_first[pair_rows]
            second = train_second[pair_rows]
            first_features = _feature_batch(features, first, device)
            second_features = _feature_batch(features, second, device)
            first_fitness = (
                torch.as_tensor(targets[first], dtype=torch.float32, device=device)
                if use_first_fitness
                else None
            )
            pair_targets = torch.as_tensor(
                targets[second] - targets[first], dtype=torch.float32, device=device
            )
            optimizer.zero_grad(set_to_none=True)
            prediction = model(first_features, second_features, first_fitness)
            loss = nn.functional.mse_loss(prediction, pair_targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(pair_rows)
            total_count += len(pair_rows)
        validation_loss = contrastive_mse(
            model,
            features,
            targets,
            validation_first,
            validation_second,
            use_first_fitness=use_first_fitness,
            batch_size=batch_size,
            device=device,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / total_count,
                "validation_loss": validation_loss,
                "pairs_seen": total_count,
            }
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch > minimum_epochs and stale >= patience:
            break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), float(best_loss), int(len(train_first))


def selected_epoch(history: pd.DataFrame) -> int:
    """Return the epoch with the lowest internal-validation loss."""
    if history.empty or history["validation_loss"].isna().all():
        raise ValueError("selection history must contain validation losses")
    return int(history.loc[history["validation_loss"].idxmin(), "epoch"])


def stopping_bound(
    history: pd.DataFrame, *, minimum_epochs: int, maximum_epochs: int
) -> str:
    """Classify whether the stopping epoch was constrained by a configured bound."""
    stopping_epoch = int(history["epoch"].max())
    if stopping_epoch >= maximum_epochs:
        return "ceiling"
    if stopping_epoch == minimum_epochs + 1:
        return "floor"
    return "interior"


def fit_absolute_epochs(
    model: nn.Module,
    features: FeatureArray,
    targets: np.ndarray,
    fitting_rows: np.ndarray,
    *,
    parameters: Mapping[str, float],
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> tuple[nn.Module, pd.DataFrame]:
    """Refit an absolute model on all training variants for a fixed epoch count."""
    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(parameters["learning_rate"]),
        weight_decay=float(parameters["weight_decay"]),
    )
    rng = np.random.default_rng(seed)
    history: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(fitting_rows)
        total_loss, total_count = 0.0, 0
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            batch_features = _feature_batch(features, rows, device)
            batch_targets = torch.as_tensor(targets[rows], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_features)
            loss = nn.functional.mse_loss(prediction, batch_targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(rows)
            total_count += len(rows)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / total_count,
                "validation_loss": np.nan,
                "pairs_seen": total_count,
            }
        )
    return model, pd.DataFrame(history)


def fit_contrastive_epochs(
    model: nn.Module,
    features: FeatureArray,
    targets: np.ndarray,
    sequences: np.ndarray,
    fitting_rows: np.ndarray,
    *,
    max_distance: int | None,
    group_ids: np.ndarray | None = None,
    use_first_fitness: bool,
    parameters: Mapping[str, float],
    epochs: int,
    batch_size: int,
    pair_epoch_fraction: float,
    seed: int,
    device: torch.device,
) -> tuple[nn.Module, pd.DataFrame, int]:
    """Refit a contrastive model on all training pairs for a fixed epoch count."""
    train_first, train_second = pair_index_arrays(
        sequences, fitting_rows, max_distance=max_distance, group_ids=group_ids
    )
    if not len(train_first):
        raise ValueError("contrastive refit requires at least one training pair")
    pair_slices = _pair_epoch_slices(len(train_first), pair_epoch_fraction, seed)
    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(parameters["learning_rate"]),
        weight_decay=float(parameters["weight_decay"]),
    )
    history: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        selected = pair_slices[(epoch - 1) % len(pair_slices)]
        total_loss, total_count = 0.0, 0
        for start in range(0, len(selected), batch_size):
            pair_rows = selected[start : start + batch_size]
            first = train_first[pair_rows]
            second = train_second[pair_rows]
            first_features = _feature_batch(features, first, device)
            second_features = _feature_batch(features, second, device)
            first_fitness = (
                torch.as_tensor(targets[first], dtype=torch.float32, device=device)
                if use_first_fitness
                else None
            )
            pair_targets = torch.as_tensor(
                targets[second] - targets[first], dtype=torch.float32, device=device
            )
            optimizer.zero_grad(set_to_none=True)
            prediction = model(first_features, second_features, first_fitness)
            loss = nn.functional.mse_loss(prediction, pair_targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(pair_rows)
            total_count += len(pair_rows)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / total_count,
                "validation_loss": np.nan,
                "pairs_seen": total_count,
            }
        )
    return model, pd.DataFrame(history), int(len(train_first))


@torch.inference_mode()
def contrastive_predict(
    model: nn.Module,
    features: FeatureArray,
    targets: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    *,
    use_first_fitness: bool,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """Predict fitness(B)-fitness(A) for aligned variant-row arrays."""
    model.eval()
    outputs = []
    for start in range(0, len(first), batch_size):
        left = first[start : start + batch_size]
        right = second[start : start + batch_size]
        first_features = _feature_batch(features, left, device)
        second_features = _feature_batch(features, right, device)
        first_fitness = (
            torch.as_tensor(targets[left], dtype=torch.float32, device=device)
            if use_first_fitness
            else None
        )
        outputs.append(
            model(first_features, second_features, first_fitness).float().cpu().numpy()
        )
    return np.concatenate(outputs)


def contrastive_mse(
    model: nn.Module,
    features: FeatureArray,
    targets: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    *,
    use_first_fitness: bool,
    batch_size: int,
    device: torch.device,
) -> float:
    """Return MSE over validation pairs."""
    predicted = contrastive_predict(
        model,
        features,
        targets,
        first,
        second,
        use_first_fitness=use_first_fitness,
        batch_size=batch_size,
        device=device,
    )
    return float(np.mean(np.square(predicted - (targets[second] - targets[first]))))
