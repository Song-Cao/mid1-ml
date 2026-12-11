from __future__ import annotations

import numpy as np
import torch

from mid1.neural_training import (
    _pair_epoch_slices,
    fit_absolute_epochs,
    selected_epoch,
    stopping_bound,
    train_absolute,
)


class ScalarLinear(torch.nn.Linear):
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return super().forward(values).squeeze(-1)


def test_absolute_early_stopping_break_is_gated_by_minimum_epochs():
    features = np.ones((6, 1), dtype=np.float32)
    targets = np.zeros(6, dtype=np.float32)
    model = ScalarLinear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    _, history, _ = train_absolute(
        model,
        features,
        targets,
        np.asarray([0, 1, 2, 3]),
        np.asarray([4, 5]),
        parameters={"learning_rate": 0.0, "weight_decay": 0.0},
        maximum_epochs=20,
        minimum_epochs=3,
        patience=1,
        batch_size=2,
        seed=7,
        device=torch.device("cpu"),
    )
    assert history["epoch"].tolist() == [1, 2, 3, 4]
    assert selected_epoch(history) == 1
    assert stopping_bound(history, minimum_epochs=3, maximum_epochs=20) == "floor"


def test_pair_epoch_cycle_is_disjoint_complete_and_deterministic():
    first = _pair_epoch_slices(103, 0.02, seed=42)
    second = _pair_epoch_slices(103, 0.02, seed=42)
    assert len(first) == 50
    assert all(np.array_equal(left, right) for left, right in zip(first, second))
    combined = np.concatenate(first)
    assert len(np.unique(combined)) == 103
    assert sorted(combined.tolist()) == list(range(103))


def test_absolute_refit_uses_every_training_variant_for_selected_epochs():
    features = np.arange(8, dtype=np.float32).reshape(8, 1)
    targets = np.arange(8, dtype=np.float32)
    model, history = fit_absolute_epochs(
        ScalarLinear(1, 1),
        features,
        targets,
        np.arange(8),
        parameters={"learning_rate": 1e-3, "weight_decay": 0.0},
        epochs=3,
        batch_size=3,
        seed=11,
        device=torch.device("cpu"),
    )
    assert isinstance(model, torch.nn.Module)
    assert history["epoch"].tolist() == [1, 2, 3]
    assert history["pairs_seen"].tolist() == [8, 8, 8]
    assert history["validation_loss"].isna().all()


def test_absolute_training_resumes_exactly_from_intra_fold_checkpoint():
    features = np.arange(12, dtype=np.float32).reshape(12, 1) / 10.0
    targets = np.square(features[:, 0]).astype(np.float32)
    parameters = {"learning_rate": 1e-2, "weight_decay": 1e-4}

    torch.manual_seed(19)
    uninterrupted_model, uninterrupted_history, uninterrupted_loss = train_absolute(
        ScalarLinear(1, 1),
        features,
        targets,
        np.arange(10),
        np.arange(10, 12),
        parameters=parameters,
        maximum_epochs=6,
        minimum_epochs=6,
        patience=10,
        batch_size=3,
        seed=23,
        device=torch.device("cpu"),
    )

    saved_state: dict[str, object] = {}

    def interrupt_after_epoch_two(state):
        saved_state.update(state)
        if int(state["epoch"]) == 2:
            raise RuntimeError("simulated preemption")

    torch.manual_seed(19)
    with np.testing.assert_raises_regex(RuntimeError, "simulated preemption"):
        train_absolute(
            ScalarLinear(1, 1),
            features,
            targets,
            np.arange(10),
            np.arange(10, 12),
            parameters=parameters,
            maximum_epochs=6,
            minimum_epochs=6,
            patience=10,
            batch_size=3,
            seed=23,
            device=torch.device("cpu"),
            checkpoint_callback=interrupt_after_epoch_two,
            checkpoint_interval=2,
        )
    assert int(saved_state["epoch"]) == 2
    assert {"model_state", "optimizer_state", "torch_rng_state", "numpy_rng_state"}.issubset(
        saved_state
    )
    assert {"best_state", "best_loss", "stale"}.issubset(saved_state)

    torch.manual_seed(19)
    resumed_model, resumed_history, resumed_loss = train_absolute(
        ScalarLinear(1, 1),
        features,
        targets,
        np.arange(10),
        np.arange(10, 12),
        parameters=parameters,
        maximum_epochs=6,
        minimum_epochs=6,
        patience=10,
        batch_size=3,
        seed=23,
        device=torch.device("cpu"),
        resume_state=saved_state,
    )
    np.testing.assert_allclose(
        resumed_history[["train_loss", "validation_loss", "pairs_seen"]],
        uninterrupted_history[["train_loss", "validation_loss", "pairs_seen"]],
        rtol=0,
        atol=0,
    )
    assert resumed_loss == uninterrupted_loss
    for resumed, uninterrupted in zip(
        resumed_model.parameters(), uninterrupted_model.parameters()
    ):
        torch.testing.assert_close(resumed, uninterrupted, rtol=0, atol=0)
