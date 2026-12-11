import pandas as pd
import pytest
import torch

from mid1.benchmark import validate_neural_config
from mid1.models.baselines import assert_interior_ridge_alpha
from mid1.run_cache import (
    feature_content_hash,
    load_phase_checkpoint,
    phase_checkpoint_writer,
    read_work_unit,
    work_unit_identity,
    write_work_unit,
)


def test_phase_checkpoint_is_atomic_persisted_and_resumable(tmp_path):
    checkpoint = tmp_path / "selection.pt"
    commits = []
    phase_checkpoint_writer(checkpoint, lambda: commits.append("commit"))(
        {"epoch": 20, "model_state": {"weight": torch.tensor([1.0])}}
    )
    loaded = load_phase_checkpoint(
        checkpoint, device=torch.device("cpu"), force=False
    )
    assert commits == ["commit"]
    assert loaded is not None
    assert loaded["epoch"] == 20
    assert torch.equal(loaded["model_state"]["weight"], torch.tensor([1.0]))
    assert load_phase_checkpoint(
        checkpoint, device=torch.device("cpu"), force=True
    ) is None


def test_work_unit_cache_is_content_addressed_and_round_trips(tmp_path):
    feature = tmp_path / "feature.npy"
    feature.write_bytes(b"first feature content")
    first_hash = feature_content_hash([feature])
    identity = work_unit_identity(
        "arm5", "r3", 2,
        hyperparameters={"learning_rate": 0.001},
        feature_hash=first_hash,
        split_seed=44,
    )
    predictions = pd.DataFrame(
        {"seq": ["AAA*"], "fitness_average": [1.25], "prediction": [1.0]}
    )
    path = write_work_unit(
        tmp_path / "cache",
        identity,
        predictions,
        selected_hyperparameters={"learning_rate": 0.001},
        selected_epoch=71,
        fitted_metrics={"validation_loss": 0.5},
    )
    loaded = read_work_unit(tmp_path / "cache", identity)
    assert path.name == f"{identity.key}.parquet"
    assert loaded is not None
    assert loaded.loc[0, "cache_key"] == identity.key
    assert loaded.loc[0, "selected_epoch"] == 71

    feature.write_bytes(b"changed feature content")
    changed = work_unit_identity(
        "arm5", "r3", 2,
        hyperparameters={"learning_rate": 0.001},
        feature_hash=feature_content_hash([feature]),
        split_seed=44,
    )
    assert changed.key != identity.key
    assert read_work_unit(tmp_path / "cache", changed) is None


def test_neural_config_rejects_silently_unused_keys():
    neural = {
        "batch_size": 32,
        "maximum_epochs": 200,
        "minimum_epochs": 50,
        "patience": 10,
        "pair_epoch_fraction": 0.02,
        "grid": [{}],
        "mlp_grid_extension": [{"learning_rate": 0.001}],
        "ct_grid": [{}],
    }
    validate_neural_config({"neural": neural})
    with pytest.raises(ValueError, match="unused: typo"):
        validate_neural_config({"neural": {**neural, "typo": True}})


def test_ridge_alpha_must_be_interior():
    assert_interior_ridge_alpha(10.0, [1.0, 10.0, 100.0])
    with pytest.raises(AssertionError, match="grid boundary"):
        assert_interior_ridge_alpha(100.0, [1.0, 10.0, 100.0])
