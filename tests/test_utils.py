import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from mid1.utils import (
    build_run_manifest,
    create_run_directory,
    current_git_commit,
    detect_environment,
    load_config,
    resolve_paths,
    seed_everything,
    write_run_manifest,
)


def test_detect_environment_and_override() -> None:
    assert detect_environment({}) == "local"
    assert detect_environment({"COLAB_RELEASE_TAG": "release"}) == "colab"
    assert detect_environment({"MODAL_TASK_ID": "task"}) == "modal"
    assert detect_environment({"MID1_ENVIRONMENT": "modal"}) == "modal"
    with pytest.raises(ValueError, match="MID1_ENVIRONMENT"):
        detect_environment({"MID1_ENVIRONMENT": "cluster"})


def test_repository_configs_load_and_paths_resolve_inside_project() -> None:
    data_config = load_config("configs/data.yaml")
    assert data_config["seed"] == 42
    assert data_config["filters"]["noise_iqr_coefficient"] == 1.0

    paths = resolve_paths("local")
    assert paths.raw.name == "Mid1"
    assert paths.processed.parts[-2:] == ("data", "processed")
    assert paths.features.parts[-2:] == ("data", "features")
    assert paths.results.name == "results"


def test_resolve_paths_uses_selected_environment_and_project_root(tmp_path: Path) -> None:
    config = tmp_path / "paths.yaml"
    config.write_text(
        """
environments:
  local:
    raw: raw-input
    processed: data/processed
    features: data/features
    results: results
  colab:
    raw: /content/raw
    processed: data/processed
    features: data/features
    results: results
  modal:
    raw: /mnt/raw
    processed: data/processed
    features: data/features
    results: results
""".lstrip(),
        encoding="utf-8",
    )
    root = tmp_path / "project"
    paths = resolve_paths("local", config_path=config, project_root=root)
    assert paths.raw == (root / "raw-input").resolve()
    assert paths.results == (root / "results").resolve()


def test_seed_everything_repeats_python_and_numpy_draws() -> None:
    seed_everything(17)
    first = (random.random(), np.random.random())
    seed_everything(17)
    second = (random.random(), np.random.random())
    assert first == second
    with pytest.raises(ValueError, match="non-negative integer"):
        seed_everything(-1)


def test_run_directory_and_manifest_are_persisted(tmp_path: Path) -> None:
    instant = datetime(2026, 12, 7, 12, 30, tzinfo=timezone.utc)
    run_directory = create_run_directory(
        "foundation_test", results_root=tmp_path, timestamp=instant
    )
    assert run_directory.name == "20261207T123000Z_foundation_test"

    manifest = build_run_manifest(
        config={"path": Path("data/processed"), "value": np.int64(3)},
        seed=42,
        device="cpu",
        wall_clock_seconds=1.5,
        git_commit="abc123",
        created_at=instant,
    )
    destination = write_run_manifest(run_directory, manifest)
    persisted = json.loads(destination.read_text(encoding="utf-8"))
    assert persisted["git_commit"] == "abc123"
    assert persisted["config"] == {"path": "data/processed", "value": 3}
    assert persisted["created_at"] == "2026-12-07T12:30:00+00:00"


def test_current_git_commit_returns_none_outside_worktree(tmp_path: Path) -> None:
    assert current_git_commit(tmp_path) is None
