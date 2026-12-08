"""Configuration, path, seeding and run-manifest helpers for MID1 workflows."""

from __future__ import annotations

import json
import os
import platform
import random
import re
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = PROJECT_ROOT / "configs"
_ENVIRONMENT_VARIABLE = "MID1_ENVIRONMENT"
_VALID_ENVIRONMENTS = ("local", "colab", "modal")


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved raw, processed, feature and result directory roots."""

    raw: Path
    processed: Path
    features: Path
    results: Path


def detect_environment(environ: Optional[Mapping[str, str]] = None) -> str:
    """Detect ``local``, ``colab`` or ``modal``, with ``MID1_ENVIRONMENT`` as override."""

    variables = os.environ if environ is None else environ
    override = variables.get(_ENVIRONMENT_VARIABLE)
    if override is not None:
        if override not in _VALID_ENVIRONMENTS:
            choices = ", ".join(_VALID_ENVIRONMENTS)
            raise ValueError(f"{_ENVIRONMENT_VARIABLE} must be one of {choices}")
        return override
    if "MODAL_TASK_ID" in variables or "MODAL_ENVIRONMENT" in variables:
        return "modal"
    if "COLAB_RELEASE_TAG" in variables or "COLAB_GPU" in variables:
        return "colab"
    return "local"


def load_config(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML mapping from an absolute path or a path relative to the project root."""

    config_path = Path(path).expanduser()
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration must contain a top-level mapping: {config_path}")
    return loaded


def resolve_paths(
    environment: Optional[str] = None,
    *,
    config_path: Union[str, Path] = "configs/paths.yaml",
    project_root: Optional[Path] = None,
) -> ProjectPaths:
    """Resolve the four configured roots for one runtime environment."""

    selected_environment = detect_environment() if environment is None else environment
    if selected_environment not in _VALID_ENVIRONMENTS:
        choices = ", ".join(_VALID_ENVIRONMENTS)
        raise ValueError(f"Environment must be one of {choices}")
    config = load_config(config_path)
    environments = config.get("environments")
    if not isinstance(environments, dict) or selected_environment not in environments:
        raise ValueError(f"No paths configured for environment {selected_environment!r}")
    selected = environments[selected_environment]
    if not isinstance(selected, dict):
        raise ValueError(f"Paths for {selected_environment!r} must be a mapping")
    required = ("raw", "processed", "features", "results")
    missing = [name for name in required if name not in selected]
    if missing:
        raise ValueError("Missing configured path roots: " + ", ".join(missing))

    root = PROJECT_ROOT if project_root is None else project_root
    resolved = {
        name: _resolve_path_value(selected[name], project_root=root) for name in required
    }
    return ProjectPaths(**resolved)


def seed_everything(seed: int, *, deterministic_torch: bool = True) -> None:
    """Seed Python, NumPy and, when installed, PyTorch with one explicit integer seed."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False


def create_run_directory(
    label: str,
    *,
    results_root: Optional[Path] = None,
    timestamp: Optional[datetime] = None,
) -> Path:
    """Create ``results/runs/<UTC timestamp>_<label>`` for persisted run artefacts."""

    if re.fullmatch(r"[a-z0-9][a-z0-9_-]*", label) is None:
        raise ValueError("Run label must use lowercase letters, digits, hyphens, or underscores")
    instant = datetime.now(timezone.utc) if timestamp is None else timestamp
    if instant.tzinfo is None:
        raise ValueError("Run timestamp must be timezone-aware")
    run_name = f"{instant.astimezone(timezone.utc):%Y%m%dT%H%M%SZ}_{label}"
    root = PATHS.results if results_root is None else results_root
    run_directory = root / "runs" / run_name
    run_directory.mkdir(parents=True, exist_ok=False)
    return run_directory


def current_git_commit(project_root: Optional[Path] = None) -> Optional[str]:
    """Return the current commit hash, or ``None`` when the project is not a Git worktree."""

    supplied = os.environ.get("MID1_GIT_COMMIT")
    if supplied:
        return supplied

    root = PROJECT_ROOT if project_root is None else project_root
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def build_run_manifest(
    *,
    config: Mapping[str, Any],
    seed: int,
    device: str,
    wall_clock_seconds: float,
    git_commit: Optional[str] = None,
    created_at: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Build JSON-ready run provenance with seconds, device, seed, config and commit."""

    if seed < 0:
        raise ValueError("seed must be non-negative")
    if wall_clock_seconds < 0:
        raise ValueError("wall_clock_seconds must be non-negative")
    instant = datetime.now(timezone.utc) if created_at is None else created_at
    if instant.tzinfo is None:
        raise ValueError("created_at must be timezone-aware")
    commit = current_git_commit() if git_commit is None else git_commit
    return {
        "created_at": instant.astimezone(timezone.utc).isoformat(),
        "seed": seed,
        "git_commit": commit,
        "wall_clock_seconds": float(wall_clock_seconds),
        "device": device,
        "environment": RUNTIME_ENVIRONMENT,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "config": _json_ready(dict(config)),
    }


def write_run_manifest(run_directory: Path, manifest: Mapping[str, Any]) -> Path:
    """Write a deterministic UTF-8 ``manifest.json`` inside a run directory."""

    run_directory.mkdir(parents=True, exist_ok=True)
    destination = run_directory / "manifest.json"
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(_json_ready(dict(manifest)), handle, indent=2, sort_keys=True)
        handle.write("\n")
    return destination


def _resolve_path_value(value: object, *, project_root: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Configured paths must be non-empty strings")
    expanded = Path(os.path.expandvars(value)).expanduser()
    return expanded.resolve() if expanded.is_absolute() else (project_root / expanded).resolve()


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if hasattr(value, "__dataclass_fields__"):
        return _json_ready(asdict(value))
    return value


RUNTIME_ENVIRONMENT = detect_environment()
PATHS = resolve_paths(RUNTIME_ENVIRONMENT)


__all__ = [
    "CONFIG_ROOT",
    "PATHS",
    "PROJECT_ROOT",
    "RUNTIME_ENVIRONMENT",
    "ProjectPaths",
    "build_run_manifest",
    "create_run_directory",
    "current_git_commit",
    "detect_environment",
    "load_config",
    "resolve_paths",
    "seed_everything",
    "write_run_manifest",
]
