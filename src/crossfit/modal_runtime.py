"""Managed one-session execution rules adapted from Interpretable_PLM CROSSFIT."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Sequence


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of one staged input or output."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_script(repo_root: str | Path, script: str, arguments: Sequence[str] = ()) -> None:
    """Run one staged entrypoint synchronously inside the resident GPU container."""
    repository = Path(repo_root)
    command = [sys.executable, str(repository / "scripts" / script), *map(str, arguments)]
    environment = os.environ.copy()
    python_path = [str(repository / "src")]
    if environment.get("PYTHONPATH"):
        python_path.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(python_path)
    subprocess.run(command, cwd=repository, env=environment, check=True)


def attach_artifact_volume(repo_root: str | Path, volume_root: str | Path) -> Path:
    """Attach data/features to persistent storage without copying legacy arrays."""
    repository = Path(repo_root)
    persistent = Path(volume_root) / "features"
    persistent.mkdir(parents=True, exist_ok=True)
    local = repository / "data" / "features"
    local.parent.mkdir(parents=True, exist_ok=True)
    if local.is_symlink():
        if local.resolve() != persistent.resolve():
            raise RuntimeError("data/features points at an unexpected location")
    elif local.exists():
        if any(local.iterdir()):
            raise RuntimeError("runtime source unexpectedly contains feature artefacts")
        local.rmdir()
        local.symlink_to(persistent, target_is_directory=True)
    else:
        local.symlink_to(persistent, target_is_directory=True)
    return persistent


def runtime_provenance(device: str) -> dict[str, object]:
    """Capture the resolved runtime, packages and GPU used by the Modal session."""
    import torch

    return {
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": os.environ.get("MID1_GIT_COMMIT"),
        "packages": subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], text=True
        ).splitlines(),
    }


def write_session_manifest(
    path: str | Path, *, inputs: Sequence[Path], outputs: Sequence[Path], device: str
) -> None:
    """Persist content hashes and runtime provenance for one completed session."""
    manifest = {
        "inputs": [
            {"path": str(item), "sha256": sha256_file(item), "bytes": item.stat().st_size}
            for item in inputs
        ],
        "outputs": [
            {"path": str(item), "sha256": sha256_file(item), "bytes": item.stat().st_size}
            for item in outputs
        ],
        "runtime": runtime_provenance(device),
    }
    Path(path).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
