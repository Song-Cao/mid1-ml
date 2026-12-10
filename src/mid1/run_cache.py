"""Content-addressed persistence for independently fitted benchmark folds."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import pandas as pd
import torch


@dataclass(frozen=True)
class CacheIdentity:
    """Identity of one independently fitted arm-round-fold work unit."""

    arm: str
    round_id: str
    fold: int
    config_hash: str

    @property
    def key(self) -> str:
        """Return a filesystem-safe, human-readable cache key."""
        return f"{self.arm}__{self.round_id}__fold{self.fold}__{self.config_hash}"


def sha256_file(path: str | Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Return the SHA-256 digest of one feature file without loading it in memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def feature_content_hash(paths: Sequence[str | Path]) -> str:
    """Hash feature-file names and content hashes in a stable order."""
    entries = [
        {"name": Path(path).name, "sha256": sha256_file(path)}
        for path in sorted((Path(path) for path in paths), key=lambda value: value.name)
    ]
    return _hash_json(entries)


def work_unit_identity(
    arm: str,
    round_id: str,
    fold: int,
    *,
    hyperparameters: Mapping[str, Any],
    feature_hash: str,
    split_seed: int,
) -> CacheIdentity:
    """Build a cache identity covering parameters, feature content, and split seed."""
    config_hash = _hash_json(
        {
            "hyperparameters": dict(hyperparameters),
            "feature_hash": feature_hash,
            "split_seed": int(split_seed),
        }
    )
    return CacheIdentity(arm, round_id, int(fold), config_hash)


def cache_path(cache_root: str | Path, identity: CacheIdentity) -> Path:
    """Return the parquet path for a work-unit cache identity."""
    return Path(cache_root) / f"{identity.key}.parquet"


def write_work_unit(
    cache_root: str | Path,
    identity: CacheIdentity,
    predictions: pd.DataFrame,
    *,
    selected_hyperparameters: Mapping[str, Any],
    selected_epoch: int | None,
    fitted_metrics: Mapping[str, Any],
) -> Path:
    """Atomically persist OOF predictions, labels, selection, and fitted metrics."""
    required = {"seq", "fitness_average", "prediction"}
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError("cache predictions missing columns: " + ", ".join(missing))
    root = Path(cache_root)
    root.mkdir(parents=True, exist_ok=True)
    destination = cache_path(root, identity)
    table = predictions.copy()
    table["arm"] = identity.arm
    table["round_id"] = identity.round_id
    table["fold"] = identity.fold
    table["config_hash"] = identity.config_hash
    table["cache_key"] = identity.key
    table["selected_hyperparameters"] = _json_text(selected_hyperparameters)
    table["selected_epoch"] = selected_epoch
    table["fitted_metrics"] = _json_text(fitted_metrics)
    temporary = destination.with_suffix(f".tmp-{os.getpid()}.parquet")
    table.to_parquet(temporary, index=False)
    os.replace(temporary, destination)
    return destination


def read_work_unit(cache_root: str | Path, identity: CacheIdentity) -> pd.DataFrame | None:
    """Load a matching completed work unit, or return ``None`` when absent."""
    source = cache_path(cache_root, identity)
    if not source.exists():
        return None
    table = pd.read_parquet(source)
    if table.empty:
        raise ValueError(f"empty work-unit cache: {source}")
    expected = {
        "arm": identity.arm,
        "round_id": identity.round_id,
        "fold": identity.fold,
        "config_hash": identity.config_hash,
        "cache_key": identity.key,
    }
    for column, value in expected.items():
        if column not in table or not table[column].eq(value).all():
            raise ValueError(f"cache identity mismatch in {source}: {column}")
    return table


def load_phase_checkpoint(
    path: str | Path, *, device: torch.device, force: bool
) -> Mapping[str, object] | None:
    """Load one resumable intra-fold training phase checkpoint."""
    source = Path(path)
    if force or not source.exists():
        return None
    print(f"resuming phase checkpoint: {source.name}", flush=True)
    state = torch.load(source, map_location=device, weights_only=False)
    if not isinstance(state, dict):
        raise ValueError(f"invalid phase checkpoint: {source}")
    return state


def phase_checkpoint_writer(
    path: str | Path, persist: Callable[[], None] | None
) -> Callable[[Mapping[str, object]], None]:
    """Return an atomic writer that immediately persists a training phase."""
    destination = Path(path)

    def write(state: Mapping[str, object]) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(f".tmp-{os.getpid()}.pt")
        torch.save(dict(state), temporary)
        os.replace(temporary, destination)
        if persist is not None:
            persist()

    return write


def _hash_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _json_text(value: Mapping[str, Any]) -> str:
    return json.dumps(dict(value), sort_keys=True, separators=(",", ":"), default=str)


__all__ = [
    "CacheIdentity",
    "cache_path",
    "feature_content_hash",
    "load_phase_checkpoint",
    "phase_checkpoint_writer",
    "read_work_unit",
    "sha256_file",
    "work_unit_identity",
    "write_work_unit",
]
