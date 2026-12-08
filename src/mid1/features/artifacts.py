"""Sequence-keyed feature arrays, indexes and deterministic provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from mid1.utils import current_git_commit

STANDARD_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
FEATURE_DEFINITION_VERSION = "1"


def canonical_sequence(sequence: str) -> str:
    """Return a validated 100-character construct key with one terminal stop."""
    value = str(sequence)
    if len(value) == 99:
        value += "*"
    if (
        len(value) != 100
        or not value.endswith("*")
        or set(value[:-1]) - STANDARD_AMINO_ACIDS
    ):
        raise ValueError("sequence must be a 99-aa standard construct, optionally plus '*'")
    return value


def sequence_index_checksum(index: pd.DataFrame) -> str:
    """Hash the canonical seq-to-row mapping independently of Parquet encoding."""
    if list(index.columns) == ["seq", "row"]:
        _validate_index(index)
    elif list(index.columns) == ["seq", "parent", "parent_seq", "row"]:
        _validate_parent_index(index)
    else:
        raise ValueError("unrecognised feature key table")
    payload = ",".join(index.columns) + "\n"
    payload += "".join(
        ",".join(str(value) for value in row) + "\n"
        for row in index.itertuples(index=False, name=None)
    )
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def config_checksum(config: Mapping[str, Any]) -> str:
    """Hash a JSON-compatible resolved feature configuration."""
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_feature_artifact(
    output: str | Path,
    sequences: Sequence[str],
    builder: Callable[[Sequence[str]], np.ndarray],
    *,
    backbone: str,
    checkpoint: str,
    config: Mapping[str, Any],
    definition_version: str = FEATURE_DEFINITION_VERSION,
) -> dict[str, Any]:
    """Build and persist one keyed feature, deduplicating sequences by their key."""
    output_path = Path(output)
    if output_path.suffix != ".npy":
        raise ValueError("feature array path must end in .npy")
    canonical = sorted({canonical_sequence(sequence) for sequence in sequences})
    if not canonical:
        raise ValueError("at least one sequence is required")
    index = pd.DataFrame({"seq": canonical, "row": np.arange(len(canonical), dtype=np.int64)})
    array = np.asarray(builder([sequence[:-1] for sequence in canonical]))
    if array.ndim < 2 or array.shape[0] != len(index):
        raise ValueError("feature builder must return an N-by-... array")
    if not np.isfinite(array).all():
        raise ValueError("feature builder returned non-finite values")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    index_path = output_path.with_suffix(".index.parquet")
    sidecar_path = output_path.with_suffix(".json")
    np.save(output_path, array, allow_pickle=False)
    index.to_parquet(index_path, index=False)
    sidecar = {
        "array": output_path.name,
        "backbone": backbone,
        "checkpoint": checkpoint,
        "config_sha256": config_checksum(config),
        "definition_version": str(definition_version),
        "dtype": str(array.dtype),
        "git_commit": current_git_commit(),
        "index": index_path.name,
        "key_class": "seq",
        "row_count": len(index),
        "sequence_count": len(index),
        "sequence_index_sha256": sequence_index_checksum(index),
        "shape": list(array.shape),
    }
    sidecar_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
    _update_manifest(output_path.parent, sidecar_path.name, sidecar)
    return sidecar


def write_parent_feature_artifact(
    output: str | Path,
    requests: pd.DataFrame,
    builder: Callable[[Sequence[str], Sequence[str]], np.ndarray],
    *,
    backbone: str,
    checkpoint: str,
    config: Mapping[str, Any],
    definition_version: str = FEATURE_DEFINITION_VERSION,
) -> dict[str, Any]:
    """Build a feature keyed by sequence and parent identifier with parent provenance."""
    output_path = Path(output)
    if output_path.suffix != ".npy":
        raise ValueError("feature array path must end in .npy")
    index = _canonical_parent_index(requests)
    array = np.asarray(
        builder(index["seq"].str[:-1].tolist(), index["parent_seq"].str[:-1].tolist())
    )
    if array.ndim < 2 or array.shape[0] != len(index):
        raise ValueError("feature builder must return an N-by-... array")
    if not np.isfinite(array).all():
        raise ValueError("feature builder returned non-finite values")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    index_path = output_path.with_suffix(".index.parquet")
    sidecar_path = output_path.with_suffix(".json")
    np.save(output_path, array, allow_pickle=False)
    index.to_parquet(index_path, index=False)
    sidecar = {
        "array": output_path.name,
        "backbone": backbone,
        "checkpoint": checkpoint,
        "config_sha256": config_checksum(config),
        "definition_version": str(definition_version),
        "dtype": str(array.dtype),
        "git_commit": current_git_commit(),
        "index": index_path.name,
        "key_class": "seq_parent",
        "row_count": len(index),
        "sequence_count": int(index["seq"].nunique()),
        "sequence_index_sha256": sequence_index_checksum(index),
        "shape": list(array.shape),
    }
    sidecar_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
    _update_manifest(output_path.parent, sidecar_path.name, sidecar)
    return sidecar


def load_feature(output: str | Path, sequences: Sequence[str]) -> np.ndarray:
    """Join requested sequence keys to an artefact and return rows in request order."""
    output_path = Path(output)
    requested = pd.DataFrame(
        {"request_row": np.arange(len(sequences)), "seq": [canonical_sequence(v) for v in sequences]}
    )
    if requested.empty:
        raise ValueError("at least one requested sequence is required")
    index = pd.read_parquet(output_path.with_suffix(".index.parquet"))
    _validate_index(index)
    joined = requested.merge(index, on="seq", how="left", validate="many_to_one", sort=False)
    if joined["row"].isna().any():
        missing = joined.loc[joined["row"].isna(), "seq"].drop_duplicates().tolist()
        raise KeyError(f"feature artefact lacks {len(missing)} requested sequences: {missing[:3]}")
    joined = joined.sort_values("request_row", kind="stable")
    array = np.load(output_path, mmap_mode="r", allow_pickle=False)
    if len(index) != array.shape[0]:
        raise ValueError("feature array and sequence index have different row counts")
    return np.asarray(array[joined["row"].to_numpy(dtype=np.int64)])


def load_parent_feature(output: str | Path, requests: pd.DataFrame) -> np.ndarray:
    """Join requested sequence-parent keys and verify the stored parent sequence."""
    requested = _canonical_parent_requests(requests)
    output_path = Path(output)
    index = pd.read_parquet(output_path.with_suffix(".index.parquet"))
    _validate_parent_index(index)
    joined = requested.merge(
        index,
        on=["seq", "parent"],
        how="left",
        validate="many_to_one",
        suffixes=("_requested", "_stored"),
        sort=False,
    )
    if joined["row"].isna().any():
        missing = joined.loc[joined["row"].isna(), ["seq", "parent"]].drop_duplicates()
        raise KeyError(f"feature artefact lacks {len(missing)} requested sequence-parent keys")
    mismatch = joined["parent_seq_requested"].ne(joined["parent_seq_stored"])
    if mismatch.any():
        raise ValueError("requested parent sequence disagrees with stored parent provenance")
    joined = joined.sort_values("request_row", kind="stable")
    array = np.load(output_path, mmap_mode="r", allow_pickle=False)
    if len(index) != array.shape[0]:
        raise ValueError("feature array and key index have different row counts")
    return np.asarray(array[joined["row"].to_numpy(dtype=np.int64)])


def assert_shared_sequence_coverage(
    independent_output: str | Path, parent_relative_output: str | Path
) -> None:
    """Assert seq-keyed and parent-keyed artefacts cover the same sequence set."""
    independent = pd.read_parquet(Path(independent_output).with_suffix(".index.parquet"))
    relative = pd.read_parquet(Path(parent_relative_output).with_suffix(".index.parquet"))
    _validate_index(independent)
    _validate_parent_index(relative)
    independent_sequences = set(independent["seq"])
    relative_sequences = set(relative["seq"])
    if independent_sequences != relative_sequences:
        missing_relative = independent_sequences - relative_sequences
        missing_independent = relative_sequences - independent_sequences
        raise ValueError(
            "key classes disagree on sequence coverage: "
            f"{len(missing_relative)} lack parent-relative rows; "
            f"{len(missing_independent)} lack parent-independent rows"
        )


def _validate_index(index: pd.DataFrame) -> None:
    if list(index.columns) != ["seq", "row"]:
        raise ValueError("sequence index must contain exactly seq and row")
    if index["seq"].duplicated().any() or index["row"].duplicated().any():
        raise ValueError("sequence index keys and rows must be unique")
    if index["seq"].map(canonical_sequence).ne(index["seq"]).any():
        raise ValueError("sequence index contains a non-canonical key")
    expected = np.arange(len(index), dtype=np.int64)
    if not np.array_equal(index["row"].to_numpy(), expected):
        raise ValueError("sequence index rows must be contiguous and array-aligned")


def _canonical_parent_requests(requests: pd.DataFrame) -> pd.DataFrame:
    required = ["seq", "parent", "parent_seq"]
    missing = [column for column in required if column not in requests]
    if missing:
        raise ValueError(f"parent-relative requests lack columns: {missing}")
    values = requests.loc[:, required].copy()
    values.insert(0, "request_row", np.arange(len(values), dtype=np.int64))
    values["seq"] = values["seq"].map(canonical_sequence)
    values["parent_seq"] = values["parent_seq"].map(canonical_sequence)
    if values["parent"].isna().any() or values["parent"].astype(str).str.strip().eq("").any():
        raise ValueError("parent identifiers must be non-empty")
    values["parent"] = values["parent"].astype(str)
    return values


def _canonical_parent_index(requests: pd.DataFrame) -> pd.DataFrame:
    values = _canonical_parent_requests(requests).drop(columns="request_row")
    if values.groupby("parent", sort=False)["parent_seq"].nunique().gt(1).any():
        raise ValueError("one parent identifier maps to multiple parent sequences")
    if values.groupby(["seq", "parent"], sort=False)["parent_seq"].nunique().gt(1).any():
        raise ValueError("one sequence-parent key maps to conflicting parent sequences")
    values = values.drop_duplicates(["seq", "parent"]).sort_values(
        ["seq", "parent"], kind="stable"
    )
    values["row"] = np.arange(len(values), dtype=np.int64)
    return values.reset_index(drop=True)


def _validate_parent_index(index: pd.DataFrame) -> None:
    if list(index.columns) != ["seq", "parent", "parent_seq", "row"]:
        raise ValueError("parent-relative index must contain seq, parent, parent_seq, row")
    if index.duplicated(["seq", "parent"]).any() or index["row"].duplicated().any():
        raise ValueError("parent-relative keys and rows must be unique")
    if index["seq"].map(canonical_sequence).ne(index["seq"]).any():
        raise ValueError("parent-relative index contains a non-canonical sequence")
    if index["parent_seq"].map(canonical_sequence).ne(index["parent_seq"]).any():
        raise ValueError("parent-relative index contains a non-canonical parent sequence")
    if index.groupby("parent")["parent_seq"].nunique().gt(1).any():
        raise ValueError("one parent identifier maps to multiple parent sequences")
    if not np.array_equal(index["row"].to_numpy(), np.arange(len(index), dtype=np.int64)):
        raise ValueError("parent-relative index rows must be contiguous and array-aligned")


def _update_manifest(directory: Path, name: str, sidecar: Mapping[str, Any]) -> None:
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {"artefacts": {}}
    manifest["artefacts"][name] = dict(sidecar)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
