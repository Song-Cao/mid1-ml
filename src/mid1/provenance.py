"""Deterministic provenance fingerprints for large raw sequencing inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from .utils import current_git_commit

EDGE_BYTES = 1024 * 1024


def fingerprint_raw_input(path: Path, *, row_count: int, round_id: str) -> Dict[str, Any]:
    """Fingerprint the first/last 1 MiB and byte length of one large raw input."""

    resolved = path.expanduser().resolve()
    stat = resolved.stat()
    with resolved.open("rb") as handle:
        first = handle.read(EDGE_BYTES)
        if stat.st_size > EDGE_BYTES:
            handle.seek(max(0, stat.st_size - EDGE_BYTES))
            last = handle.read(EDGE_BYTES)
        else:
            last = first
    digest = hashlib.sha256()
    digest.update(first)
    digest.update(last)
    digest.update(str(stat.st_size).encode("ascii"))
    return {
        "round_id": round_id,
        "absolute_path": str(resolved),
        "size_bytes": stat.st_size,
        "modification_time_ns": stat.st_mtime_ns,
        "row_count": int(row_count),
        "edge_sha256": digest.hexdigest(),
        "hash_scheme": "sha256(first_1MiB || last_1MiB || decimal_size_bytes)",
    }


def write_preprocessing_manifest(
    raw_inputs: Sequence[Mapping[str, object]],
    *,
    config: Mapping[str, object],
    destination: Path,
) -> Path:
    """Write resolved config, git commit and ordered raw-input fingerprints as JSON."""

    fingerprints = [
        fingerprint_raw_input(
            Path(str(item["path"])),
            row_count=int(item["row_count"]),
            round_id=str(item["round_id"]),
        )
        for item in raw_inputs
    ]
    manifest = {
        "schema_version": 1,
        "git_commit": current_git_commit(),
        "config": dict(config),
        "raw_inputs": fingerprints,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return destination


__all__ = ["EDGE_BYTES", "fingerprint_raw_input", "write_preprocessing_manifest"]
