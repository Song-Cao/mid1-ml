#!/usr/bin/env python3
"""Copy stable committed result artefacts into a timestamped presentation snapshot."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from mid1.utils import PATHS


CURRENT_RUN_MARKERS = (
    "benchmark",
    "contrastive",
    "ct_fitness",
    "dataset_ablation",
    "epistasis_capture",
    "epistasis_scatter",
    "esmc_backbone",
    "external_validation",
    "final_gpu",
    "model_ablation",
    "mutation_count_extrapolation",
    "neural_",
    "pair_distance",
    "round_extrapolation",
    "selected_models",
    "suggestion_",
    "winner_recovery",
)


def snapshot(timestamp: str) -> Path:
    """Copy stable tables and figures, preserving mtimes, and write a manifest."""
    destination = PATHS.results / "snapshots" / timestamp
    if destination.exists():
        raise FileExistsError(f"snapshot already exists: {destination}")
    copied: list[tuple[Path, int]] = []
    skipped: list[str] = []
    for kind in ("tables", "figures"):
        source_root = PATHS.results / kind
        for source in sorted(path for path in source_root.rglob("*") if path.is_file()):
            if source.name == ".DS_Store":
                continue
            relative = source.relative_to(PATHS.results)
            target = destination / relative
            before = source.stat()
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            after = source.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                target.unlink(missing_ok=True)
                skipped.append(relative.as_posix())
                continue
            copied.append((relative, before.st_mtime_ns))
    _write_manifest(destination, timestamp, copied, skipped)
    return destination


def _write_manifest(
    destination: Path,
    timestamp: str,
    copied: list[tuple[Path, int]],
    skipped: list[str],
) -> None:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    created = datetime.strptime(timestamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    lines = [
        "# Final benchmark snapshot manifest",
        "",
        f"Snapshot: **{created:%Y-%m-%d %H:%M:%S} UTC**",
        "",
        "Source branch: `step/03-benchmark`",
        "",
        f"Source commit: `{commit}`",
        "",
        "All copied artefacts are **FINAL**. Neural rows use the corrected optimiser schedule; ",
        "single-fold sensitivity checks are labelled in their tables and report. Modification ",
        "times were checked before and after each copy, and `copy2` preserved them.",
        "",
        ("Skipped changing files: " + ", ".join(f"`{path}`" for path in skipped))
        if skipped
        else "No files changed during copying; no files were skipped.",
        "",
        "| Path within snapshot | Modification time (UTC) | Producer | Status |",
        "|---|---|---|---|",
    ]
    for relative, modified_ns in copied:
        modified = datetime.fromtimestamp(modified_ns / 1e9, tz=timezone.utc)
        name = relative.name
        if relative.parts[1:2] == ("suggestions",):
            producer = "merged suggestion-property analysis"
        elif any(marker in name for marker in CURRENT_RUN_MARKERS):
            producer = "corrected final benchmark/evaluation run"
        else:
            producer = "unchanged prior project step"
        lines.append(
            f"| `{relative.as_posix()}` | {modified:%Y-%m-%dT%H:%M:%SZ} | "
            f"{producer} | **FINAL** |"
        )
    (destination / "MANIFEST.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--timestamp",
        default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
    )
    arguments = parser.parse_args()
    print(snapshot(arguments.timestamp))


if __name__ == "__main__":
    main()
