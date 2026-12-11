#!/usr/bin/env python3
"""Summarize keyed features and relate zero-shot scores to fitness."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from mid1.features.artifacts import load_parent_feature
from mid1.features.pipeline import load_feature_records
from mid1.utils import PATHS


def _array_statistics(path: Path) -> dict[str, float]:
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    count = 0
    total = 0.0
    total_square = 0.0
    minimum = np.inf
    maximum = -np.inf
    for start in range(0, len(array), 64):
        values = np.asarray(array[start : start + 64], dtype=np.float64)
        count += values.size
        total += values.sum()
        total_square += np.square(values).sum()
        minimum = min(minimum, float(values.min()))
        maximum = max(maximum, float(values.max()))
    mean = total / count
    variance = max(0.0, total_square / count - mean * mean)
    return {"mean": mean, "std": variance**0.5, "min": minimum, "max": maximum}


def feature_summary(records: pd.DataFrame) -> pd.DataFrame:
    """Report dimensions, key coverage and basic unscaled distribution statistics."""
    manifest = json.loads((PATHS.features / "manifest.json").read_text())
    rows = []
    for sidecar_name, sidecar in sorted(manifest["artefacts"].items()):
        array_path = PATHS.features / str(sidecar["array"])
        index = pd.read_parquet(PATHS.features / str(sidecar["index"]))
        expected_keys = 4428 if sidecar["key_class"] == "seq" else 4514
        rows.append(
            {
                "feature": array_path.stem,
                "key_class": sidecar["key_class"],
                "dtype": sidecar["dtype"],
                "shape_per_row": "x".join(map(str, sidecar["shape"][1:])),
                "rows": len(index),
                "sequences_covered": index["seq"].nunique(),
                "missing_count": expected_keys - len(index),
                **_array_statistics(array_path),
            }
        )
    return pd.DataFrame(rows)


def zero_shot_scores(records: pd.DataFrame) -> pd.DataFrame:
    """Join every parent-relative zero-shot score to its sequence-parent record."""
    requests = records[["seq", "parent", "parent_seq"]]
    output = records[
        ["seq", "round_id", "parent", "parent_seq", "fitness_average", "fitness_std"]
    ].copy()
    artefacts = {
        "pll_esm2": "pll_esm2.npy",
        "pll_esmc": "pll_esmc.npy",
        "if_loglik": "if_loglik_ligandmpnn.npy",
        "if_loglik_no_ts": "if_loglik_ligandmpnn_no_ts.npy",
        "if_loglik_proteinmpnn": "if_loglik_proteinmpnn.npy",
    }
    for column, filename in artefacts.items():
        output[column] = load_parent_feature(PATHS.features / filename, requests)[:, 0]
    output["ddg_thermompnn"] = np.nan
    output["score_convention"] = "variant minus named parent"
    return output


def plot_zero_shot(scores: pd.DataFrame, destination: Path, round_id: str) -> None:
    """Plot parent-relative scores against fitness with within-round Spearman values."""
    selected = scores[scores["round_id"].eq(round_id)]
    columns = [
        "pll_esm2",
        "pll_esmc",
        "if_loglik",
        "if_loglik_no_ts",
        "if_loglik_proteinmpnn",
    ]
    figure, axes = plt.subplots(2, 3, figsize=(12, 7))
    for axis, column in zip(axes.flat, columns):
        values = selected[[column, "fitness_average"]].dropna()
        rho = float(spearmanr(values[column], values["fitness_average"])[0])
        axis.scatter(values[column], values["fitness_average"], s=8, alpha=0.35)
        axis.set_title(f"{column}; Spearman={rho:.3f}")
        axis.set_xlabel(f"{column} (variant - parent)")
        axis.set_ylabel("fitness_average")
    axes.flat[-1].axis("off")
    figure.suptitle(f"Zero-shot scores versus fitness: {round_id}")
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def main() -> None:
    records = load_feature_records(PATHS.processed)
    tables = PATHS.results / "tables"
    figures = PATHS.results / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    summary = feature_summary(records)
    scores = zero_shot_scores(records)
    summary.to_csv(tables / "feature_summary.csv", index=False)
    scores.to_csv(tables / "zero_shot_scores.csv", index=False)
    for round_id in ("r1", "r2", "r3"):
        plot_zero_shot(scores, figures / f"zero_shot_vs_fitness_{round_id}.png", round_id)


if __name__ == "__main__":
    main()
