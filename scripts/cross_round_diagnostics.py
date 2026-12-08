#!/usr/bin/env python3
"""Generate section-5 cross-round evidence without fitting an alignment."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mid1.cross_round import (
    cross_sort_consistency,
    pairwise_cross_round_diagnostics,
    reference_ladder,
    shared_variant_table,
)
from mid1.schema import adapt_legacy
from mid1.utils import PATHS, load_config

ROUND_IDS = ("r1", "r2", "r3")
ROUND_PAIRS = (("r1", "r2"), ("r2", "r3"), ("r1", "r3"))


def _write_table(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.12g", line_terminator="\n")


def _load_rounds() -> Dict[str, pd.DataFrame]:
    return {
        round_id: adapt_legacy(
            pd.read_csv(PATHS.processed / f"variant_data_unfiltered_{round_id}.csv")
        )
        for round_id in ROUND_IDS
    }


def _plot_shared(
    shared: pd.DataFrame, diagnostics: pd.DataFrame, destination: Path
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for axis, (left, right) in zip(axes, ROUND_PAIRS):
        columns = [f"fitness_average_{left}", f"fitness_average_{right}"]
        pair = shared.dropna(subset=columns)
        x = pair[columns[0]].to_numpy(float)
        y = pair[columns[1]].to_numpy(float)
        xerr = pair[f"fitness_std_{left}"].to_numpy(float)
        yerr = pair[f"fitness_std_{right}"].to_numpy(float)
        axis.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="o", markersize=3, alpha=0.5)
        summary = diagnostics.loc[
            diagnostics["round_left"].eq(left) & diagnostics["round_right"].eq(right)
        ].iloc[0]
        if summary["status"] == "ok":
            line_x = np.linspace(x.min(), x.max(), 100)
            line_y = summary["deming_intercept"] + summary["deming_slope"] * line_x
            axis.plot(line_x, line_y, "r-", label="Deming")
            identity_low = min(x.min(), y.min())
            identity_high = max(x.max(), y.max())
            axis.plot([identity_low, identity_high], [identity_low, identity_high], "k--", label="Identity")
            title = (
                f"n={len(pair)}, slope={summary['deming_slope']:.2f}\n"
                f"95% CI [{summary['deming_slope_ci_low']:.2f}, "
                f"{summary['deming_slope_ci_high']:.2f}]; "
                f"width={summary['ci_width']:.2f}\ninsufficient power"
            )
            axis.legend(fontsize=8)
        else:
            title = f"n={len(pair)}; insufficient for fit"
        axis.set(xlabel=f"{left} fitness", ylabel=f"{right} fitness", title=title)
    figure.suptitle("Pre-noise full-length variants; fitness_estimable=True")
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def _plot_distributions(round_frames: Mapping[str, pd.DataFrame], destination: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 5))
    for round_id in ROUND_IDS:
        values = round_frames[round_id].loc[
            round_frames[round_id]["fitness_estimable"], "fitness_average"
        ]
        axis.hist(values, bins=40, density=True, histtype="step", linewidth=1.5, label=round_id)
    axis.set(
        xlabel="Fitness average",
        ylabel="Density",
        title="Pre-noise full-length variants; fitness_estimable=True",
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def main() -> None:
    """Write standing cross-round and cross-sort diagnostic results."""

    config = load_config("configs/data.yaml")
    diagnostics_config = config["diagnostics"]
    seed = int(config["seed"])
    rounds = _load_rounds()
    shared = shared_variant_table(rounds)
    pairwise = pairwise_cross_round_diagnostics(
        shared,
        bootstrap_iterations=int(diagnostics_config["bootstrap_iterations"]),
        confidence_level=float(diagnostics_config["confidence_level"]),
        error_variance_ratio=float(diagnostics_config["deming_error_variance_ratio"]),
        seed=seed,
    )
    consistency = cross_sort_consistency(
        rounds,
        bootstrap_iterations=int(diagnostics_config["bootstrap_iterations"]),
        confidence_level=float(diagnostics_config["confidence_level"]),
        seed=seed,
    )
    ladder = reference_ladder(rounds)
    tables = PATHS.results / "tables"
    figures = PATHS.results / "figures"
    _write_table(shared, tables / "cross_round_shared_variants.csv")
    _write_table(pairwise, tables / "cross_round_pairwise_diagnostics.csv")
    _write_table(ladder, tables / "cross_round_reference_ladder.csv")
    _write_table(consistency, tables / "cross_sort_consistency.csv")
    _plot_shared(shared, pairwise, figures / "cross_round_shared_scatter.png")
    _plot_distributions(rounds, figures / "fitness_distribution_by_round.png")


if __name__ == "__main__":
    main()
