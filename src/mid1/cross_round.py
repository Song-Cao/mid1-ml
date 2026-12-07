"""Cross-round and cross-sort fitness diagnostics without alignment."""

from __future__ import annotations

from typing import Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .numbering import REFERENCE_SEQUENCES, reference_sequence

ROUND_IDS = ("r1", "r2", "r3")


def deming_regression(
    x: Sequence[float], y: Sequence[float], *, error_variance_ratio: float = 1.0
) -> Tuple[float, float]:
    """Return intercept and slope for an equal- or specified-variance Deming fit."""

    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    if len(x_values) < 2 or len(x_values) != len(y_values):
        return np.nan, np.nan
    centered_x = x_values - x_values.mean()
    centered_y = y_values - y_values.mean()
    sxx = float(np.mean(centered_x**2))
    syy = float(np.mean(centered_y**2))
    sxy = float(np.mean(centered_x * centered_y))
    if sxy == 0:
        return np.nan, np.nan
    delta = syy - error_variance_ratio * sxx
    slope = (
        delta
        + np.sign(sxy)
        * np.sqrt(delta**2 + 4 * error_variance_ratio * sxy**2)
    ) / (2 * sxy)
    intercept = float(y_values.mean() - slope * x_values.mean())
    return intercept, float(slope)


def bootstrap_interval(
    x: Sequence[float],
    y: Sequence[float],
    statistic: Callable[[np.ndarray, np.ndarray], float],
    *,
    iterations: int,
    confidence_level: float,
    seed: int,
) -> Tuple[float, float]:
    """Return a deterministic percentile bootstrap interval over paired variants."""

    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    if len(x_values) < 3:
        return np.nan, np.nan
    generator = np.random.default_rng(seed)
    estimates: List[float] = []
    for _ in range(iterations):
        indices = generator.integers(0, len(x_values), size=len(x_values))
        estimate = float(statistic(x_values[indices], y_values[indices]))
        if np.isfinite(estimate):
            estimates.append(estimate)
    if not estimates:
        return np.nan, np.nan
    alpha = (1 - confidence_level) / 2
    return tuple(float(value) for value in np.quantile(estimates, [alpha, 1 - alpha]))


def shared_variant_table(round_frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Return every sequence estimable in at least two pre-noise round tables."""

    estimable = {
        round_id: frame.loc[frame["fitness_estimable"]].set_index("seq")
        for round_id, frame in round_frames.items()
    }
    sequence_counts: Dict[str, int] = {}
    for frame in estimable.values():
        for sequence in frame.index:
            sequence_counts[sequence] = sequence_counts.get(sequence, 0) + 1
    shared = sorted(sequence for sequence, count in sequence_counts.items() if count >= 2)
    rows: List[Dict[str, object]] = []
    for sequence in shared:
        row: Dict[str, object] = {
            "seq": sequence,
            "rounds_present": ",".join(
                round_id for round_id in ROUND_IDS if sequence in estimable[round_id].index
            ),
            "analysis_convention": "pre-noise full-length; fitness_estimable=True",
        }
        for round_id in ROUND_IDS:
            if sequence in estimable[round_id].index:
                match = estimable[round_id].loc[sequence]
                row[f"fitness_average_{round_id}"] = match["fitness_average"]
                row[f"fitness_std_{round_id}"] = match["fitness_std"]
                row[f"nham_{round_id}"] = match["nham"]
            else:
                row[f"fitness_average_{round_id}"] = np.nan
                row[f"fitness_std_{round_id}"] = np.nan
                row[f"nham_{round_id}"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def pairwise_cross_round_diagnostics(
    shared: pd.DataFrame,
    *,
    bootstrap_iterations: int,
    confidence_level: float,
    error_variance_ratio: float,
    seed: int,
) -> pd.DataFrame:
    """Calculate shared counts, correlations and Deming slope intervals by round pair."""

    rows = []
    for pair_index, (left, right) in enumerate((("r1", "r2"), ("r2", "r3"), ("r1", "r3"))):
        columns = [f"fitness_average_{left}", f"fitness_average_{right}"]
        pair = shared.dropna(subset=columns)
        x = pair[columns[0]].to_numpy(float)
        y = pair[columns[1]].to_numpy(float)
        pearson = stats.pearsonr(x, y)[0] if len(pair) >= 2 else np.nan
        spearman = stats.spearmanr(x, y)[0] if len(pair) >= 2 else np.nan
        intercept, slope = deming_regression(
            x, y, error_variance_ratio=error_variance_ratio
        )
        slope_low, slope_high = bootstrap_interval(
            x,
            y,
            lambda a, b: deming_regression(
                a, b, error_variance_ratio=error_variance_ratio
            )[1],
            iterations=bootstrap_iterations,
            confidence_level=confidence_level,
            seed=seed + pair_index,
        )
        rows.append(
            {
                "round_left": left,
                "round_right": right,
                "n_shared": len(pair),
                "pearson": pearson,
                "spearman": spearman,
                "deming_intercept": intercept,
                "deming_slope": slope,
                "deming_slope_ci_low": slope_low,
                "deming_slope_ci_high": slope_high,
                "identity_slope_in_ci": (
                    bool(slope_low <= 1 <= slope_high)
                    if np.isfinite(slope_low) and np.isfinite(slope_high)
                    else pd.NA
                ),
                "identity_comparison": (
                    "not_distinguishable_from_identity"
                    if np.isfinite(slope_low) and slope_low <= 1 <= slope_high
                    else (
                        "distinguishable_from_identity"
                        if np.isfinite(slope_low)
                        else "not_estimable"
                    )
                ),
                "status": "ok" if len(pair) >= 3 else "insufficient_shared_variants",
                "error_variance_ratio": error_variance_ratio,
                "analysis_convention": "pre-noise full-length; fitness_estimable=True",
            }
        )
    return pd.DataFrame(rows)


def cross_sort_consistency(
    round_frames: Mapping[str, pd.DataFrame],
    *,
    bootstrap_iterations: int,
    confidence_level: float,
    seed: int,
) -> pd.DataFrame:
    """Quantify within-round Pearson and Spearman consistency with bootstrap intervals."""

    rows = []
    for round_index, round_id in enumerate(ROUND_IDS):
        frame = round_frames[round_id].loc[round_frames[round_id]["fitness_estimable"]]
        for pair_index, (left, right) in enumerate(((1, 2), (2, 3), (1, 3))):
            x = frame[f"fitness_sort{left}"].to_numpy(float)
            y = frame[f"fitness_sort{right}"].to_numpy(float)
            for metric_name, statistic in (
                ("pearson", lambda a, b: stats.pearsonr(a, b)[0]),
                ("spearman", lambda a, b: stats.spearmanr(a, b)[0]),
            ):
                coefficient = statistic(x, y)
                lower, upper = bootstrap_interval(
                    x,
                    y,
                    statistic,
                    iterations=bootstrap_iterations,
                    confidence_level=confidence_level,
                    seed=seed + round_index * 100 + pair_index * 10 + (metric_name == "spearman"),
                )
                rows.append(
                    {
                        "round": round_id,
                        "sort_left": left,
                        "sort_right": right,
                        "metric": metric_name,
                        "n_variants": len(frame),
                        "coefficient": coefficient,
                        "ci_low": lower,
                        "ci_high": upper,
                        "analysis_convention": "pre-noise full-length; fitness_estimable=True",
                    }
                )
    return pd.DataFrame(rows)


def reference_ladder(round_frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Report all four reference sequences and within-round adjacent reference offsets."""

    rows: List[Dict[str, object]] = []
    reference_names = tuple(REFERENCE_SEQUENCES)
    finite_by_reference: Dict[str, List[float]] = {name: [] for name in reference_names}
    for round_id in ROUND_IDS:
        frame = round_frames[round_id].set_index("seq", drop=False)
        measured: Dict[str, float] = {}
        for reference_name in reference_names:
            sequence = reference_sequence(reference_name, construct=True, stop=True)
            if sequence in frame.index:
                match = frame.loc[sequence]
                value = match["fitness_average"]
                if pd.notna(value):
                    measured[reference_name] = float(value)
                    finite_by_reference[reference_name].append(float(value))
                rows.append(
                    {
                        "round": round_id,
                        "reference_name": reference_name,
                        "present": True,
                        "fitness_estimable": bool(match["fitness_estimable"]),
                        "fitness_average": value,
                        "fitness_std": match["fitness_std"],
                        "nham": match["nham"],
                        "next_reference_offset": np.nan,
                        "analysis_convention": "pre-noise full-length; retained read evidence",
                    }
                )
            else:
                rows.append(
                    {
                        "round": round_id,
                        "reference_name": reference_name,
                        "present": False,
                        "fitness_estimable": False,
                        "fitness_average": np.nan,
                        "fitness_std": np.nan,
                        "nham": np.nan,
                        "next_reference_offset": np.nan,
                        "analysis_convention": "pre-noise full-length; retained read evidence",
                    }
                )
        for index, reference_name in enumerate(reference_names[:-1]):
            if reference_name in measured and reference_names[index + 1] in measured:
                rows[-len(reference_names) + index]["next_reference_offset"] = (
                    measured[reference_names[index + 1]] - measured[reference_name]
                )
    table = pd.DataFrame(rows)
    ranges = {
        name: max(values) - min(values) if len(values) >= 2 else np.nan
        for name, values in finite_by_reference.items()
    }
    table["cross_round_fitness_range"] = table["reference_name"].map(ranges)
    table["inconsistency_note"] = table["cross_round_fitness_range"].map(
        lambda value: (
            "same sequence has round-dependent fitness"
            if pd.notna(value) and value > 0
            else "insufficient cross-round estimable measurements"
        )
    )
    return table


__all__ = [
    "bootstrap_interval",
    "cross_sort_consistency",
    "deming_regression",
    "pairwise_cross_round_diagnostics",
    "reference_ladder",
    "shared_variant_table",
]
