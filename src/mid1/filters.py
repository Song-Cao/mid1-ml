"""Instrument the inherited fitness-definedness, length and noise cascade."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .fitness import classify_fitness_trend

LOGGER = logging.getLogger(__name__)
TREND_CLASS_ORDER: Tuple[str, ...] = ("HML", "HLM", "MHL", "MLH", "LMH", "LHM")
MONOTONE_TRENDS = frozenset(("HML", "LMH"))


@dataclass(frozen=True)
class FilterResult:
    """Funnel records, stage frames, retained canonical candidates and noise cutoff."""

    funnel: pd.DataFrame
    stages: Mapping[str, pd.DataFrame]
    unfiltered: pd.DataFrame
    filtered: pd.DataFrame
    noise_cutoff: float


def apply_filter_cascade(
    frame: pd.DataFrame,
    *,
    round_id: str,
    raw_rows: int,
    full_construct_length: int = 100,
    noise_iqr_coefficient: float = 1.0,
) -> FilterResult:
    """Apply inherited nested analytical filters while retaining flagged full-length rows."""

    records: List[Dict[str, object]] = []
    stages: Dict[str, pd.DataFrame] = {}

    def record(filter_name: str, input_count: int, output: pd.DataFrame) -> pd.DataFrame:
        output = output.copy()
        records.append(
            {
                "round": round_id,
                "filter_name": filter_name,
                "n_in": int(input_count),
                "n_out": int(len(output)),
                "n_removed": int(input_count - len(output)),
            }
        )
        stages[filter_name] = output
        LOGGER.info(
            "%s %s: %d -> %d", round_id, filter_name, input_count, len(output)
        )
        return output

    read_prefilter = record("read_prefilter", raw_rows, frame)
    sort1 = record(
        "fitness_sort1_estimable",
        len(read_prefilter),
        read_prefilter.loc[read_prefilter["fitness_sort1"].notna()],
    )
    sort2 = record(
        "fitness_sort1_and_sort2_estimable",
        len(sort1),
        sort1.loc[sort1["fitness_sort2"].notna()],
    )
    sort3 = record(
        "all_three_sorts_estimable",
        len(sort2),
        sort2.loc[sort2["fitness_sort3"].notna()],
    )
    analytical_full_length = record(
        "full_construct_length",
        len(sort3),
        sort3.loc[sort3["seq"].str.len().eq(full_construct_length)],
    )
    q1 = float(analytical_full_length["fitness_std"].quantile(0.25))
    q3 = float(analytical_full_length["fitness_std"].quantile(0.75))
    noise_cutoff = q3 + noise_iqr_coefficient * (q3 - q1)
    analytical_filtered = record(
        "noise_filter",
        len(analytical_full_length),
        analytical_full_length.loc[
            analytical_full_length["fitness_std"].lt(noise_cutoff)
        ],
    )

    has_sort_read_evidence = read_prefilter[
        ["count_sort1", "count_sort2", "count_sort3"]
    ].sum(axis=1).gt(0)
    unfiltered = read_prefilter.loc[
        read_prefilter["seq"].str.len().eq(full_construct_length)
        & has_sort_read_evidence
    ].copy()
    filtered = unfiltered.loc[
        ~unfiltered["fitness_estimable"]
        | unfiltered["fitness_std"].lt(noise_cutoff)
    ].copy()
    record("retained_canonical", len(unfiltered), filtered)
    stages["final_dataset"] = filtered
    LOGGER.info(
        "%s retained canonical records: %d -> %d", round_id, len(unfiltered), len(filtered)
    )
    return FilterResult(
        funnel=pd.DataFrame(records),
        stages=stages,
        unfiltered=unfiltered,
        filtered=filtered,
        noise_cutoff=noise_cutoff,
    )


def _chi_square(contingency: pd.DataFrame) -> Tuple[float, float]:
    nonempty = contingency.loc[
        contingency.sum(axis=1).gt(0), contingency.sum(axis=0).gt(0)
    ]
    if nonempty.shape[0] < 2 or nonempty.shape[1] < 2:
        return np.nan, np.nan
    statistic, p_value, _, _ = stats.chi2_contingency(nonempty)
    return float(statistic), float(p_value)


def noise_filter_trend_composition(
    frame: pd.DataFrame,
    *,
    round_id: str,
    noise_cutoff: float,
    significance_level: float = 0.01,
) -> pd.DataFrame:
    """Compare six-class sort trends above and below a fitness-std cutoff."""

    analytical = frame.loc[frame["fitness_estimable"]].copy()
    analytical["filter_group"] = np.where(
        analytical["fitness_std"].lt(noise_cutoff), "retained", "removed"
    )
    analytical["trend_class"] = analytical[
        ["fitness_sort1", "fitness_sort2", "fitness_sort3"]
    ].apply(
        lambda row: classify_fitness_trend(row.to_numpy(dtype=float)), axis=1
    )
    analytical["is_non_monotone"] = ~analytical["trend_class"].isin(MONOTONE_TRENDS)

    six_class = pd.crosstab(
        analytical["filter_group"], analytical["trend_class"]
    ).reindex(index=("retained", "removed"), columns=TREND_CLASS_ORDER, fill_value=0)
    trend_statistic, trend_p_value = _chi_square(six_class)
    monotonicity = pd.crosstab(
        analytical["filter_group"], analytical["is_non_monotone"]
    ).reindex(index=("retained", "removed"), columns=(False, True), fill_value=0)
    non_monotone_statistic, non_monotone_p_value = _chi_square(monotonicity)
    group_totals = six_class.sum(axis=1)
    retained_non_monotone = (
        monotonicity.loc["retained", True] / group_totals.loc["retained"]
        if group_totals.loc["retained"]
        else np.nan
    )
    removed_non_monotone = (
        monotonicity.loc["removed", True] / group_totals.loc["removed"]
        if group_totals.loc["removed"]
        else np.nan
    )
    enriched = bool(
        np.isfinite(non_monotone_p_value)
        and non_monotone_p_value < significance_level
        and removed_non_monotone > retained_non_monotone
    )

    rows: List[Dict[str, object]] = []
    for filter_group in ("retained", "removed"):
        for trend_class in TREND_CLASS_ORDER:
            count = int(six_class.loc[filter_group, trend_class])
            group_total = int(group_totals.loc[filter_group])
            rows.append(
                {
                    "round": round_id,
                    "filter_group": filter_group,
                    "trend_class": trend_class,
                    "count": count,
                    "proportion": count / group_total if group_total else np.nan,
                    "group_total": group_total,
                    "is_non_monotone": trend_class not in MONOTONE_TRENDS,
                    "six_class_chi_square": trend_statistic,
                    "six_class_p_value": trend_p_value,
                    "non_monotone_chi_square": non_monotone_statistic,
                    "non_monotone_p_value": non_monotone_p_value,
                    "retained_non_monotone_proportion": retained_non_monotone,
                    "removed_non_monotone_proportion": removed_non_monotone,
                    "non_monotone_enriched_among_removed": enriched,
                    "decision": "discarding_signal" if enriched else "keep_filter",
                }
            )
    return pd.DataFrame(rows)


__all__ = [
    "FilterResult",
    "MONOTONE_TRENDS",
    "TREND_CLASS_ORDER",
    "apply_filter_cascade",
    "noise_filter_trend_composition",
]
