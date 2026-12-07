"""Instrument the inherited fitness-definedness, length and noise cascade."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Mapping

import pandas as pd

LOGGER = logging.getLogger(__name__)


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


__all__ = ["FilterResult", "apply_filter_cascade"]
