"""Load the first-24 prospective MID1sc13 validation plate."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mid1.numbering import apply_mutations, reference_sequence

RATE_COLUMN = "normalized rate concentration normalized"


def load_first24_rates(workbook: str | Path) -> pd.DataFrame:
    """Return 24 candidates with mean enzyme-corrected normalized rate and sequence."""
    table = pd.read_excel(
        workbook, sheet_name="rates", usecols="A:J", engine="openpyxl",
    )
    required = {"Index", "Sample", RATE_COLUMN}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"first-24 workbook lacks columns: {sorted(missing)}")
    table = table.loc[
        pd.to_numeric(table["Index"], errors="coerce").between(1, 24)
    ].copy()
    table["Index"] = table["Index"].astype(int)
    summary = (
        table.groupby(["Index", "Sample"], as_index=False)[RATE_COLUMN]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(
            columns={
                "mean": "normalized_rate_mean",
                "std": "normalized_rate_std",
                "count": "n_replicates",
            }
        )
    )
    if len(summary) != 24 or not summary["Index"].tolist() == list(range(1, 25)):
        raise ValueError("expected exactly first-plate indices 1 through 24")
    parent = reference_sequence("MID1sc13", construct=True, stop=True)
    mutations = []
    sequences = []
    for sample in summary["Sample"].astype(str):
        if sample.startswith("WT_"):
            mutations.append("")
            sequences.append(parent)
        else:
            mutation_string = sample.replace("+", ",")
            mutations.append(mutation_string)
            sequences.append(apply_mutations(parent.rstrip("*"), mutation_string) + "*")
    summary["mutations"] = mutations
    summary["seq"] = sequences
    summary["parent"] = "MID1sc13"
    summary[
        "source_scope"
    ] = "first-24 plate; second plate excluded because fitted rates absent"
    return summary
