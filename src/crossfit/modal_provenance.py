"""Input gates for the MID1 feature Modal session."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mid1.features.pipeline import load_feature_records
from mid1.features.structure import pdb_to_mature_mapping


def verify_staged_inputs(repo_root: str | Path) -> dict[str, object]:
    """Require canonical counts and the 5OD1 identity gate before allocating inference."""
    root = Path(repo_root)
    records = load_feature_records(root / "data" / "processed")
    if len(records) != 4514 or records["seq"].nunique() != 4428:
        raise AssertionError(
            f"expected 4514 parent-keyed and 4428 seq-keyed rows, found "
            f"{len(records)} and {records['seq'].nunique()}"
        )
    mapping = pdb_to_mature_mapping(root / "data" / "structures" / "5OD1.cif")
    gaps = mapping.loc[~mapping["modeled"], "mature_position"].astype(int).tolist()
    if gaps != [95]:
        raise AssertionError(f"unexpected 5OD1 gaps: {gaps}")
    return {"parent_rows": len(records), "sequence_rows": records["seq"].nunique(), "gaps": gaps}
