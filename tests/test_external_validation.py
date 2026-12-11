from __future__ import annotations

import pandas as pd

from mid1.external_validation import RATE_COLUMN, load_first24_rates
from mid1.numbering import reference_sequence


def test_first24_loader_keeps_only_first_plate_and_builds_sequences(tmp_path):
    rows = []
    for index in range(1, 26):
        rows.append(
            {
                "Index": index,
                "Sample": "WT_sc13" if index == 1 else "D1A",
                RATE_COLUMN: float(index),
                **{f"unused_{column}": 0 for column in range(7)},
            }
        )
    workbook = tmp_path / "rates.xlsx"
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="rates", index=False)

    loaded = load_first24_rates(workbook)

    assert len(loaded) == 24
    assert loaded["Index"].tolist() == list(range(1, 25))
    assert loaded.loc[0, "seq"] == reference_sequence(
        "MID1sc13", construct=True, stop=True
    )
    assert loaded.loc[1, "seq"].startswith("MAGSA")
