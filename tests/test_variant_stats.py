import numpy as np
import pandas as pd
import pytest

from mid1.variant_stats import (
    additive_variant_tables,
    motif_epistasis_matrix,
    trajectory_table,
)


def _frame() -> pd.DataFrame:
    sequence = "MAGS" + "A" * 95 + "*"
    return pd.DataFrame(
        {
            "seq": [sequence, sequence, sequence],
            "mutations": ["A1D", "A2E", "A1D,A2E"],
            "nham": [1, 1, 2],
            "fitness_average": [1.0, 2.0, 3.5],
            "fitness_std": [0.1, 0.2, 0.25],
            "fitness_estimable": [True, True, True],
            "tag_substitutions": [0, 0, 0],
        }
    )


def test_additive_epistasis_and_combinability_definitions() -> None:
    tables = additive_variant_tables(_frame(), "r1")
    variant = tables.variants.iloc[0]
    assert variant["expected_additive_fitness"] == 3.0
    assert variant["expected_additive_std"] == pytest.approx(np.sqrt(0.05))
    assert variant["epistasis"] == 0.5
    assert bool(variant["combinable"])
    assert tables.positions.loc[0, "combinability_score"] == 1.0


def test_missing_single_mutant_is_reported_not_scored() -> None:
    frame = _frame().drop(index=1)
    tables = additive_variant_tables(frame, "r1")
    variant = tables.variants.iloc[0]
    assert np.isnan(variant["epistasis"])
    assert variant["missing_constituents"] == "A2E"


def test_motif_matrix_has_95_rows_per_motif() -> None:
    tables = additive_variant_tables(_frame(), "r1")
    matrix = motif_epistasis_matrix(tables.variants, _frame(), ["A1D"], "r1")
    assert len(matrix) == 95


def test_trajectory_exactly_reproduces_transition_and_cumulative_sets() -> None:
    trajectory = trajectory_table()
    assert trajectory["mutations"].tolist() == [
        "Q6K,Y59N,N82K",
        "Q6K,Y59N,N82K",
        "G1D,K6E,Q43R",
        "G1D,Q6E,Q43R,Y59N,N82K",
        "Q32K,R43Q,Q44L,S80T",
        "G1D,Q6E,Q32K,Q44L,Y59N,S80T,N82K",
    ]
