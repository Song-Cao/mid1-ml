import numpy as np
import pandas as pd
import pytest

from mid1.variant_stats import (
    additive_variant_tables,
    motif_epistasis_matrix,
    mutation_combinability_scores,
    position_set_overlap,
    top_variant_tables,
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


def test_top_variants_and_recurrent_positions_use_mature_mutations() -> None:
    tables = top_variant_tables(_frame(), "r1", top_variant_count=3)

    assert tables.variants["rank"].tolist() == [1, 2, 3]
    assert tables.variants["mutations"].tolist() == ["A1D,A2E", "A2E", "A1D"]
    assert tables.recurrent_positions["position"].tolist() == [1, 2]
    assert tables.recurrent_positions["recurrence_count"].tolist() == [2, 2]


def test_mutation_combinability_is_ranked_with_support_counts() -> None:
    additive = additive_variant_tables(_frame(), "r1")
    scores = mutation_combinability_scores(additive.variants, "r1")

    assert scores["mutation"].tolist() == ["A1D", "A2E"]
    assert scores["rank"].tolist() == [1, 2]
    assert scores["combinability_score"].tolist() == [1.0, 1.0]
    assert scores["n_additive_estimable"].tolist() == [1, 1]


def test_position_overlap_contains_only_first_party_sets() -> None:
    positional = additive_variant_tables(_frame(), "r1").positions
    overlap = position_set_overlap(
        _frame(),
        positional,
        top_variant_count=3,
        top_decile_fraction=0.1,
        round_id="r1",
    )

    assert "winner_cumulative" not in overlap.columns
    assert overlap.loc[overlap["position"].eq(1), "repeated_in_top20"].item()
    assert overlap["analysis_convention"].eq(
        "fitness_estimable=True; tag_substitutions=0; mature positions 1..95"
    ).all()
