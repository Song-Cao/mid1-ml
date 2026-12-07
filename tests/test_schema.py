import numpy as np
import pandas as pd
import pytest

from mid1.numbering import reference_sequence
from mid1.schema import (
    AGGREGATE_FITNESS_COLUMNS,
    CANONICAL_COLUMNS,
    FITNESS_COLUMNS,
    SchemaValidationError,
    adapt_legacy,
    validate,
)


def canonical_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "seq": [
                reference_sequence("MID1sc13", construct=True, stop=True),
                reference_sequence("MID1sc13", construct=True, stop=True),
            ],
            "wt": [True, False],
            "count_input": [100, 0],
            "count_sort1": [100, 2],
            "count_sort2": [100, 487],
            "count_sort3": [100, 16252],
            "mutations": ["", "E6Q"],
            "nham": [0, 1],
            "fitness_sort1": [0.0, np.nan],
            "fitness_sort2": [0.0, np.nan],
            "fitness_sort3": [0.0, np.nan],
            "fitness_average": [0.0, np.nan],
            "fitness_std": [0.0, np.nan],
            "round_id": ["r3", "r3"],
            "fitness_estimable": [True, False],
        },
        columns=CANONICAL_COLUMNS,
    )


def test_validate_accepts_canonical_estimable_and_flagged_rows() -> None:
    validate(canonical_table())


def test_validate_preserves_defined_per_sort_fitness_on_non_estimable_row() -> None:
    table = canonical_table()
    table.loc[1, "fitness_sort1"] = 1.25
    table.loc[1, "fitness_sort2"] = -0.5
    validate(table)
    assert table.loc[1, "fitness_sort1"] == 1.25
    assert table.loc[1, "fitness_sort2"] == -0.5
    assert pd.isna(table.loc[1, "fitness_sort3"])
    assert table.loc[1, list(AGGREGATE_FITNESS_COLUMNS)].isna().all()


def test_validate_requires_estimability_to_match_three_defined_sorts() -> None:
    table = canonical_table()
    table.loc[1, ["fitness_sort1", "fitness_sort2", "fitness_sort3"]] = [1.0, 2.0, 3.0]
    with pytest.raises(SchemaValidationError, match="exactly when all three"):
        validate(table)


@pytest.mark.parametrize(
    "invalid_sequence",
    [
        lambda sequence: sequence[:20] + "*" + sequence[21:],
        lambda sequence: "AAAA" + sequence[4:],
        lambda sequence: sequence[:-1] + "A",
        lambda sequence: sequence[:-2] + "**",
    ],
)
def test_validate_requires_full_construct_with_one_terminal_stop(
    invalid_sequence,
) -> None:
    table = canonical_table()
    table.loc[1, "seq"] = invalid_sequence(table.loc[1, "seq"])
    with pytest.raises(SchemaValidationError, match="99 residues beginning MAGS"):
        validate(table)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("round_id", "round3", "round_id"),
        ("count_sort1", -1, "non-negative"),
        ("mutations", "E6Q,E6A", "comma-separated"),
        ("nham", 2, "number of substitutions"),
    ],
)
def test_validate_rejects_row_contract_violations(column, value, message) -> None:
    table = canonical_table()
    table.loc[1, column] = value
    with pytest.raises(SchemaValidationError, match=message):
        validate(table)


def test_validate_rejects_fitness_on_non_estimable_row() -> None:
    table = canonical_table()
    table.loc[1, "fitness_average"] = 1.2
    with pytest.raises(SchemaValidationError, match="non-estimable"):
        validate(table)


def test_validate_rejects_unsorted_mutation_string() -> None:
    table = canonical_table()
    table.loc[1, "mutations"] = "F91C,E6Q"
    table.loc[1, "nham"] = 2
    with pytest.raises(SchemaValidationError, match="position-sorted"):
        validate(table)


def test_validate_rejects_wild_type_flag_disagreement() -> None:
    table = canonical_table()
    table.loc[1, "wt"] = True
    with pytest.raises(SchemaValidationError, match="wt must be true"):
        validate(table)


def test_validate_rejects_nan_aggregate_on_estimable_row() -> None:
    table = canonical_table()
    table.loc[0, "fitness_average"] = np.nan
    with pytest.raises(SchemaValidationError, match="aggregate fitness"):
        validate(table)


def test_validate_rejects_schema_drift() -> None:
    table = canonical_table().rename(columns={"fitness_average": "fitness average"})
    with pytest.raises(SchemaValidationError, match="missing columns.*unexpected columns"):
        validate(table)


def test_adapt_dimsum_and_replicate_legacy_names() -> None:
    legacy = canonical_table().drop(columns="fitness_estimable").rename(
        columns={
            "seq": "aa_seq",
            "wt": "WT",
            "nham": "Nham_aa",
            "count_sort1": "count_repl1",
            "count_sort2": "count_repl2",
            "count_sort3": "count_repl3",
            "fitness_sort1": "fitness s1",
            "fitness_sort2": "fitness s2",
            "fitness_sort3": "fitness s3",
            "fitness_average": "fitness average",
            "fitness_std": "fitness std",
        }
    )
    normalized = adapt_legacy(legacy)
    assert tuple(normalized.columns) == CANONICAL_COLUMNS
    assert normalized["fitness_estimable"].tolist() == [True, False]
    validate(normalized)


def test_adapt_space_separated_schema_and_set_round() -> None:
    legacy = canonical_table().drop(columns=["round_id", "fitness_estimable"]).rename(
        columns={
            "fitness_sort1": "fitness repl1",
            "fitness_sort2": "fitness repl2",
            "fitness_sort3": "fitness repl3",
            "fitness_average": "fitness average",
            "fitness_std": "fitness std",
        }
    )
    normalized = adapt_legacy(legacy, round_id="r2")
    assert normalized["round_id"].tolist() == ["r2", "r2"]
    assert normalized.loc[1, list(FITNESS_COLUMNS)].isna().all()


def test_adapt_legacy_sorts_mutations_by_position_and_keeps_partial_sorts() -> None:
    legacy = canonical_table().drop(columns="fitness_estimable")
    legacy.loc[1, "mutations"] = "F91C,E6Q"
    legacy.loc[1, "nham"] = 2
    legacy.loc[1, ["fitness_sort1", "fitness_sort2"]] = [1.25, -0.5]
    normalized = adapt_legacy(legacy)
    assert normalized.loc[1, "mutations"] == "E6Q,F91C"
    assert not normalized.loc[1, "fitness_estimable"]
    assert normalized.loc[1, "fitness_sort1"] == 1.25
    assert normalized.loc[1, "fitness_sort2"] == -0.5


def test_adapter_rejects_conflicting_aliases() -> None:
    legacy = canonical_table()
    legacy["fitness average"] = legacy["fitness_average"] + 1.0
    with pytest.raises(SchemaValidationError, match="Conflicting"):
        adapt_legacy(legacy)
