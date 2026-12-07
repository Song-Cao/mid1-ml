"""Canonical pandas contract for MID1 variant tables and legacy adapters."""

from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_float_dtype,
    is_integer_dtype,
    is_object_dtype,
    is_string_dtype,
)

from .numbering import format_mutations, parse_mutations, reference_sequence

_ROUND_REFERENCE_CONSTRUCTS = {
    "r1": reference_sequence("MID1sc10", construct=True, stop=True),
    "r2": reference_sequence("MID1sc11", construct=True, stop=True),
    "r3": reference_sequence("MID1sc12", construct=True, stop=True),
}


@dataclass(frozen=True)
class ColumnSpec:
    """Definition of one canonical variant-table column, including dtype and units."""

    dtype: str
    units: str
    description: str
    nullable: bool = False


_VARIANT_SCHEMA: Dict[str, ColumnSpec] = {
    "seq": ColumnSpec("str", "amino-acid characters", "99-aa construct plus terminal stop"),
    "wt": ColumnSpec("bool", "indicator", "whether this is the round reference"),
    "count_input": ColumnSpec("int", "reads", "input-library read count"),
    "count_sort1": ColumnSpec("int", "reads", "sort-1 read count"),
    "count_sort2": ColumnSpec("int", "reads", "sort-2 read count"),
    "count_sort3": ColumnSpec("int", "reads", "sort-3 read count"),
    "mutations": ColumnSpec(
        "str", "mature-numbered substitutions", "comma-separated substitutions versus round parent"
    ),
    "nham": ColumnSpec("int", "substitutions", "amino-acid Hamming distance from round parent"),
    "fitness_sort1": ColumnSpec(
        "float", "reference-relative enrichment", "sort-1 enrichment score", nullable=True
    ),
    "fitness_sort2": ColumnSpec(
        "float", "reference-relative enrichment", "sort-2 enrichment score", nullable=True
    ),
    "fitness_sort3": ColumnSpec(
        "float", "reference-relative enrichment", "sort-3 enrichment score", nullable=True
    ),
    "fitness_average": ColumnSpec(
        "float", "reference-relative enrichment", "mean over the three sorts", nullable=True
    ),
    "fitness_std": ColumnSpec(
        "float", "reference-relative enrichment", "dispersion over the three sorts", nullable=True
    ),
    "round_id": ColumnSpec("str", "category", "evolution round: r1, r2, or r3"),
    "fitness_estimable": ColumnSpec(
        "bool", "indicator", "whether all three per-sort enrichment ratios are defined"
    ),
    "tag_substitutions": ColumnSpec(
        "int", "substitutions", "differences from MAGS at construct positions 1 through 4"
    ),
}

VARIANT_SCHEMA: Mapping[str, ColumnSpec] = MappingProxyType(_VARIANT_SCHEMA)
CANONICAL_COLUMNS: Tuple[str, ...] = tuple(VARIANT_SCHEMA)
COUNT_COLUMNS = ("count_input", "count_sort1", "count_sort2", "count_sort3")
PER_SORT_FITNESS_COLUMNS = (
    "fitness_sort1",
    "fitness_sort2",
    "fitness_sort3",
)
AGGREGATE_FITNESS_COLUMNS = (
    "fitness_average",
    "fitness_std",
)
FITNESS_COLUMNS = PER_SORT_FITNESS_COLUMNS + AGGREGATE_FITNESS_COLUMNS

_LEGACY_ALIASES = {
    "aa_seq": "seq",
    "WT": "wt",
    "Nham_aa": "nham",
    "count input": "count_input",
    "count s1": "count_sort1",
    "count s2": "count_sort2",
    "count s3": "count_sort3",
    "count_repl1": "count_sort1",
    "count_repl2": "count_sort2",
    "count_repl3": "count_sort3",
    "fitness s1": "fitness_sort1",
    "fitness s2": "fitness_sort2",
    "fitness s3": "fitness_sort3",
    "fitness repl1": "fitness_sort1",
    "fitness repl2": "fitness_sort2",
    "fitness repl3": "fitness_sort3",
    "fitness_repl1": "fitness_sort1",
    "fitness_repl2": "fitness_sort2",
    "fitness_repl3": "fitness_sort3",
    "fitness average": "fitness_average",
    "fitness std": "fitness_std",
}
LEGACY_ALIASES: Mapping[str, str] = MappingProxyType(_LEGACY_ALIASES)

_MUTATION_SET_PATTERN = re.compile(
    r"^(?:[ACDEFGHIKLMNPQRSTVWY*](?:[1-9]|[1-8][0-9]|9[0-5])[ACDEFGHIKLMNPQRSTVWY*])"
    r"(?:,(?:[ACDEFGHIKLMNPQRSTVWY*](?:[1-9]|[1-8][0-9]|9[0-5])[ACDEFGHIKLMNPQRSTVWY*]))*$"
)


class SchemaValidationError(ValueError):
    """Raised when a dataframe violates the canonical variant-table contract."""


def validate(df: pd.DataFrame) -> None:
    """Validate names, dtypes and row invariants of a canonical variant table."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("validate expects a pandas DataFrame")

    missing = [column for column in CANONICAL_COLUMNS if column not in df.columns]
    unexpected = [column for column in df.columns if column not in VARIANT_SCHEMA]
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing columns: {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected columns: {', '.join(unexpected)}")
        raise SchemaValidationError("; ".join(details))
    if tuple(df.columns) != CANONICAL_COLUMNS:
        raise SchemaValidationError("canonical columns are not in the required order")

    for column, spec in VARIANT_SCHEMA.items():
        _validate_dtype(df[column], column, spec.dtype)
        if not spec.nullable and df[column].isna().any():
            raise SchemaValidationError(f"{column} contains null values")

    invalid_sequences = ~df["seq"].map(_is_canonical_sequence)
    if invalid_sequences.any():
        raise SchemaValidationError(
            f"seq must contain 99 standard residues plus one terminal '*'; "
            f"invalid rows: {_row_labels(df, invalid_sequences)}"
        )

    invalid_rounds = ~df["round_id"].isin(("r1", "r2", "r3"))
    if invalid_rounds.any():
        raise SchemaValidationError(
            f"round_id must be r1, r2, or r3; invalid rows: {_row_labels(df, invalid_rounds)}"
        )

    for column in COUNT_COLUMNS:
        invalid = df[column] < 0
        if invalid.any():
            raise SchemaValidationError(
                f"{column} must be non-negative; invalid rows: {_row_labels(df, invalid)}"
            )
    invalid_nham = (df["nham"] < 0) | (df["nham"] > 95)
    if invalid_nham.any():
        raise SchemaValidationError(
            f"nham must be in 0..95; invalid rows: {_row_labels(df, invalid_nham)}"
        )
    invalid_tag_substitutions = (
        (df["tag_substitutions"] < 0)
        | (df["tag_substitutions"] > 4)
        | (df["tag_substitutions"] != df["seq"].map(_tag_substitution_count))
    )
    if invalid_tag_substitutions.any():
        raise SchemaValidationError(
            "tag_substitutions must equal differences from MAGS at construct positions 1..4; "
            f"invalid rows: {_row_labels(df, invalid_tag_substitutions)}"
        )
    invalid_wt = df["wt"] != (
        df["nham"].eq(0) & df["tag_substitutions"].eq(0)
    )
    if invalid_wt.any():
        raise SchemaValidationError(
            "wt must be true exactly when nham and tag_substitutions are zero; invalid rows: "
            f"{_row_labels(df, invalid_wt)}"
        )
    invalid_wt_sequence = df["wt"] & df["seq"].ne(
        df["round_id"].map(_ROUND_REFERENCE_CONSTRUCTS)
    )
    if invalid_wt_sequence.any():
        raise SchemaValidationError(
            "wt rows must be byte-identical to the round reference construct; invalid rows: "
            f"{_row_labels(df, invalid_wt_sequence)}"
        )

    mutation_counts = df["mutations"].map(_mutation_count)
    malformed_mutations = mutation_counts < 0
    if malformed_mutations.any():
        raise SchemaValidationError(
            "mutations must be empty or position-sorted, comma-separated mature-numbered "
            "substitutions; "
            f"invalid rows: {_row_labels(df, malformed_mutations)}"
        )
    inconsistent_nham = mutation_counts != df["nham"]
    if inconsistent_nham.any():
        raise SchemaValidationError(
            f"nham does not equal the number of substitutions; invalid rows: "
            f"{_row_labels(df, inconsistent_nham)}"
        )
    numeric_fitness = df.loc[:, FITNESS_COLUMNS].to_numpy(dtype=float)
    if np.isinf(numeric_fitness).any():
        raise SchemaValidationError(
            "fitness columns may contain finite values or NaN, not infinity"
        )
    expected_estimable = df.loc[:, PER_SORT_FITNESS_COLUMNS].notna().all(axis=1)
    invalid_estimability = df["fitness_estimable"] != expected_estimable
    if invalid_estimability.any():
        raise SchemaValidationError(
            "fitness_estimable must be true exactly when all three per-sort fitness "
            f"values are defined; invalid rows: {_row_labels(df, invalid_estimability)}"
        )
    non_estimable = ~expected_estimable
    invalid_non_estimable = (
        non_estimable & df.loc[:, AGGREGATE_FITNESS_COLUMNS].notna().any(axis=1)
    )
    if invalid_non_estimable.any():
        raise SchemaValidationError(
            "non-estimable rows must carry NaN in aggregate fitness columns; invalid rows: "
            f"{_row_labels(df, invalid_non_estimable)}"
        )
    invalid_estimable = (
        expected_estimable & df.loc[:, AGGREGATE_FITNESS_COLUMNS].isna().any(axis=1)
    )
    if invalid_estimable.any():
        raise SchemaValidationError(
            "estimable rows must define aggregate fitness columns; invalid rows: "
            f"{_row_labels(df, invalid_estimable)}"
        )


def adapt_legacy(df: pd.DataFrame, *, round_id: Optional[str] = None) -> pd.DataFrame:
    """Return a canonical table from DiMSum, space-separated, or ``*_repl*`` legacy names."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("adapt_legacy expects a pandas DataFrame")
    normalized = df.copy()

    for legacy_name, canonical_name in LEGACY_ALIASES.items():
        if legacy_name not in normalized.columns:
            continue
        if canonical_name in normalized.columns:
            if not _series_equal(normalized[legacy_name], normalized[canonical_name]):
                raise SchemaValidationError(
                    f"Conflicting legacy and canonical columns: {legacy_name!r} and "
                    f"{canonical_name!r}"
                )
            normalized = normalized.drop(columns=legacy_name)
        else:
            normalized = normalized.rename(columns={legacy_name: canonical_name})

    if round_id is not None:
        if "round_id" in normalized and not normalized["round_id"].eq(round_id).all():
            raise SchemaValidationError("Supplied round_id conflicts with values in the table")
        normalized["round_id"] = round_id

    if "mutations" in normalized:
        normalized["mutations"] = normalized["mutations"].fillna("").map(
            _normalize_mutations
        )
    if "tag_substitutions" not in normalized and "seq" in normalized:
        normalized["tag_substitutions"] = normalized["seq"].map(
            _tag_substitution_count
        )
    if "fitness_estimable" not in normalized and set(FITNESS_COLUMNS).issubset(normalized):
        normalized["fitness_estimable"] = (
            normalized.loc[:, PER_SORT_FITNESS_COLUMNS].notna().all(axis=1)
        )

    missing = [column for column in CANONICAL_COLUMNS if column not in normalized.columns]
    if missing:
        raise SchemaValidationError(
            "Legacy table cannot be made canonical; missing columns: " + ", ".join(missing)
        )

    normalized = normalized.loc[:, CANONICAL_COLUMNS]
    _coerce_canonical_dtypes(normalized)
    validate(normalized)
    return normalized


def _validate_dtype(series: pd.Series, column: str, expected: str) -> None:
    dtype = series.dtype
    valid = {
        "bool": is_bool_dtype(dtype),
        "int": is_integer_dtype(dtype) and not is_bool_dtype(dtype),
        "float": is_float_dtype(dtype),
        "str": is_string_dtype(dtype) or is_object_dtype(dtype),
    }[expected]
    if not valid:
        raise SchemaValidationError(f"{column} must have {expected} dtype, found {dtype}")
    if expected == "str":
        non_null = series.dropna()
        if not non_null.map(lambda value: isinstance(value, str)).all():
            raise SchemaValidationError(f"{column} must contain only strings")


def _coerce_canonical_dtypes(df: pd.DataFrame) -> None:
    for column in ("seq", "mutations", "round_id"):
        df[column] = df[column].astype("string")
    for column in ("wt", "fitness_estimable"):
        df[column] = _coerce_boolean(df[column], column)
    for column in (*COUNT_COLUMNS, "nham", "tag_substitutions"):
        numeric = pd.to_numeric(df[column], errors="raise")
        if numeric.isna().any() or not np.equal(numeric, np.floor(numeric)).all():
            raise SchemaValidationError(f"{column} cannot be converted losslessly to integers")
        df[column] = numeric.astype("int64")
    for column in FITNESS_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="raise").astype("float64")


def _coerce_boolean(series: pd.Series, column: str) -> pd.Series:
    if is_bool_dtype(series.dtype):
        return series.astype(bool)
    values = series.map(
        lambda value: value
        if isinstance(value, (bool, np.bool_))
        else str(value).strip().lower()
    )
    mapping = {"true": True, "false": False, "1": True, "0": False, True: True, False: False}
    invalid = ~values.isin(mapping)
    if invalid.any():
        raise SchemaValidationError(f"{column} cannot be converted losslessly to booleans")
    return values.map(mapping).astype(bool)


def _is_canonical_sequence(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 100:
        return False
    amino_acids = frozenset("ACDEFGHIKLMNPQRSTVWY")
    return value.endswith("*") and set(value[:-1]).issubset(amino_acids)


def _tag_substitution_count(value: object) -> int:
    if not isinstance(value, str) or len(value) < 4:
        return -1
    return sum(observed != expected for observed, expected in zip(value[:4], "MAGS"))


def _mutation_count(value: object) -> int:
    if not isinstance(value, str):
        return -1
    if value == "":
        return 0
    if _MUTATION_SET_PATTERN.fullmatch(value) is None:
        return -1
    parts = value.split(",")
    if any(part[0] == part[-1] for part in parts):
        return -1
    positions = [int(re.search(r"\d+", part).group()) for part in parts]  # type: ignore[union-attr]
    if len(positions) != len(set(positions)) or positions != sorted(positions):
        return -1
    return len(parts)


def _normalize_mutations(value: object) -> str:
    if not isinstance(value, str):
        raise SchemaValidationError("mutations must contain only strings")
    try:
        return format_mutations(sorted(parse_mutations(value)))
    except ValueError as error:
        raise SchemaValidationError(f"Invalid mutations value {value!r}: {error}") from error


def _series_equal(left: pd.Series, right: pd.Series) -> bool:
    return left.equals(right) or (
        len(left) == len(right)
        and ((left == right) | (left.isna() & right.isna())).fillna(False).all()
    )


def _row_labels(df: pd.DataFrame, mask: pd.Series) -> str:
    labels = [str(label) for label in df.index[mask][:5]]
    suffix = ", ..." if int(mask.sum()) > 5 else ""
    return ", ".join(labels) + suffix
