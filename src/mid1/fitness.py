"""Raw-read merging and inherited multi-sort fitness calculations."""

from __future__ import annotations

import math
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, curve_fit

from .numbering import CONSTRUCT_TAG, Mutation, format_mutations, reference_sequence

RAW_COUNT_COLUMNS: Tuple[str, ...] = (
    "a_e1_s0_bNA_count",
    "b_e1_s1_b1_count",
    "c_e1_s1_b2_count",
    "d_e1_s1_b3_count",
)

CODON_TABLE: Mapping[str, str] = {
    "ATA": "I", "ATC": "I", "ATT": "I", "ATG": "M",
    "ACA": "T", "ACC": "T", "ACG": "T", "ACT": "T",
    "AAC": "N", "AAT": "N", "AAA": "K", "AAG": "K",
    "AGC": "S", "AGT": "S", "AGA": "R", "AGG": "R",
    "CTA": "L", "CTC": "L", "CTG": "L", "CTT": "L",
    "CCA": "P", "CCC": "P", "CCG": "P", "CCT": "P",
    "CAC": "H", "CAT": "H", "CAA": "Q", "CAG": "Q",
    "CGA": "R", "CGC": "R", "CGG": "R", "CGT": "R",
    "GTA": "V", "GTC": "V", "GTG": "V", "GTT": "V",
    "GCA": "A", "GCC": "A", "GCG": "A", "GCT": "A",
    "GAC": "D", "GAT": "D", "GAA": "E", "GAG": "E",
    "GGA": "G", "GGC": "G", "GGG": "G", "GGT": "G",
    "TCA": "S", "TCC": "S", "TCG": "S", "TCT": "S",
    "TTC": "F", "TTT": "F", "TTA": "L", "TTG": "L",
    "TAC": "Y", "TAT": "Y", "TAA": "*", "TAG": "*",
    "TGC": "C", "TGT": "C", "TGA": "*", "TGG": "W",
}

TREND_LABELS: Mapping[Tuple[int, int, int], str] = {
    (2, 1, 0): "HML",
    (1, 2, 0): "HLM",
    (2, 0, 1): "MHL",
    (1, 0, 2): "MLH",
    (0, 1, 2): "LMH",
    (0, 2, 1): "LHM",
}


@dataclass(frozen=True)
class MergeResult:
    """One amino-acid-level count table and its raw nucleotide row count."""

    variants: pd.DataFrame
    raw_rows: int


def translate_nt_sequence(nt_sequence: str) -> Tuple[str, str]:
    """Translate from the first lowercase ``atg`` through the first stop codon."""

    start = len(nt_sequence)
    for index in range(len(nt_sequence) - 2):
        if nt_sequence[index : index + 3] == "atg":
            start = index
            break
    translated_nt: List[str] = []
    translated_aa: List[str] = []
    for codon_index in range((len(nt_sequence) - start) // 3):
        codon = nt_sequence[start + codon_index * 3 : start + codon_index * 3 + 3]
        amino_acid = CODON_TABLE[codon.upper()]
        translated_nt.append(codon)
        translated_aa.append(amino_acid)
        if amino_acid == "*":
            break
    if translated_aa and translated_aa[-1] == "*":
        return "".join(translated_nt), "".join(translated_aa)
    return "", ""


def merge_raw_variants(raw_path: Path, *, chunk_size: int = 50_000) -> MergeResult:
    """Stream a DiMSum table and sum four read counts by translated AA sequence."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    counts: MutableMapping[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0])
    raw_rows = 0
    use_columns = ("nt_seq", *RAW_COUNT_COLUMNS)
    for chunk in pd.read_csv(raw_path, usecols=use_columns, chunksize=chunk_size):
        raw_rows += len(chunk)
        for row in chunk.itertuples(index=False, name=None):
            _, amino_acids = translate_nt_sequence(row[0])
            if not amino_acids:
                continue
            sequence_counts = counts[amino_acids]
            for index, count in enumerate(row[1:]):
                sequence_counts[index] += int(count)

    variants = pd.DataFrame(
        (
            (sequence, count[0], count[1], count[2], count[3])
            for sequence, count in counts.items()
        ),
        columns=("seq", "count_input", "count_sort1", "count_sort2", "count_sort3"),
    )
    for column in variants.columns[1:]:
        variants[column] = variants[column].astype("int64")
    return MergeResult(variants=variants, raw_rows=raw_rows)


def call_mature_mutations(reference_construct: str, sequence: str) -> Tuple[Mutation, ...]:
    """Call substitutions in mature coordinates, deliberately ignoring tag positions."""

    if len(reference_construct) != len(sequence):
        raise ValueError("Mutation calling requires equal-length construct sequences")
    return tuple(
        Mutation(reference_residue, position, observed_residue)
        for position, (reference_residue, observed_residue) in enumerate(
            zip(reference_construct[4:-1], sequence[4:-1]), start=1
        )
        if reference_residue != observed_residue
    )


def count_tag_substitutions(sequence: str) -> int:
    """Count substitutions relative to MAGS at construct positions 1 through 4."""

    return sum(observed != expected for observed, expected in zip(sequence[:4], CONSTRUCT_TAG))


def add_variant_annotations(frame: pd.DataFrame, reference_name: str) -> pd.DataFrame:
    """Add parent identity and mature/tag mutation annotations to merged variants."""

    annotated = frame.copy()
    reference_construct = reference_sequence(reference_name, construct=True, stop=True)
    annotated["wt"] = annotated["seq"].eq(reference_construct)
    mutations: List[object] = []
    nham: List[float] = []
    tag_substitutions: List[float] = []
    for sequence in annotated["seq"]:
        if len(sequence) == len(reference_construct):
            mature_mutations = call_mature_mutations(reference_construct, sequence)
            mutations.append(format_mutations(mature_mutations))
            nham.append(len(mature_mutations))
            tag_substitutions.append(count_tag_substitutions(sequence))
        else:
            mutations.append(None)
            nham.append(np.nan)
            tag_substitutions.append(np.nan)
    annotated["mutations"] = mutations
    annotated["nham"] = nham
    annotated["tag_substitutions"] = tag_substitutions
    return annotated


def calculate_fitness(
    frame: pd.DataFrame,
    reference_name: str,
    *,
    minimum_input_count: int = 5,
    minimum_sort_count: int = 1,
) -> pd.DataFrame:
    """Calculate reference-relative log enrichment and three-sort population dispersion."""

    calculated = frame.copy()
    reference_construct = reference_sequence(reference_name, construct=True, stop=True)
    reference_rows = calculated[calculated["seq"].eq(reference_construct)]
    if len(reference_rows) != 1:
        raise ValueError(
            f"Expected exactly one merged row for {reference_name}, found {len(reference_rows)}"
        )
    reference = reference_rows.iloc[0]
    baselines = {
        sort_index: math.log(
            reference[f"count_sort{sort_index}"] / reference["count_input"]
        )
        for sort_index in (1, 2, 3)
    }
    input_is_defined = calculated["count_input"].ge(minimum_input_count)
    for sort_index in (1, 2, 3):
        defined = input_is_defined & calculated[f"count_sort{sort_index}"].ge(
            minimum_sort_count
        )
        raw_fitness = np.log(
            calculated.loc[defined, f"count_sort{sort_index}"]
            / calculated.loc[defined, "count_input"]
        )
        calculated[f"fitness_sort{sort_index}"] = np.nan
        calculated.loc[defined, f"fitness_sort{sort_index}"] = (
            raw_fitness - baselines[sort_index]
        )

    sort_columns = [f"fitness_sort{sort_index}" for sort_index in (1, 2, 3)]
    calculated["fitness_estimable"] = calculated[sort_columns].notna().all(axis=1)
    calculated["fitness_average"] = np.nan
    calculated["fitness_std"] = np.nan
    for row_index in calculated.index[calculated["fitness_estimable"]]:
        values = [float(calculated.at[row_index, column]) for column in sort_columns]
        calculated.at[row_index, "fitness_average"] = mean(values)
        calculated.at[row_index, "fitness_std"] = pstdev(values)
    return calculated


def classify_fitness_trend(values: Sequence[float]) -> str:
    """Classify the low/middle/high ordering of three sort-fitness values."""

    if len(values) != 3 or not np.isfinite(np.asarray(values, dtype=float)).all():
        raise ValueError("Trend classification requires three finite fitness values")
    ordering = tuple(int(index) for index in np.argsort(values))
    return TREND_LABELS[ordering]


def exponential_curve(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Return the inherited exponential sort-response curve."""

    return np.exp(a * x) + b


def saturating_curve(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Return the inherited saturating sort-response curve."""

    return -np.exp(-a * x) + b


def linear_curve(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Return the inherited linear sort-response curve."""

    return a * x + b


CURVE_FUNCTIONS = {
    "exponential": exponential_curve,
    "saturating": saturating_curve,
    "linear": linear_curve,
}


def fit_sort_curves(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fit inherited two-parameter curves to each row's three sort scores."""

    sort_columns = ["fitness_sort1", "fitness_sort2", "fitness_sort3"]
    estimable = frame.loc[frame[sort_columns].notna().all(axis=1)]
    x_values = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    fits: List[Dict[str, object]] = []
    for row_index, row in estimable.iterrows():
        y_values = row[sort_columns].to_numpy(dtype=np.float64)
        for curve_name, curve_function in CURVE_FUNCTIONS.items():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", OptimizeWarning)
                    parameters, _ = curve_fit(curve_function, x_values, y_values)
                prediction = curve_function(x_values, *parameters)
                error = float(np.sum((prediction - y_values) ** 2))
                parameter_a, parameter_b = (float(value) for value in parameters)
            except (OverflowError, RuntimeError, ValueError, FloatingPointError):
                error = np.nan
                parameter_a = np.nan
                parameter_b = np.nan
            fits.append(
                {
                    "row_index": row_index,
                    "seq": row["seq"],
                    "curve": curve_name,
                    "parameter_a": parameter_a,
                    "parameter_b": parameter_b,
                    "squared_error": error,
                }
            )
    fit_table = pd.DataFrame(fits)
    if fit_table.empty:
        summary = pd.DataFrame(
            columns=("curve", "n_fitted", "mean_squared_error")
        )
    else:
        summary = (
            fit_table.groupby("curve", sort=False)["squared_error"]
            .agg(n_fitted="count", mean_squared_error="mean")
            .reset_index()
        )
    return fit_table, summary


def contains_proline_mutation(mutations: object) -> bool:
    """Return whether a mature mutation string introduces proline."""

    if not isinstance(mutations, str) or not mutations:
        return False
    return any(mutation.endswith("P") for mutation in mutations.split(","))


__all__ = [
    "CURVE_FUNCTIONS",
    "MergeResult",
    "TREND_LABELS",
    "add_variant_annotations",
    "calculate_fitness",
    "call_mature_mutations",
    "classify_fitness_trend",
    "contains_proline_mutation",
    "count_tag_substitutions",
    "fit_sort_curves",
    "merge_raw_variants",
    "translate_nt_sequence",
]
