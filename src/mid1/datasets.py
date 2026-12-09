"""Deterministic variant splits and fold-safe pair construction."""

from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from crossfit.splits import mutation_count_extrapolation


def random_kfold_membership(
    variants: pd.DataFrame, *, n_folds: int, seed: int
) -> pd.DataFrame:
    """Assign non-parent variants to folds; parents receive fold -1 and stay in training."""
    required = {"seq", "parent", "parent_seq", "round_id"}
    missing = required - set(variants.columns)
    if missing:
        raise ValueError(f"variant table lacks split columns: {sorted(missing)}")
    membership = variants[["seq", "parent", "parent_seq", "round_id"]].copy()
    membership.insert(0, "variant_row", np.arange(len(membership), dtype=np.int64))
    membership["fold"] = -1
    for round_id, round_rows in membership.groupby("round_id", sort=True):
        assignable = round_rows.loc[round_rows["seq"].ne(round_rows["parent_seq"]), "variant_row"]
        if len(assignable) < n_folds:
            raise ValueError(f"{round_id} has fewer non-parent variants than folds")
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for fold, (_, test_local) in enumerate(splitter.split(assignable)):
            membership.loc[assignable.iloc[test_local].to_numpy(), "fold"] = fold
    if membership.loc[membership["seq"].eq(membership["parent_seq"]), "fold"].ne(-1).any():
        raise AssertionError("round parents must be pinned to training")
    logging.info("assigned %d non-parent variants across %d folds", (membership.fold >= 0).sum(), n_folds)
    return membership


def fold_rows(membership: pd.DataFrame, fold: int) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint positional train and test rows for one random fold."""
    train = membership.loc[membership["fold"].ne(fold), "variant_row"].to_numpy(dtype=np.int64)
    test = membership.loc[membership["fold"].eq(fold), "variant_row"].to_numpy(dtype=np.int64)
    if np.intersect1d(train, test).size:
        raise AssertionError("a variant spans the train/test boundary")
    return train, test


def mutation_count_membership(variants: pd.DataFrame, k: int) -> np.ndarray:
    """Reuse CROSSFIT mutation-count extrapolation with MID1's nham column."""
    return mutation_count_extrapolation(
        variants.assign(n_mutations=variants["nham"])[["n_mutations"]], k
    )


def construct_hamming_distance(first: str, second: str) -> int:
    """Count differing amino acids over the full 99-residue construct."""
    left, right = str(first).rstrip("*"), str(second).rstrip("*")
    if len(left) != 99 or len(right) != 99:
        raise ValueError("pair distances require 99-aa constructs")
    return sum(a != b for a, b in zip(left, right))


def pair_rows(
    variants: pd.DataFrame,
    rows: Iterable[int],
    *,
    max_distance: int | None,
) -> pd.DataFrame:
    """Enumerate unordered within-set pairs with fitness difference B minus A."""
    selected = np.asarray(list(rows), dtype=np.int64)
    first_local, second_local = np.triu_indices(len(selected), k=1)
    first = selected[first_local]
    second = selected[second_local]
    sequences = variants["seq"].astype(str).str.rstrip("*").to_numpy()
    if max_distance is not None:
        keep = np.fromiter(
            (
                sum(a != b for a, b in zip(sequences[i], sequences[j])) <= max_distance
                for i, j in zip(first, second)
            ),
            dtype=bool,
            count=len(first),
        )
        first, second = first[keep], second[keep]
    fitness = variants["fitness_average"].to_numpy(dtype=float)
    return pd.DataFrame(
        {
            "row_A": first,
            "row_B": second,
            "seq_A": variants.iloc[first]["seq"].to_numpy(),
            "seq_B": variants.iloc[second]["seq"].to_numpy(),
            "fitness_A": fitness[first],
            "fitness_B": fitness[second],
            "fitness_delta": fitness[second] - fitness[first],
        }
    )


def pair_index_arrays(
    sequences: np.ndarray,
    rows: Iterable[int],
    *,
    max_distance: int | None,
    group_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return compact unordered pair rows, optionally restricted within groups."""
    selected = np.asarray(list(rows), dtype=np.int64)
    first_local, second_local = np.triu_indices(len(selected), k=1)
    first, second = selected[first_local], selected[second_local]
    if group_ids is not None:
        groups = np.asarray(group_ids)
        if len(groups) != len(sequences):
            raise ValueError("group_ids must align with sequences")
        within_group = groups[first] == groups[second]
        first, second = first[within_group], second[within_group]
    if max_distance is not None:
        stripped = [str(sequence).rstrip("*") for sequence in sequences]
        if any(len(sequence) != 99 for sequence in stripped):
            raise ValueError("pair distances require 99-aa constructs")
        encoded = np.frombuffer("".join(stripped).encode("ascii"), dtype=np.uint8).reshape(
            len(stripped), 99
        )
        keep = np.empty(len(first), dtype=bool)
        chunk_size = 100_000
        for start in range(0, len(first), chunk_size):
            stop = min(start + chunk_size, len(first))
            distances = np.count_nonzero(
                encoded[first[start:stop]] != encoded[second[start:stop]], axis=1
            )
            keep[start:stop] = distances <= max_distance
        first, second = first[keep], second[keep]
    return first, second
