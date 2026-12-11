"""CPU-only positional sequence descriptors."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AAINDEX_CHANNELS = 19


def _validated_constructs(sequences: Sequence[str]) -> list[str]:
    values = [str(sequence) for sequence in sequences]
    if not values:
        raise ValueError("at least one sequence is required")
    if any(len(sequence) != 99 for sequence in values):
        raise ValueError("features require 99-aa constructs without a terminal stop")
    invalid = sorted(set("".join(values)) - set(AMINO_ACIDS))
    if invalid:
        raise ValueError(f"non-standard amino-acid characters: {invalid}")
    return values


def load_aaindex_table(path: str | Path) -> pd.DataFrame:
    """Load the frozen standardized Georgiev 20-by-19 descriptor table."""
    table = pd.read_csv(path).set_index("amino_acid")
    if table.shape != (20, AAINDEX_CHANNELS) or set(table.index) != set(AMINO_ACIDS):
        raise ValueError("AAindex table must contain 20 amino acids by 19 descriptors")
    values = table.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("AAindex table contains non-finite values")
    if not np.allclose(values.mean(axis=0), 0.0, atol=1e-10):
        raise ValueError("AAindex descriptor columns are not centered")
    if not np.allclose(values.var(axis=0), 1.0, atol=1e-10):
        raise ValueError("AAindex descriptor columns lack unit population variance")
    return table.loc[list(AMINO_ACIDS)]


def onehot(sequences: Sequence[str]) -> np.ndarray:
    """Encode N 99-aa constructs as an unscaled float32 array of shape N by 1980."""
    values = _validated_constructs(sequences)
    lookup = {residue: index for index, residue in enumerate(AMINO_ACIDS)}
    encoded = np.zeros((len(values), 99, 20), dtype=np.float32)
    positions = np.arange(99)
    for row, sequence in enumerate(values):
        encoded[row, positions, [lookup[residue] for residue in sequence]] = 1.0
    return encoded.reshape(len(values), -1)


def aaindex(sequences: Sequence[str], table: pd.DataFrame) -> np.ndarray:
    """Encode N 99-aa constructs as unscaled AAindex values of shape N by 1881."""
    values = _validated_constructs(sequences)
    if table.shape != (20, AAINDEX_CHANNELS) or set(table.index) != set(AMINO_ACIDS):
        raise ValueError("AAindex table must contain 20 amino acids by 19 descriptors")
    lookup = {
        residue: table.loc[residue].to_numpy(dtype=np.float32)
        for residue in AMINO_ACIDS
    }
    return np.asarray(
        [[lookup[residue] for residue in sequence] for sequence in values],
        dtype=np.float32,
    ).reshape(len(values), -1)
