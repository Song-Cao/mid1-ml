"""CROSSFIT split helpers reused by the MID1 benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd


def mutation_count_extrapolation(df: pd.DataFrame, k: int) -> np.ndarray:
    """Return 0 for training rows with <= k mutations and 1 for extrapolation rows."""
    n_mutations = df["n_mutations"].to_numpy()
    split = np.where(n_mutations <= k, 0, 1)
    if (split == 1).sum() == 0:
        return np.full(len(df), -1, dtype=int)
    return split
