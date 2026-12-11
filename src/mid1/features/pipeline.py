"""Feature-record assembly and one-pass backbone extraction."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from mid1.features.artifacts import (
    assert_shared_sequence_coverage,
    canonical_sequence,
    write_feature_artifact,
    write_parent_feature_artifact,
)
from mid1.features.language_model import mean_pool, mutation_pool, parent_relative_pll, residue_delta
from mid1.numbering import reference_sequence

LOGGER = logging.getLogger(__name__)
ROUND_PARENTS = {"r1": "MID1sc10", "r2": "MID1sc11", "r3": "MID1sc12"}


def load_feature_records(processed_root: str | Path) -> pd.DataFrame:
    """Load the 4,514 estimable records with parent identifiers and sequences."""
    frames: list[pd.DataFrame] = []
    root = Path(processed_root)
    for round_id, parent in ROUND_PARENTS.items():
        table = pd.read_csv(root / f"variant_data_{round_id}.csv")
        selected = table.loc[table["fitness_estimable"].astype(bool)].copy()
        LOGGER.info("%s feature rows: %d of %d", round_id, len(selected), len(table))
        selected["parent"] = parent
        selected["parent_seq"] = reference_sequence(parent, construct=True, stop=True)
        frames.append(selected)
    records = pd.concat(frames, ignore_index=True)
    if records.duplicated(["seq", "parent"]).any():
        raise ValueError("canonical data contain duplicate sequence-parent records")
    return records


def build_backbone_features(
    records: pd.DataFrame,
    *,
    backbone: str,
    checkpoint: str,
    config: Mapping[str, object],
    output_root: str | Path,
    extractor: Callable[[Sequence[str]], np.ndarray],
    scorer: Callable[[Sequence[str], Sequence[int], int], np.ndarray],
    pll_batch_size: int,
) -> None:
    """Extract one backbone once and write all keyed absolute and relative features."""
    root = Path(output_root)
    canonical = sorted({canonical_sequence(value) for value in records["seq"]})
    constructs = [value[:-1] for value in canonical]
    residue = np.asarray(extractor(constructs), dtype=np.float32)
    if residue.shape[:2] != (len(canonical), 101):
        raise ValueError(f"{backbone} residue output must have shape N by 101 by d")
    lookup = {sequence: row for row, sequence in enumerate(canonical)}

    def select(sequences: Sequence[str]) -> np.ndarray:
        rows = [lookup[canonical_sequence(sequence)] for sequence in sequences]
        return residue[rows]

    common = {
        "backbone": backbone,
        "checkpoint": checkpoint,
        "config": config,
        "definition_version": str(config["definition_version"]),
    }
    residue_path = root / f"residue_{backbone}.npy"
    write_feature_artifact(
        residue_path,
        canonical,
        lambda values: select(values).astype(np.float16),
        **common,
    )
    write_feature_artifact(
        root / f"mean_{backbone}.npy",
        canonical,
        lambda values: mean_pool(select(values)),
        **common,
    )

    relative_requests = records[["seq", "parent", "parent_seq"]]
    write_parent_feature_artifact(
        root / f"residue_delta_{backbone}.npy",
        relative_requests,
        lambda values, parents: residue_delta(select(values), select(parents)).astype(np.float16),
        **common,
    )
    write_parent_feature_artifact(
        root / f"mutpool_{backbone}.npy",
        relative_requests,
        lambda values, parents: mutation_pool(select(values), values, parents),
        **common,
    )
    write_parent_feature_artifact(
        root / f"pll_{backbone}.npy",
        relative_requests,
        lambda values, parents: parent_relative_pll(
            values, parents, scorer, batch_size=pll_batch_size
        ).astype(np.float32),
        **common,
    )
    assert_shared_sequence_coverage(residue_path, root / f"pll_{backbone}.npy")
