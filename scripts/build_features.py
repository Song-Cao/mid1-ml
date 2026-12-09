#!/usr/bin/env python3
"""Build deterministic CPU sequence features with explicit sequence keys."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import pandas as pd

from mid1.features.artifacts import write_feature_artifact
from mid1.features.descriptors import aaindex, load_aaindex_table, onehot
from mid1.numbering import REFERENCE_SEQUENCES, reference_sequence
from mid1.utils import PATHS, PROJECT_ROOT, load_config

LOGGER = logging.getLogger(__name__)


def _feature_sequences() -> list[str]:
    sequences: list[str] = []
    for round_id in ("r1", "r2", "r3"):
        path = PATHS.processed / f"variant_data_{round_id}.csv"
        table = pd.read_csv(path, usecols=["seq", "fitness_estimable"])
        selected = table.loc[table["fitness_estimable"].astype(bool), "seq"].astype(str)
        LOGGER.info("%s: selected %d of %d estimable rows", round_id, len(selected), len(table))
        sequences.extend(selected)
    sequences.extend(
        reference_sequence(name, construct=True, stop=True)
        for name in REFERENCE_SEQUENCES
    )
    LOGGER.info("feature input: %d records, %d unique sequences", len(sequences), len(set(sequences)))
    return sequences


def build_cpu_features(
    sequences: Sequence[str], *, config_path: str | Path = "configs/features.yaml"
) -> None:
    """Write keyed one-hot and AAindex arrays for arbitrary canonical sequences."""
    config = load_config(config_path)
    aaindex_path = PROJECT_ROOT / str(config["aaindex_table"])
    table = load_aaindex_table(aaindex_path)
    common = {
        "backbone": "sequence",
        "checkpoint": "not_applicable",
        "config": config,
        "definition_version": str(config["definition_version"]),
    }
    write_feature_artifact(
        PATHS.features / "onehot_sequence.npy", sequences, onehot, **common
    )
    write_feature_artifact(
        PATHS.features / "aaindex_sequence.npy",
        sequences,
        lambda values: aaindex(values, table),
        **common,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/features.yaml")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    build_cpu_features(_feature_sequences(), config_path=arguments.config)


if __name__ == "__main__":
    main()
