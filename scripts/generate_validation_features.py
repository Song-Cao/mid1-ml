#!/usr/bin/env python3
"""Generate ESM-2 mean features for the external first-24 candidate set."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from mid1.features.artifacts import write_feature_artifact
from mid1.features.language_model import extract_esm2_residue, load_esm2, mean_pool
from mid1.utils import PATHS, load_config, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--config", default="configs/features.yaml")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    seed_everything(int(config["seed"]))
    candidates = pd.read_csv(arguments.candidates)
    sequences = candidates["seq"].drop_duplicates().tolist()
    specification = config["backbones"]["esm2"]
    model = load_esm2(str(specification["checkpoint"]), arguments.device)

    def build(requested: list[str]):
        residue = extract_esm2_residue(
            model,
            [sequence[:-1] for sequence in requested],
            batch_size=int(config["batch_size"]["esm2_embeddings"]),
        )
        return mean_pool(residue)

    write_feature_artifact(
        PATHS.features / "external_first24_mean_esm2.npy",
        sequences,
        build,
        backbone="esm2",
        checkpoint=str(specification["checkpoint"]),
        config=config,
        definition_version=str(config["definition_version"]),
    )


if __name__ == "__main__":
    main()
