#!/usr/bin/env python3
"""Regenerate construct-difference PLL scores without rebuilding embeddings."""

from __future__ import annotations

import argparse
from functools import partial

from crossfit.esmc import load_esmc
from mid1.features.artifacts import assert_shared_sequence_coverage, write_parent_feature_artifact
from mid1.features.language_model import (
    esmc_scorer,
    esm2_masked_log_probabilities,
    load_esm2,
    parent_relative_pll,
)
from mid1.features.pipeline import load_feature_records
from mid1.utils import PATHS, load_config, seed_everything


def generate_pll(backbone: str, device: str, config_path: str) -> None:
    """Write one construct-difference PLL artefact keyed by sequence and parent."""
    config = load_config(config_path)
    seed_everything(int(config["seed"]))
    records = load_feature_records(PATHS.processed)
    requests = records[["seq", "parent", "parent_seq"]]
    backbone_config = config["backbones"][backbone]
    batch_size = int(config["batch_size"]["masked_sequences"])
    if backbone == "esm2":
        bundle = load_esm2(str(backbone_config["checkpoint"]), device)
        scorer = partial(esm2_masked_log_probabilities, bundle)
    elif backbone == "esmc":
        scorer = esmc_scorer(load_esmc(str(backbone_config["model_name"]), device))
    else:
        raise ValueError(f"unknown backbone: {backbone}")
    output = PATHS.features / f"pll_{backbone}.npy"
    write_parent_feature_artifact(
        output,
        requests,
        lambda sequences, parents: parent_relative_pll(
            sequences, parents, scorer, batch_size=batch_size
        ).astype("float32"),
        backbone=backbone,
        checkpoint=str(backbone_config["checkpoint"]),
        config=config,
        definition_version="2-construct-differences",
    )
    assert_shared_sequence_coverage(PATHS.features / "onehot_sequence.npy", output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=("esm2", "esmc", "all"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--config", default="configs/features.yaml")
    arguments = parser.parse_args()
    selected = ("esm2", "esmc") if arguments.backbone == "all" else (arguments.backbone,)
    for backbone in selected:
        generate_pll(backbone, arguments.device, arguments.config)


if __name__ == "__main__":
    main()
