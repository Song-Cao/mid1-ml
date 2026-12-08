#!/usr/bin/env python3
"""Generate keyed ESM-2 and ESM-C features on a CUDA device."""

from __future__ import annotations

import argparse
import logging
from functools import partial

import torch

from crossfit.esmc import load_esmc
from mid1.features.language_model import (
    esmc_scorer,
    esm2_masked_log_probabilities,
    extract_esm2_residue,
    extract_esmc_residue,
    load_esm2,
)
from mid1.features.pipeline import build_backbone_features, load_feature_records
from mid1.utils import PATHS, load_config, seed_everything


def generate(backbone: str, device: str, config_path: str) -> None:
    """Generate all embedding forms and PLL for one configured backbone."""
    config = load_config(config_path)
    seed_everything(int(config["seed"]))
    records = load_feature_records(PATHS.processed)
    backbone_config = config["backbones"][backbone]
    batches = config["batch_size"]
    if backbone == "esm2":
        bundle = load_esm2(str(backbone_config["checkpoint"]), device)
        extractor = partial(
            extract_esm2_residue,
            bundle,
            batch_size=int(batches["esm2_embeddings"]),
        )
        scorer = partial(esm2_masked_log_probabilities, bundle)
    elif backbone == "esmc":
        model = load_esmc(str(backbone_config["model_name"]), device)
        extractor = partial(
            extract_esmc_residue,
            model,
            batch_size=int(batches["esmc_embeddings"]),
        )
        scorer = esmc_scorer(model)
    else:
        raise ValueError(f"unknown backbone: {backbone}")
    build_backbone_features(
        records,
        backbone=backbone,
        checkpoint=str(backbone_config["checkpoint"]),
        config=config,
        output_root=PATHS.features,
        extractor=extractor,
        scorer=scorer,
        pll_batch_size=int(batches["masked_sequences"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=("esm2", "esmc", "all"), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--config", default="configs/features.yaml")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if arguments.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    selected = ("esm2", "esmc") if arguments.backbone == "all" else (arguments.backbone,)
    for backbone in selected:
        generate(backbone, arguments.device, arguments.config)


if __name__ == "__main__":
    main()
