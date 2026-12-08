#!/usr/bin/env python3
"""Generate three parent-relative inverse-folding scores against 5OD1."""

from __future__ import annotations

import argparse
import gc
import hashlib
from pathlib import Path

import torch

from mid1.features.artifacts import (
    assert_shared_sequence_coverage,
    write_parent_feature_artifact,
)
from mid1.features.pipeline import load_feature_records
from mid1.features.structure import LigandMPNNScorer, parent_relative_structure_score
from mid1.utils import PATHS, load_config, seed_everything


def _assert_sha256(path: Path, expected: str) -> None:
    observed = hashlib.sha256(path.read_bytes()).hexdigest()
    if observed != expected:
        raise ValueError(f"checkpoint checksum mismatch for {path.name}: {observed}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--config", default="configs/features.yaml")
    arguments = parser.parse_args()
    if arguments.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    config = load_config(arguments.config)
    seed_everything(int(config["seed"]))
    structure_config = config["structure"]
    structure_root = PATHS.features.parent / "structures"
    records = load_feature_records(PATHS.processed)
    requests = records[["seq", "parent", "parent_seq"]]
    specifications = (
        ("ligandmpnn", "ligand_mpnn", True),
        ("ligandmpnn_no_ts", "ligand_mpnn", True),
        ("proteinmpnn", "protein_mpnn", False),
    )
    for name, model_type, use_atom_context in specifications:
        checkpoint_key = "ligandmpnn" if model_type == "ligand_mpnn" else "proteinmpnn"
        checkpoint = arguments.checkpoint_root / str(
            structure_config["checkpoints"][checkpoint_key]
        )
        _assert_sha256(checkpoint, str(structure_config["checkpoint_sha256"][checkpoint_key]))
        scorer = LigandMPNNScorer(
            arguments.repository,
            structure_root / f"5OD1_chainA_{name}.pdb",
            checkpoint,
            model_type=model_type,
            use_atom_context=use_atom_context,
            batch_size=int(structure_config["score_batch_size"]),
            cutoff_angstrom=float(structure_config["cutoff_angstrom"]),
            device=arguments.device,
        )
        output = PATHS.features / f"if_loglik_{name}.npy"
        write_parent_feature_artifact(
            output,
            requests,
            lambda values, parents, active_scorer=scorer: parent_relative_structure_score(
                values, parents, active_scorer
            ),
            backbone=name,
            checkpoint=checkpoint.name,
            config=config,
            definition_version=str(config["definition_version"]),
        )
        assert_shared_sequence_coverage(PATHS.features / "onehot_sequence.npy", output)
        del scorer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
