#!/usr/bin/env python3
"""Fetch, verify and prepare the three exact 5OD1 structural selections."""

from __future__ import annotations

from mid1.features.structure import fetch_structure, prepare_5od1
from mid1.utils import PATHS, load_config


def main() -> None:
    config = load_config("configs/features.yaml")["structure"]
    structure_root = PATHS.features.parent / "structures"
    cif_path = fetch_structure(
        str(config["source_url"]),
        structure_root / "5OD1.cif",
        str(config["source_sha256"]),
    )
    manifest = prepare_5od1(cif_path, structure_root)
    print(
        f"5OD1 chain {manifest['chain']}: {len(manifest['mapped_positions'])} mapped; "
        f"gaps {manifest['explicit_gaps']}"
    )


if __name__ == "__main__":
    main()
