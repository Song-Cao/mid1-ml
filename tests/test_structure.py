from __future__ import annotations

import json

import numpy as np
import pytest

from mid1.features.structure import (
    SELECTIONS,
    parent_relative_structure_score,
    pdb_to_mature_mapping,
    prepare_5od1,
)
from mid1.numbering import reference_sequence
from mid1.utils import PROJECT_ROOT

CIF_PATH = PROJECT_ROOT / "data" / "structures" / "5OD1.cif"


@pytest.mark.skipif(not CIF_PATH.exists(), reason="5OD1 is fetched during CPU feature validation")
def test_5od1_mapping_matches_every_modeled_mid1sc10_residue():
    mapping = pdb_to_mature_mapping(CIF_PATH)
    modeled = mapping[mapping["modeled"]]
    assert modeled["mature_position"].tolist() == list(range(1, 95))
    assert mapping.loc[~mapping["modeled"], "mature_position"].tolist() == [95]
    assert (modeled["pdb_residue"] == modeled["reference_residue"]).all()


@pytest.mark.skipif(not CIF_PATH.exists(), reason="5OD1 is fetched during CPU feature validation")
def test_exact_structure_selections_retain_zinc_and_optionally_ts_analogue(tmp_path):
    prepare_5od1(CIF_PATH, tmp_path)
    manifest = json.loads((tmp_path / "5OD1_selection_manifest.json").read_text())
    assert manifest["selections"]["ligandmpnn"]["hetero_residues"] == [
        "ZN:A:101",
        "9RQ:A:102",
    ]
    assert manifest["selections"]["ligandmpnn_no_ts"]["hetero_residues"] == ["ZN:A:101"]
    assert manifest["selections"]["proteinmpnn"]["hetero_residues"] == []
    assert tuple(selection.name for selection in SELECTIONS) == (
        "ligandmpnn",
        "ligandmpnn_no_ts",
        "proteinmpnn",
    )


def test_structure_scores_are_variant_minus_parent_and_parent_is_zero():
    parent = reference_sequence("MID1sc10", construct=True)
    variant = parent[:10] + "A" + parent[11:]
    scorer = lambda sequences, positions: np.asarray(
        [sum(ord(sequence[position]) for position in selected) for sequence, selected in zip(sequences, positions)]
    )
    scores = parent_relative_structure_score(
        [parent, variant], [parent, parent], scorer
    )
    assert scores[0, 0] == 0.0
    assert scores[1, 0] == ord(variant[10]) - ord(parent[10])


def test_structure_scores_report_tag_and_mature_95_as_unmodelled_gaps():
    parent = reference_sequence("MID1sc10", construct=True)
    tag_variant = "A" + parent[1:]
    terminal_variant = parent[:-1] + ("A" if parent[-1] != "A" else "C")
    seen_positions = []

    def scorer(sequences, positions):
        seen_positions.extend(positions)
        return np.zeros(len(sequences))

    scores = parent_relative_structure_score(
        [tag_variant, terminal_variant], [parent, parent], scorer
    )
    np.testing.assert_array_equal(scores, np.zeros((2, 1), dtype=np.float32))
    assert seen_positions == [(), (), (), ()]
