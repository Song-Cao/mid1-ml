from __future__ import annotations

import numpy as np
import pandas as pd

from mid1.suggestion_properties import (
    apply_mutations,
    benjamini_hochberg,
    cliffs_delta,
    parse_mutation_set,
    reconstruct_single_selection_rule,
    score_inverse_folding,
)
from mid1.numbering import reference_sequence


def test_mutation_set_is_normalized_and_applied_in_mature_numbering() -> None:
    parent = reference_sequence("MID1sc13", construct=True)
    mutations = parse_mutation_set("G50A+M24T")
    assert mutations == ("M24T", "G50A")
    variant = apply_mutations(parent, mutations)
    assert variant[24 + 3] == "T"
    assert variant[50 + 3] == "A"
    assert variant[:4] == "MAGS"


def test_cliffs_delta_and_bh_have_known_answers() -> None:
    assert cliffs_delta([3, 4], [1, 2]) == 1.0
    assert cliffs_delta([1, 2], [3, 4]) == -1.0
    adjusted = benjamini_hochberg([0.01, 0.04, 0.03, np.nan])
    np.testing.assert_allclose(adjusted[:3], [0.03, 0.04, 0.04])
    assert np.isnan(adjusted[3])


def test_recalled_selection_rule_reports_failures_instead_of_forcing_exact_recall() -> None:
    singles = pd.DataFrame(
        {
            "mutation_set": ["D1A", "S2A", "P3A"],
            "ridge_rank": [1, 50, 30],
            "contrastive_rank": [30, 10, 30],
            "position": [1, 2, 3],
            "position_mutability": [1 / 19, 0.0, 1 / 19],
        }
    )
    suggestions = pd.DataFrame(
        {"variant_type": ["single", "single"], "mutation_set": ["D1A", "P3A"]}
    )
    positions = singles[["position", "position_mutability"]]
    reconstruction, summary = reconstruct_single_selection_rule(
        singles, suggestions, positions, rank_cutoff=20
    )
    assert reconstruction["rule_selected"].tolist() == [True, False, False]
    assert summary["recall"] == 0.5
    assert summary["unexplained"] == ["P3A"]


def test_inverse_folding_never_zero_fills_unmodeled_position_95() -> None:
    class FakeScorer:
        def log_probabilities(self, sequences):
            return np.zeros((len(sequences), 94, 20), dtype=np.float32)

        def residue_index(self, amino_acid: str) -> int:
            return "ACDEFGHIKLMNPQRSTVWY".index(amino_acid)

    parent = reference_sequence("MID1sc13", construct=True)
    variant = apply_mutations(parent, ("D95R",))
    scored = score_inverse_folding(
        pd.DataFrame({"sequence": [variant], "mutation_set": ["D95R"]}), FakeScorer()
    )
    assert scored.loc[0, "if_unmodeled_mutations"] == 1
    assert np.isnan(scored.loc[0, "if_loglik"])
