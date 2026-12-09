from __future__ import annotations

import numpy as np
import torch
from types import SimpleNamespace

from mid1.features.language_model import (
    construct_difference_indices,
    mean_pool,
    mutation_pool,
    mutation_token_indices,
    parent_relative_pll,
    residue_delta,
    esmc_scorer,
)
from mid1.numbering import mature_to_construct, reference_sequence


def _deterministic_masked_scorer(sequences, positions, batch_size):
    outputs = []
    for start in range(0, len(sequences), batch_size):
        for sequence, position in zip(
            sequences[start : start + batch_size], positions[start : start + batch_size]
        ):
            outputs.append(-0.01 * sum(map(ord, sequence)) + 0.1 * position + ord(sequence[position]))
    return np.asarray(outputs, dtype=np.float64)


class _TinyMaskedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.lookup = {residue: index + 1 for index, residue in enumerate("ACDEFGHIKLMNPQRSTVWY")}
        self.tokenizer = SimpleNamespace(mask_token_id=23)

    def _tokenize(self, sequences):
        return torch.tensor(
            [[21, *[self.lookup[residue] for residue in sequence], 22] for sequence in sequences]
        )

    def forward(self, sequence_tokens):
        vocabulary = torch.arange(24, dtype=torch.float32, device=sequence_tokens.device)
        context = sequence_tokens.float().sum(dim=1)[:, None, None] * 0.0001
        logits = vocabulary[None, None, :] + context.expand(
            len(sequence_tokens), sequence_tokens.shape[1], 24
        )
        return SimpleNamespace(sequence_logits=logits)


def test_batched_pll_matches_unbatched_for_twenty_variants():
    parent = reference_sequence("MID1sc10", construct=True)
    variants = []
    for mature_position in range(1, 21):
        construct_index = mature_to_construct(mature_position) - 1
        replacement = "A" if parent[construct_index] != "A" else "C"
        variants.append(parent[:construct_index] + replacement + parent[construct_index + 1 :])
    parents = [parent] * len(variants)
    scorer = esmc_scorer(_TinyMaskedModel())
    batched = parent_relative_pll(variants, parents, scorer, batch_size=7)
    unbatched = parent_relative_pll(variants, parents, scorer, batch_size=1)
    assert len(variants) >= 20
    np.testing.assert_allclose(batched, unbatched, atol=1e-5, rtol=0.0)


def test_mutpool_uses_bos_aware_mature_plus_four_index():
    parent = reference_sequence("MID1sc10", construct=True)
    mature_position = 6
    construct_index = mature_to_construct(mature_position) - 1
    variant = parent[:construct_index] + "E" + parent[construct_index + 1 :]
    assert mutation_token_indices(variant, parent) == (mature_position + 4,)
    residue = np.arange(101 * 3, dtype=np.float32).reshape(1, 101, 3)
    pooled = mutation_pool(residue, [variant], [parent])
    np.testing.assert_array_equal(pooled[0], residue[0, mature_position + 4])


def test_parent_row_has_zero_scores_but_tag_variant_contributes_to_pll():
    parent = reference_sequence("MID1sc10", construct=True)
    tag_variant = "A" + parent[1:]
    residue = np.ones((2, 101, 4), dtype=np.float32)
    pooled = mutation_pool(residue, [parent, tag_variant], [parent, parent])
    np.testing.assert_array_equal(pooled, np.zeros_like(pooled))
    assert construct_difference_indices(tag_variant, parent) == (0,)
    pll = parent_relative_pll(
        [parent, tag_variant], [parent, parent], _deterministic_masked_scorer, batch_size=2
    )
    assert pll[0, 0] == 0.0
    assert pll[1, 0] != 0.0


def test_mean_and_delta_compute_in_float32():
    variant = np.arange(2 * 101 * 3, dtype=np.float16).reshape(2, 101, 3)
    parent = np.ones_like(variant)
    assert mean_pool(variant).dtype == np.float32
    delta = residue_delta(variant, parent)
    assert delta.dtype == np.float32
    np.testing.assert_allclose(delta, variant.astype(np.float32) - 1.0)
