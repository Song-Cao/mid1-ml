from __future__ import annotations

import torch

from mid1.models.neural import CTContrastive, DifferenceMLP, MLPRegressor, ResidueCNN


def test_absolute_neural_models_return_one_value_per_variant():
    assert MLPRegressor(8, 4, 0.1)(torch.ones(3, 8)).shape == (3,)
    assert ResidueCNN(8, 16, 0.1)(torch.ones(3, 101, 8)).shape == (3,)


def test_difference_mlp_is_antisymmetric_and_zero_on_identical_inputs():
    model = DifferenceMLP(8, 4, 0.0).eval()
    first, second = torch.randn(3, 8), torch.randn(3, 8)
    torch.testing.assert_close(model(first, second), -model(second, first))
    torch.testing.assert_close(model(first, first), torch.zeros(3))


def test_both_inherited_ct_definitions_accept_residue_pairs():
    first, second = torch.randn(2, 101, 16), torch.randn(2, 101, 16)
    linear = CTContrastive(
        16,
        stem="linear",
        d_model=16,
        nhead=4,
        dim_ff=32,
        blocks=6,
        dropout=0.0,
        use_first_fitness=True,
    ).eval()
    conv = CTContrastive(
        16,
        stem="conv",
        d_model=16,
        nhead=4,
        dim_ff=32,
        blocks=1,
        dropout=0.0,
        use_first_fitness=False,
    ).eval()
    assert linear(first, second, torch.zeros(2)).shape == (2,)
    assert conv(first, second).shape == (2,)
