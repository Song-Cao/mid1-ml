from __future__ import annotations

import numpy as np

from mid1.models.baselines import fit_random_forest, fit_ridge


def test_ridge_selects_training_only_alpha_and_fits_linear_signal():
    features = np.arange(40, dtype=np.float32).reshape(20, 2)
    targets = features[:, 0] - 0.5 * features[:, 1]
    model, selected = fit_ridge(features, targets, alphas=[0.01, 1.0])
    assert selected["alpha"] in {0.01, 1.0}
    np.testing.assert_allclose(model.predict(features), targets, atol=0.1)


def test_random_forest_selects_by_oob_without_evaluation_rows():
    rng = np.random.default_rng(2)
    features = rng.normal(size=(80, 3)).astype(np.float32)
    targets = features[:, 0] ** 2 + features[:, 1]
    model, selected = fit_random_forest(
        features,
        targets,
        grid={
            "n_estimators": 30,
            "criterion": "friedman_mse",
            "max_features": [0.5, 1.0],
            "min_samples_leaf": [1],
        },
        seed=3,
    )
    assert model.oob_score_ == selected["oob_r_squared"]
    assert selected["max_features"] in {0.5, 1.0}
