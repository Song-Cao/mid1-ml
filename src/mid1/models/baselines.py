"""Training-only selection for linear and random-forest benchmark arms."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from itertools import product

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def fit_ridge(
    features: np.ndarray, targets: np.ndarray, *, alphas: Sequence[float]
) -> tuple[Pipeline, dict[str, float]]:
    """Fit standardized RidgeCV using generalized cross-validation on training variants."""
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.asarray(alphas, dtype=float), cv=None)),
        ]
    )
    model.fit(np.asarray(features, dtype=np.float32), np.asarray(targets, dtype=float))
    return model, {"alpha": float(model.named_steps["ridge"].alpha_)}


def assert_interior_ridge_alpha(alpha: float, alphas: Sequence[float]) -> None:
    """Assert that RidgeCV did not select either boundary of its search grid."""
    values = np.sort(np.asarray(alphas, dtype=float))
    if len(values) < 3:
        raise ValueError("ridge alpha grid requires at least three values")
    if float(alpha) in {float(values[0]), float(values[-1])}:
        raise AssertionError(
            f"selected ridge alpha {alpha:g} lies on grid boundary "
            f"[{values[0]:g}, {values[-1]:g}]"
        )


def fit_random_forest(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    grid: Mapping[str, object],
    seed: int,
) -> tuple[RandomForestRegressor, dict[str, float]]:
    """Select an EVOLVEpro-style forest by training-only out-of-bag R-squared."""
    candidates = list(product(grid["max_features"], grid["min_samples_leaf"]))
    if not candidates:
        raise ValueError("random-forest grid must contain at least one configuration")
    available_cpus = os.cpu_count() or 1
    outer_jobs = min(len(candidates), available_cpus)
    tree_jobs = max(1, available_cpus // outer_jobs)
    feature_values = np.asarray(features, dtype=np.float32)
    target_values = np.asarray(targets, dtype=float)

    def fit_candidate(max_features: float, min_samples_leaf: int) -> RandomForestRegressor:
        model = RandomForestRegressor(
            n_estimators=int(grid["n_estimators"]),
            criterion=str(grid["criterion"]),
            max_features=float(max_features),
            min_samples_leaf=int(min_samples_leaf),
            bootstrap=True,
            oob_score=True,
            n_jobs=tree_jobs,
            random_state=seed,
        )
        return model.fit(feature_values, target_values)

    models = Parallel(n_jobs=outer_jobs, prefer="threads")(
        delayed(fit_candidate)(float(max_features), int(min_samples_leaf))
        for max_features, min_samples_leaf in candidates
    )
    best_index = int(np.argmax([model.oob_score_ for model in models]))
    best_model = models[best_index]
    max_features, min_samples_leaf = candidates[best_index]
    return best_model, {
        "max_features": float(max_features),
        "min_samples_leaf": int(min_samples_leaf),
        "oob_r_squared": float(best_model.oob_score_),
    }
