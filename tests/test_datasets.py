from __future__ import annotations

import pandas as pd

from mid1.datasets import fold_rows, mutation_count_membership, pair_rows, random_kfold_membership


def _variants() -> pd.DataFrame:
    parent = "MAGS" + "A" * 95 + "*"
    rows = []
    for row in range(11):
        sequence = parent if row == 0 else parent[: row + 3] + "C" + parent[row + 4 :]
        rows.append(
            {
                "seq": sequence,
                "parent": "MID1sc12",
                "parent_seq": parent,
                "round_id": "r3",
                "nham": 0 if row == 0 else row % 4 + 1,
                "fitness_average": float(row),
            }
        )
    return pd.DataFrame(rows)


def test_random_folds_pin_parent_and_cover_each_other_variant_once():
    variants = _variants()
    membership = random_kfold_membership(variants, n_folds=5, seed=42)
    assert membership.loc[0, "fold"] == -1
    assert sorted(membership.loc[1:, "fold"].tolist()) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    seen = []
    for fold in range(5):
        train, test = fold_rows(membership, fold)
        assert 0 in train
        assert not set(train) & set(test)
        pairs = pair_rows(variants, train, max_distance=None)
        assert set(pairs.row_A).issubset(train)
        assert set(pairs.row_B).issubset(train)
        seen.extend(test)
    assert sorted(seen) == list(range(1, 11))


def test_mutation_count_split_reuses_crossfit_semantics():
    split = mutation_count_membership(_variants(), 2)
    expected = [0 if value <= 2 else 1 for value in _variants().nham]
    assert split.tolist() == expected
