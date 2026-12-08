from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from mid1.features.artifacts import (
    canonical_sequence,
    load_feature,
    sequence_index_checksum,
    write_feature_artifact,
)
from mid1.features.descriptors import aaindex, load_aaindex_table, onehot
from mid1.numbering import reference_sequence
from mid1.utils import PROJECT_ROOT

AAINDEX_PATH = PROJECT_ROOT / "configs" / "aaindex_georgiev_2009_standardized.csv"


def test_cpu_descriptors_have_binding_shapes_and_are_unscaled():
    sequences = [
        reference_sequence("MID1sc10", construct=True),
        reference_sequence("MID1sc13", construct=True),
    ]
    table = load_aaindex_table(AAINDEX_PATH)
    onehot_values = onehot(sequences)
    aaindex_values = aaindex(sequences, table)
    assert onehot_values.shape == (2, 1980)
    assert aaindex_values.shape == (2, 1881)
    assert onehot_values.dtype == np.float32
    assert aaindex_values.dtype == np.float32
    assert np.all(onehot_values.reshape(2, 99, 20).sum(axis=2) == 1)


def test_free_standing_and_dataset_strings_produce_identical_features():
    sequence = reference_sequence("MID1sc12", construct=True)
    from_dataset = pd.Series([sequence]).iloc[0]
    np.testing.assert_array_equal(onehot([from_dataset]), onehot([str(sequence)]))


def test_canonical_keys_accept_only_construct_with_optional_terminal_stop():
    sequence = reference_sequence("MID1sc10", construct=True)
    assert canonical_sequence(sequence) == sequence + "*"
    assert canonical_sequence(sequence + "*") == sequence + "*"
    with pytest.raises(ValueError):
        canonical_sequence(sequence[1:])
    with pytest.raises(ValueError):
        canonical_sequence(sequence[:-1] + "X")


def test_index_checksum_depends_on_explicit_mapping():
    sequence_a = reference_sequence("MID1sc10", construct=True, stop=True)
    sequence_b = reference_sequence("MID1sc11", construct=True, stop=True)
    first = pd.DataFrame({"seq": [sequence_a, sequence_b], "row": [0, 1]})
    second = pd.DataFrame({"seq": [sequence_b, sequence_a], "row": [0, 1]})
    assert sequence_index_checksum(first) != sequence_index_checksum(second)


def test_keyed_writer_and_loader_join_without_row_order_assumption(tmp_path):
    pytest.importorskip("pyarrow")
    sequence_a = reference_sequence("MID1sc10", construct=True, stop=True)
    sequence_b = reference_sequence("MID1sc11", construct=True, stop=True)
    output = tmp_path / "onehot_sequence.npy"
    sidecar = write_feature_artifact(
        output,
        [sequence_b, sequence_a, sequence_b],
        onehot,
        backbone="sequence",
        checkpoint="not_applicable",
        config={"seed": 42},
    )
    requested = load_feature(output, [sequence_b, sequence_a, sequence_b])
    expected = onehot([sequence_b[:-1], sequence_a[:-1], sequence_b[:-1]])
    np.testing.assert_array_equal(requested, expected)
    assert sidecar["sequence_count"] == 2
    assert json.loads((tmp_path / "manifest.json").read_text())["artefacts"]
    with pytest.raises(KeyError):
        load_feature(output, [reference_sequence("MID1sc13", construct=True, stop=True)])


def test_writer_is_byte_reproducible_for_array_index_and_sidecars(tmp_path):
    pytest.importorskip("pyarrow")
    sequences = [
        reference_sequence("MID1sc11", construct=True, stop=True),
        reference_sequence("MID1sc10", construct=True, stop=True),
    ]
    output = tmp_path / "onehot_sequence.npy"
    write_feature_artifact(
        output,
        sequences,
        onehot,
        backbone="sequence",
        checkpoint="not_applicable",
        config={"seed": 42},
    )
    names = [output.name, "onehot_sequence.index.parquet", "onehot_sequence.json", "manifest.json"]
    before = {name: (tmp_path / name).read_bytes() for name in names}
    write_feature_artifact(
        output,
        list(reversed(sequences)),
        onehot,
        backbone="sequence",
        checkpoint="not_applicable",
        config={"seed": 42},
    )
    assert before == {name: (tmp_path / name).read_bytes() for name in names}
