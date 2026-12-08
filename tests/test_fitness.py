import numpy as np
import pandas as pd
import pytest

from mid1.fitness import (
    add_variant_annotations,
    calculate_fitness,
    call_mature_mutations,
    classify_fitness_trend,
    count_tag_substitutions,
    translate_nt_sequence,
)
from mid1.numbering import reference_sequence


def test_translate_starts_at_first_lowercase_atg_and_stops_at_stop() -> None:
    translated_nt, translated_aa = translate_nt_sequence("cccatgGCTTAAggg")
    assert translated_nt == "atgGCTTAA"
    assert translated_aa == "MA*"


def test_translate_rejects_sequence_without_terminal_stop() -> None:
    assert translate_nt_sequence("atgGCTGCT") == ("", "")


def test_mutation_calling_ignores_tag_changes() -> None:
    reference = reference_sequence("MID1sc10", construct=True, stop=True)
    tag_variant = "PAGS" + reference[4:]
    assert call_mature_mutations(reference, tag_variant) == ()
    assert count_tag_substitutions(tag_variant) == 1


def test_fitness_matches_inherited_log_enrichment_and_population_std() -> None:
    reference = reference_sequence("MID1sc10", construct=True, stop=True)
    variant = reference[:4] + "A" + reference[5:]
    frame = pd.DataFrame(
        {
            "seq": [reference, variant],
            "count_input": [10, 10],
            "count_sort1": [20, 10],
            "count_sort2": [40, 10],
            "count_sort3": [80, 10],
        }
    )
    calculated = calculate_fitness(add_variant_annotations(frame, "MID1sc10"), "MID1sc10")
    expected = np.array([-np.log(2), -np.log(4), -np.log(8)])
    assert calculated.loc[1, ["fitness_sort1", "fitness_sort2", "fitness_sort3"]].to_numpy(float) == pytest.approx(expected)
    assert calculated.loc[1, "fitness_average"] == pytest.approx(expected.mean())
    assert calculated.loc[1, "fitness_std"] == pytest.approx(expected.std(ddof=0))


def test_partial_sort_values_survive_non_estimability() -> None:
    reference = reference_sequence("MID1sc10", construct=True, stop=True)
    variant = reference[:4] + "A" + reference[5:]
    frame = pd.DataFrame(
        {
            "seq": [reference, variant],
            "count_input": [10, 10],
            "count_sort1": [20, 10],
            "count_sort2": [40, 0],
            "count_sort3": [80, 10],
        }
    )
    calculated = calculate_fitness(add_variant_annotations(frame, "MID1sc10"), "MID1sc10")
    assert not calculated.loc[1, "fitness_estimable"]
    assert np.isfinite(calculated.loc[1, "fitness_sort1"])
    assert pd.isna(calculated.loc[1, "fitness_sort2"])
    assert np.isfinite(calculated.loc[1, "fitness_sort3"])
    assert pd.isna(calculated.loc[1, "fitness_average"])
    assert pd.isna(calculated.loc[1, "fitness_std"])


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([3, 2, 1], "HML"),
        ([3, 1, 2], "HLM"),
        ([2, 3, 1], "MHL"),
        ([2, 1, 3], "MLH"),
        ([1, 2, 3], "LMH"),
        ([1, 3, 2], "LHM"),
    ],
)
def test_trend_classification(values, expected) -> None:
    assert classify_fitness_trend(values) == expected
