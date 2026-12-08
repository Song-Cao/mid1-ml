import pytest

from mid1.numbering import (
    CONSTRUCT_LENGTH,
    CONSTRUCT_TAG,
    MATURE_LENGTH,
    Mutation,
    apply_mutations,
    assert_mutation_consistent,
    construct_to_mature,
    format_mutation,
    format_mutations,
    mature_to_construct,
    mature_to_sequence_index,
    mutation_difference,
    parse_mutation,
    parse_mutations,
    reference_sequence,
)


VALIDATION_PANEL_MUTATIONS = (
    "A39G",
    "A5N",
    "A5S",
    "A69S",
    "D95I",
    "D95R",
    "E46A",
    "E46V",
    "E6Q",
    "E89D",
    "F14S",
    "F14Y",
    "F91C",
    "G50A",
    "G50S",
    "G50Y",
    "L12D",
    "M24L",
    "M24T",
    "N19D",
    "Q58L",
    "Q85L",
    "Q85P",
    "Q92H",
    "Q93P",
    "R28L",
    "S94Y",
    "T13V",
    "T45Y",
    "V62A",
    "V76A",
    "W38V",
)


def test_coordinate_conversion_and_python_indices() -> None:
    assert mature_to_construct(1) == 5
    assert mature_to_construct(95) == 99
    assert construct_to_mature(5) == 1
    assert construct_to_mature(99) == 95
    assert mature_to_sequence_index(1, construct=False) == 0
    assert mature_to_sequence_index(1, construct=True) == 4

    with pytest.raises(ValueError, match="tag positions"):
        construct_to_mature(4)
    with pytest.raises(ValueError, match="1..95"):
        mature_to_construct(0)
    with pytest.raises(TypeError, match="integer"):
        mature_to_construct(True)


def test_parse_and_format_mutations() -> None:
    mutation = parse_mutation("G50A")
    assert mutation == Mutation("G", 50, "A")
    assert format_mutation(mutation) == "G50A"
    assert parse_mutations("G50A,F91C") == (
        Mutation("G", 50, "A"),
        Mutation("F", 91, "C"),
    )
    assert format_mutations(parse_mutations("G50A,F91C")) == "G50A,F91C"
    assert parse_mutations("") == ()

    with pytest.raises(ValueError, match="same mature position"):
        parse_mutations("G50A,G50S")
    with pytest.raises(ValueError, match="1..95"):
        parse_mutation("G0A")


def test_mutation_order_uses_position_as_primary_key() -> None:
    mutations = [
        Mutation("A", 69, "S"),
        Mutation("W", 38, "V"),
        Mutation("E", 6, "Q"),
    ]
    assert sorted(mutations) == [
        Mutation("E", 6, "Q"),
        Mutation("W", 38, "V"),
        Mutation("A", 69, "S"),
    ]


def test_validation_panel_is_32_of_32_mature_and_0_of_32_construct() -> None:
    assert len(VALIDATION_PANEL_MUTATIONS) == 32
    assert len(set(VALIDATION_PANEL_MUTATIONS)) == 32
    mature_reference = reference_sequence("MID1sc13")
    construct_reference = reference_sequence("MID1sc13", construct=True)

    mature_matches = 0
    construct_numbering_matches = 0
    for mutation_text in VALIDATION_PANEL_MUTATIONS:
        mutation = parse_mutation(mutation_text)
        assert_mutation_consistent(mutation, "MID1sc13")
        mature_matches += mature_reference[mutation.position - 1] == mutation.wild_type
        construct_numbering_matches += (
            construct_reference[mutation.position - 1] == mutation.wild_type
        )

    assert mature_matches == 32
    assert construct_numbering_matches == 0


def test_reference_shapes_and_mutation_application() -> None:
    mature = reference_sequence("MID1sc13")
    construct = reference_sequence("MID1sc13", construct=True)
    table_sequence = reference_sequence("MID1sc13", construct=True, stop=True)
    assert len(mature) == MATURE_LENGTH
    assert len(construct) == CONSTRUCT_LENGTH
    assert construct == CONSTRUCT_TAG + mature
    assert len(table_sequence) == 100 and table_sequence.endswith("*")

    mature_mutant = apply_mutations("MID1sc13", "E6Q,G50A")
    construct_mutant = apply_mutations(construct, "E6Q,G50A")
    assert construct_mutant == CONSTRUCT_TAG + mature_mutant
    with pytest.raises(ValueError, match="inconsistent"):
        apply_mutations("MID1sc13", "Q6K")


def test_trajectory_matches_project_overview_section_2a_exactly() -> None:
    expected_transitions = {
        ("MID1sc10", "MID1sc11"): "Q6K,Y59N,N82K",
        ("MID1sc11", "MID1sc12"): "G1D,K6E,Q43R",
        ("MID1sc12", "MID1sc13"): "Q32K,R43Q,Q44L,S80T",
    }
    expected_cumulative = {
        "MID1sc11": "Q6K,Y59N,N82K",
        "MID1sc12": "G1D,Q6E,Q43R,Y59N,N82K",
        "MID1sc13": "G1D,Q6E,Q32K,Q44L,Y59N,S80T,N82K",
    }

    for transition, expected in expected_transitions.items():
        assert format_mutations(mutation_difference(*transition)) == expected
    for target, expected in expected_cumulative.items():
        assert format_mutations(mutation_difference("MID1sc10", target)) == expected

    assert apply_mutations(
        "MID1sc10", expected_transitions[("MID1sc10", "MID1sc11")]
    ) == reference_sequence("MID1sc11")
    assert apply_mutations(
        "MID1sc11", expected_transitions[("MID1sc11", "MID1sc12")]
    ) == reference_sequence("MID1sc12")
    assert apply_mutations(
        "MID1sc12", expected_transitions[("MID1sc12", "MID1sc13")]
    ) == reference_sequence("MID1sc13")

    position_6 = [
        mutation
        for transition in expected_transitions
        for mutation in mutation_difference(*transition)
        if mutation.position == 6
    ]
    position_43 = [
        mutation
        for transition in expected_transitions
        for mutation in mutation_difference(*transition)
        if mutation.position == 43
    ]
    assert position_6 == [Mutation("Q", 6, "K"), Mutation("K", 6, "E")]
    assert position_43 == [Mutation("Q", 43, "R"), Mutation("R", 43, "Q")]
    assert (
        reference_sequence("MID1sc10")[42]
        == reference_sequence("MID1sc13")[42]
        == "Q"
    )


def test_reference_specific_consistency_rejects_wrong_round() -> None:
    assert_mutation_consistent("E6Q", "MID1sc13")
    with pytest.raises(ValueError, match="position 6 is Q"):
        assert_mutation_consistent("E6Q", "MID1sc10")
