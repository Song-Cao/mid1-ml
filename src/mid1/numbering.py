"""Sequence numbering and mutation handling for the 95-aa MID1 mature protein."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence, Tuple, Union

MATURE_LENGTH = 95
CONSTRUCT_TAG = "MAGS"
CONSTRUCT_OFFSET = len(CONSTRUCT_TAG)
CONSTRUCT_LENGTH = MATURE_LENGTH + CONSTRUCT_OFFSET

_REFERENCE_SEQUENCES = {
    "MID1sc10": (
        "GSPLAQQIKNTLTFIGQANAAGRMDEVRTLQQNLHPLWAEYFQQTEGSGGSPLAQQIQYGHVLIHQA"
        "RAAGRMDEVRRLSENTLQLMKEYFQQSD"
    ),
    "MID1sc11": (
        "GSPLAKQIKNTLTFIGQANAAGRMDEVRTLQQNLHPLWAEYFQQTEGSGGSPLAQQIQNGHVLIHQA"
        "RAAGRMDEVRRLSEKTLQLMKEYFQQSD"
    ),
    "MID1sc12": (
        "DSPLAEQIKNTLTFIGQANAAGRMDEVRTLQQNLHPLWAEYFRQTEGSGGSPLAQQIQNGHVLIHQA"
        "RAAGRMDEVRRLSEKTLQLMKEYFQQSD"
    ),
    "MID1sc13": (
        "DSPLAEQIKNTLTFIGQANAAGRMDEVRTLQKNLHPLWAEYFQLTEGSGGSPLAQQIQNGHVLIHQA"
        "RAAGRMDEVRRLTEKTLQLMKEYFQQSD"
    ),
}

if any(len(sequence) != MATURE_LENGTH for sequence in _REFERENCE_SEQUENCES.values()):
    raise RuntimeError("Every MID1 reference must contain exactly 95 mature residues")

REFERENCE_SEQUENCES: Mapping[str, str] = MappingProxyType(_REFERENCE_SEQUENCES)

_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY*")
_MUTATION_PATTERN = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY*])(\d+)([ACDEFGHIKLMNPQRSTVWY*])$")


@dataclass(frozen=True, order=True)
class Mutation:
    """One substitution at a 1-based position in the 95-aa mature sequence."""

    _sort_key: Tuple[int, str, str] = field(init=False, repr=False)
    wild_type: str
    position: int
    mutant: str

    def __post_init__(self) -> None:
        if self.wild_type not in _AMINO_ACIDS or self.mutant not in _AMINO_ACIDS:
            raise ValueError("Mutation residues must be one-letter amino-acid codes")
        if not 1 <= self.position <= MATURE_LENGTH:
            raise ValueError(f"Mature position must be in 1..{MATURE_LENGTH}")
        if self.wild_type == self.mutant:
            raise ValueError("A mutation must change the residue")
        object.__setattr__(
            self, "_sort_key", (self.position, self.wild_type, self.mutant)
        )


MutationInput = Union[str, Mutation]
MutationSetInput = Union[str, Sequence[MutationInput]]


def mature_to_construct(position: int) -> int:
    """Convert a 1-based mature coordinate to the 1-based 99-aa construct coordinate."""

    _validate_mature_position(position)
    return position + CONSTRUCT_OFFSET


def construct_to_mature(position: int) -> int:
    """Convert a 1-based 99-aa construct coordinate to a 1-based mature coordinate."""

    if not CONSTRUCT_OFFSET < position <= CONSTRUCT_LENGTH:
        raise ValueError(
            f"Construct position must be in {CONSTRUCT_OFFSET + 1}..{CONSTRUCT_LENGTH}; "
            "tag positions have no mature coordinate"
        )
    return position - CONSTRUCT_OFFSET


def mature_to_sequence_index(position: int, *, construct: bool) -> int:
    """Return a zero-based residue index for a 95-aa or 99-aa sequence."""

    _validate_mature_position(position)
    if construct:
        return mature_to_construct(position) - 1
    return position - 1


def parse_mutation(value: str) -> Mutation:
    """Parse one mutation such as ``G50A`` in mature-sequence numbering."""

    match = _MUTATION_PATTERN.fullmatch(value.strip())
    if match is None:
        raise ValueError(f"Invalid mature-sequence mutation: {value!r}")
    return Mutation(match.group(1), int(match.group(2)), match.group(3))


def parse_mutations(value: str) -> Tuple[Mutation, ...]:
    """Parse a comma-separated mature-numbered mutation set; an empty string is wild type."""

    value = value.strip()
    if not value:
        return ()
    mutations = tuple(parse_mutation(part) for part in value.split(","))
    _assert_unique_positions(mutations)
    return mutations


def format_mutation(mutation: MutationInput) -> str:
    """Format one mutation in mature numbering as ``wild-type/position/mutant`` text."""

    parsed = parse_mutation(mutation) if isinstance(mutation, str) else mutation
    return f"{parsed.wild_type}{parsed.position}{parsed.mutant}"


def format_mutations(mutations: Iterable[MutationInput]) -> str:
    """Format mutations as a comma-separated mature-numbered string."""

    parsed = tuple(
        parse_mutation(mutation) if isinstance(mutation, str) else mutation
        for mutation in mutations
    )
    _assert_unique_positions(parsed)
    return ",".join(format_mutation(mutation) for mutation in parsed)


def reference_sequence(
    reference_name: str, *, construct: bool = False, stop: bool = False
) -> str:
    """Return a 95-aa mature or 99-aa construct reference, optionally with terminal ``*``."""

    try:
        mature_sequence = REFERENCE_SEQUENCES[reference_name]
    except KeyError as error:
        choices = ", ".join(REFERENCE_SEQUENCES)
        raise KeyError(
            f"Unknown reference {reference_name!r}; expected one of {choices}"
        ) from error
    sequence = f"{CONSTRUCT_TAG}{mature_sequence}" if construct else mature_sequence
    return f"{sequence}*" if stop else sequence


def assert_mutation_consistent(mutation: MutationInput, reference_name: str) -> None:
    """Raise if a mutation's wild-type letter disagrees with the named 95-aa reference."""

    parsed = parse_mutation(mutation) if isinstance(mutation, str) else mutation
    reference = reference_sequence(reference_name)
    observed = reference[mature_to_sequence_index(parsed.position, construct=False)]
    if observed != parsed.wild_type:
        raise ValueError(
            f"{format_mutation(parsed)} is inconsistent with {reference_name}: "
            f"position {parsed.position} is {observed}"
        )


def apply_mutations(reference: str, mutations: MutationSetInput) -> str:
    """Apply mature-numbered substitutions to a 95-aa mature or 99-aa construct sequence."""

    sequence = reference_sequence(reference) if reference in REFERENCE_SEQUENCES else reference
    if len(sequence) == MATURE_LENGTH:
        is_construct = False
    elif len(sequence) == CONSTRUCT_LENGTH and sequence.startswith(CONSTRUCT_TAG):
        is_construct = True
    else:
        raise ValueError("Reference must be a named reference or a 95-aa/99-aa MID1 sequence")

    parsed = parse_mutations(mutations) if isinstance(mutations, str) else tuple(
        parse_mutation(mutation) if isinstance(mutation, str) else mutation
        for mutation in mutations
    )
    _assert_unique_positions(parsed)

    result = list(sequence)
    for mutation in parsed:
        index = mature_to_sequence_index(mutation.position, construct=is_construct)
        if result[index] != mutation.wild_type:
            raise ValueError(
                f"{format_mutation(mutation)} is inconsistent with the supplied reference: "
                f"position {mutation.position} is {result[index]}"
            )
        result[index] = mutation.mutant
    return "".join(result)


def mutation_difference(source: str, target: str) -> Tuple[Mutation, ...]:
    """Return mature-numbered substitutions taking one named or 95-aa reference to another."""

    source_sequence = reference_sequence(source) if source in REFERENCE_SEQUENCES else source
    target_sequence = reference_sequence(target) if target in REFERENCE_SEQUENCES else target
    if len(source_sequence) != MATURE_LENGTH or len(target_sequence) != MATURE_LENGTH:
        raise ValueError("Trajectory differences require two 95-aa mature sequences")
    return tuple(
        Mutation(source_residue, position, target_residue)
        for position, (source_residue, target_residue) in enumerate(
            zip(source_sequence, target_sequence), start=1
        )
        if source_residue != target_residue
    )


def _validate_mature_position(position: int) -> None:
    if isinstance(position, bool) or not isinstance(position, int):
        raise TypeError("Position must be an integer")
    if not 1 <= position <= MATURE_LENGTH:
        raise ValueError(f"Mature position must be in 1..{MATURE_LENGTH}")


def _assert_unique_positions(mutations: Sequence[Mutation]) -> None:
    positions = [mutation.position for mutation in mutations]
    if len(positions) != len(set(positions)):
        raise ValueError("A mutation set cannot contain the same mature position twice")
