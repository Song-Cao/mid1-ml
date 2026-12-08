"""Canonical mutability, combinability, epistasis and coverage statistics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .numbering import (
    MATURE_LENGTH,
    format_mutation,
    format_mutations,
    mutation_difference,
    parse_mutation,
    parse_mutations,
    reference_sequence,
)

AMINO_ACIDS = tuple("ACDEFGHIKLMNPQRSTVWY")
POSITIONAL_CONVENTION = (
    "fitness_estimable=True; tag_substitutions=0; mature positions 1..95"
)


@dataclass(frozen=True)
class AdditiveTables:
    """Variant-level additive calculations and position-level summaries."""

    variants: pd.DataFrame
    positions: pd.DataFrame


@dataclass(frozen=True)
class TopVariantTables:
    """Ranked variants and recurrent mature positions among the selected leaders."""

    variants: pd.DataFrame
    recurrent_positions: pd.DataFrame


def analytical_variants(frame: pd.DataFrame) -> pd.DataFrame:
    """Select fitness-estimable, non-tag variants for mature-numbered analyses."""

    return frame.loc[
        frame["fitness_estimable"] & frame["tag_substitutions"].eq(0)
    ].copy()


def additive_variant_tables(frame: pd.DataFrame, round_id: str) -> AdditiveTables:
    """Calculate inherited additive expectations and combinability for one round."""

    analytical = analytical_variants(frame)
    singles = analytical.loc[analytical["nham"].eq(1)]
    single_lookup = {
        row.mutations: (float(row.fitness_average), float(row.fitness_std))
        for row in singles.itertuples()
    }
    rows: List[Dict[str, object]] = []
    for row in analytical.loc[analytical["nham"].ge(2)].itertuples():
        constituents = [part for part in row.mutations.split(",") if part]
        missing = [mutation for mutation in constituents if mutation not in single_lookup]
        if missing:
            expected = np.nan
            expected_std = np.nan
            epistasis = np.nan
            combinable: object = pd.NA
        else:
            expected = float(sum(single_lookup[mutation][0] for mutation in constituents))
            expected_std = math.sqrt(
                sum(single_lookup[mutation][1] ** 2 for mutation in constituents)
            )
            epistasis = float(row.fitness_average - expected)
            combinable = bool(
                row.fitness_average > row.fitness_std
                and epistasis > -expected_std
            )
        rows.append(
            {
                "round": round_id,
                "seq": row.seq,
                "mutations": row.mutations,
                "nham": int(row.nham),
                "fitness_average": float(row.fitness_average),
                "fitness_std": float(row.fitness_std),
                "expected_additive_fitness": expected,
                "expected_additive_std": expected_std,
                "epistasis": epistasis,
                "missing_constituents": ",".join(missing),
                "combinable": combinable,
                "analysis_convention": POSITIONAL_CONVENTION,
            }
        )
    variants = pd.DataFrame(rows)

    position_rows: List[Dict[str, object]] = []
    for position in range(1, MATURE_LENGTH + 1):
        single_at_position = singles.loc[
            singles["mutations"].map(
                lambda value: bool(value) and parse_mutation(value).position == position
            )
        ]
        if variants.empty:
            participating = variants
        else:
            participating = variants.loc[
                variants["mutations"].map(
                    lambda value: position in {m.position for m in parse_mutations(value)}
                )
            ]
        complete = participating.loc[participating["combinable"].notna()]
        combinable_count = int(complete["combinable"].astype(bool).sum())
        position_rows.append(
            {
                "round": round_id,
                "position": position,
                "mutability_score": single_at_position["fitness_average"].median(),
                "combinability_score": (
                    combinable_count / len(complete) if len(complete) else np.nan
                ),
                "n_single_mutants": len(single_at_position),
                "n_higher_order_variants": len(participating),
                "n_additive_estimable": len(complete),
                "n_combinable": combinable_count,
                "analysis_convention": POSITIONAL_CONVENTION,
            }
        )
    return AdditiveTables(variants=variants, positions=pd.DataFrame(position_rows))


def motif_epistasis_matrix(
    variants: pd.DataFrame,
    frame: pd.DataFrame,
    motifs: Sequence[str],
    round_id: str,
) -> pd.DataFrame:
    """Return the 95-by-motif long-form epistasis/combinability matrix."""

    analytical = analytical_variants(frame).set_index("seq", drop=False)
    rows: List[Dict[str, object]] = []
    for motif_text in motifs:
        motif = parse_mutation(motif_text)
        motif_state = analytical["seq"].str[motif.position + 3].eq(motif.mutant)
        motif_sequences = set(analytical.index[motif_state])
        for position in range(1, MATURE_LENGTH + 1):
            carrying = variants.loc[
                variants["seq"].isin(motif_sequences)
                & variants["mutations"].map(
                    lambda value: position in {m.position for m in parse_mutations(value)}
                )
            ]
            complete = carrying.loc[carrying["epistasis"].notna()]
            rows.append(
                {
                    "round": round_id,
                    "position": position,
                    "motif": motif_text,
                    "transient_motif": motif.position == 43,
                    "n_variants": len(carrying),
                    "n_additive_estimable": len(complete),
                    "median_epistasis": complete["epistasis"].median(),
                    "combinable_fraction": (
                        complete["combinable"].astype(bool).mean()
                        if len(complete)
                        else np.nan
                    ),
                    "analysis_convention": POSITIONAL_CONVENTION,
                }
            )
    return pd.DataFrame(rows)


def coverage_matrix(frame: pd.DataFrame, round_id: str) -> pd.DataFrame:
    """Return 95 rows by 19 ordered alternate-residue count columns."""

    analytical = analytical_variants(frame)
    reference_name = {"r1": "MID1sc10", "r2": "MID1sc11", "r3": "MID1sc12"}[round_id]
    reference = reference_sequence(reference_name)
    counts: Dict[Tuple[int, str], int] = {}
    for mutation_string in analytical["mutations"]:
        for mutation in parse_mutations(mutation_string):
            key = (mutation.position, mutation.mutant)
            counts[key] = counts.get(key, 0) + 1
    rows: List[Dict[str, object]] = []
    for position, wild_type in enumerate(reference, start=1):
        alternates = [amino_acid for amino_acid in AMINO_ACIDS if amino_acid != wild_type]
        row: Dict[str, object] = {
            "round": round_id,
            "position": position,
            "wild_type": wild_type,
            "alternate_residues": "".join(alternates),
            "analysis_convention": POSITIONAL_CONVENTION,
        }
        row.update(
            {
                f"substitution_{index:02d}": counts.get((position, amino_acid), 0)
                for index, amino_acid in enumerate(alternates, start=1)
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def coverage_summary(
    before_noise: pd.DataFrame, after_noise: pd.DataFrame, round_id: str
) -> pd.DataFrame:
    """Summarise overall, per-position and mutation-order coverage before/after noise."""

    rows: List[Dict[str, object]] = []
    for stage, frame in (
        ("full_length_pre_noise", before_noise),
        ("model_dataset", after_noise),
    ):
        analytical = analytical_variants(frame)
        observed: Dict[int, Set[str]] = {position: set() for position in range(1, 96)}
        for mutation_string in analytical["mutations"]:
            for mutation in parse_mutations(mutation_string):
                observed[mutation.position].add(mutation.mutant)
        total_observed = sum(len(values) for values in observed.values())
        rows.append(
            {
                "round": round_id,
                "stage": stage,
                "summary_type": "overall",
                "position": np.nan,
                "nham": np.nan,
                "n_variants": len(analytical),
                "n_observed_substitutions": total_observed,
                "coverage_fraction": total_observed / (95 * 19),
                "analysis_convention": POSITIONAL_CONVENTION,
            }
        )
        for position in range(1, 96):
            rows.append(
                {
                    "round": round_id,
                    "stage": stage,
                    "summary_type": "position",
                    "position": position,
                    "nham": np.nan,
                    "n_variants": np.nan,
                    "n_observed_substitutions": len(observed[position]),
                    "coverage_fraction": len(observed[position]) / 19,
                    "analysis_convention": POSITIONAL_CONVENTION,
                }
            )
        for nham, count in analytical["nham"].value_counts().sort_index().items():
            rows.append(
                {
                    "round": round_id,
                    "stage": stage,
                    "summary_type": "nham",
                    "position": np.nan,
                    "nham": int(nham),
                    "n_variants": int(count),
                    "n_observed_substitutions": np.nan,
                    "coverage_fraction": np.nan,
                    "analysis_convention": POSITIONAL_CONVENTION,
                }
            )
    return pd.DataFrame(rows)


def additivity_baseline(variants: pd.DataFrame, round_id: str) -> pd.DataFrame:
    """Regress observed multi-mutant fitness on additive single-mutant expectations."""

    rows: List[Dict[str, object]] = []
    groups: List[Tuple[object, pd.DataFrame]] = [("all", variants)]
    groups.extend((int(nham), group) for nham, group in variants.groupby("nham"))
    for nham, group in groups:
        complete = group.dropna(subset=["expected_additive_fitness", "fitness_average"])
        status = "ok"
        slope = intercept = r_squared = spearman = np.nan
        if len(complete) < 3:
            status = "insufficient_complete_variants"
        elif complete["expected_additive_fitness"].nunique() < 2:
            status = "no_expected_fitness_variation"
        else:
            regression = stats.linregress(
                complete["expected_additive_fitness"], complete["fitness_average"]
            )
            slope = regression.slope
            intercept = regression.intercept
            r_squared = regression.rvalue**2
            spearman = stats.spearmanr(
                complete["expected_additive_fitness"], complete["fitness_average"]
            )[0]
        rows.append(
            {
                "round": round_id,
                "nham": nham,
                "n_multi_variants": len(group),
                "n_complete_additive": len(complete),
                "slope": slope,
                "intercept": intercept,
                "r_squared": r_squared,
                "spearman": spearman,
                "status": status,
                "analysis_convention": POSITIONAL_CONVENTION,
            }
        )
    return pd.DataFrame(rows)


def top_variant_tables(
    frame: pd.DataFrame, round_id: str, *, top_variant_count: int
) -> TopVariantTables:
    """Return ranked top variants and positions recurring in more than one of them."""

    top = (
        analytical_variants(frame)
        .sort_values(["fitness_average", "seq"], ascending=[False, True])
        .head(top_variant_count)
        .copy()
    )
    top.insert(0, "rank", np.arange(1, len(top) + 1))
    top.insert(0, "round", round_id)
    top["analysis_convention"] = POSITIONAL_CONVENTION
    top = top[
        [
            "round",
            "rank",
            "seq",
            "mutations",
            "nham",
            "fitness_average",
            "fitness_std",
            "analysis_convention",
        ]
    ]

    participation: Dict[int, int] = {position: 0 for position in range(1, 96)}
    mutation_states: Dict[int, Set[str]] = {position: set() for position in range(1, 96)}
    for mutation_string in top["mutations"]:
        for mutation in parse_mutations(mutation_string):
            participation[mutation.position] += 1
            mutation_states[mutation.position].add(format_mutation(mutation))
    recurrent_rows = [
        {
            "round": round_id,
            "position": position,
            "recurrence_count": count,
            "top_variant_count": len(top),
            "recurrence_fraction": count / len(top) if len(top) else np.nan,
            "mutation_states": ",".join(sorted(mutation_states[position])),
            "analysis_convention": POSITIONAL_CONVENTION,
        }
        for position, count in participation.items()
        if count > 1
    ]
    return TopVariantTables(
        variants=top,
        recurrent_positions=pd.DataFrame(recurrent_rows),
    )


def mutation_combinability_scores(
    additive_variants: pd.DataFrame, round_id: str
) -> pd.DataFrame:
    """Rank individual mutations by higher-order combinability fraction."""

    mutation_rows: Dict[str, List[pd.Series]] = {}
    for _, row in additive_variants.iterrows():
        for mutation in parse_mutations(row["mutations"]):
            mutation_rows.setdefault(format_mutation(mutation), []).append(row)

    rows: List[Dict[str, object]] = []
    for mutation_text, participation in mutation_rows.items():
        mutation = parse_mutation(mutation_text)
        group = pd.DataFrame(participation)
        complete = group.loc[group["combinable"].notna()]
        n_combinable = int(complete["combinable"].astype(bool).sum())
        rows.append(
            {
                "round": round_id,
                "mutation": mutation_text,
                "position": mutation.position,
                "wild_type": mutation.wild_type,
                "mutant": mutation.mutant,
                "combinability_score": (
                    n_combinable / len(complete) if len(complete) else np.nan
                ),
                "n_higher_order_variants": len(group),
                "n_additive_estimable": len(complete),
                "n_combinable": n_combinable,
                "median_epistasis": complete["epistasis"].median(),
                "analysis_convention": POSITIONAL_CONVENTION,
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result = result.sort_values(
        [
            "combinability_score",
            "n_additive_estimable",
            "n_higher_order_variants",
            "position",
            "mutant",
        ],
        ascending=[False, False, False, True, True],
        na_position="last",
    ).reset_index(drop=True)
    result.insert(1, "rank", pd.Series(pd.NA, index=result.index, dtype="Int64"))
    scored = result["combinability_score"].notna()
    result.loc[scored, "rank"] = np.arange(1, int(scored.sum()) + 1)
    return result


def trajectory_table() -> pd.DataFrame:
    """Compute and assert the exact sc10-to-sc13 transition and cumulative trajectory."""

    steps = (("MID1sc10", "MID1sc11"), ("MID1sc11", "MID1sc12"), ("MID1sc12", "MID1sc13"))
    expected = (
        ("Q6K,Y59N,N82K", "Q6K,Y59N,N82K"),
        ("G1D,K6E,Q43R", "G1D,Q6E,Q43R,Y59N,N82K"),
        ("Q32K,R43Q,Q44L,S80T", "G1D,Q6E,Q32K,Q44L,Y59N,S80T,N82K"),
    )
    rows: List[Dict[str, object]] = []
    for step_index, ((source, target), (expected_transition, expected_cumulative)) in enumerate(
        zip(steps, expected), start=1
    ):
        transition = format_mutations(mutation_difference(source, target))
        cumulative = format_mutations(mutation_difference("MID1sc10", target))
        if transition != expected_transition or cumulative != expected_cumulative:
            raise AssertionError(f"Trajectory mismatch at {source} -> {target}")
        common = {
            "step": step_index,
            "source": source,
            "target": target,
            "position_6_revisited": step_index == 2,
            "position_43_revisited": step_index == 3,
            "analysis_convention": "mature positions 1..95; references only",
        }
        rows.append({**common, "set_type": "transition", "mutations": transition})
        rows.append({**common, "set_type": "cumulative_vs_MID1sc10", "mutations": cumulative})
    return pd.DataFrame(rows)


def position_set_overlap(
    frame: pd.DataFrame,
    positional_scores: pd.DataFrame,
    *,
    top_variant_count: int,
    top_decile_fraction: float,
    round_id: str,
) -> pd.DataFrame:
    """Compare recurrent top-variant, top-decile mutability and combinability positions."""

    analytical = analytical_variants(frame).sort_values(
        ["fitness_average", "seq"], ascending=[False, True]
    )
    top = analytical.head(top_variant_count)
    participation = {position: 0 for position in range(1, 96)}
    for mutation_string in top["mutations"]:
        for position in {mutation.position for mutation in parse_mutations(mutation_string)}:
            participation[position] += 1
    repeated = {position for position, count in participation.items() if count > 1}

    def top_decile(column: str) -> Set[int]:
        available = positional_scores.dropna(subset=[column]).sort_values(column, ascending=False)
        count = max(1, math.ceil(len(available) * top_decile_fraction)) if len(available) else 0
        return set(available.head(count)["position"].astype(int))

    mutability = top_decile("mutability_score")
    combinability = top_decile("combinability_score")
    rows = []
    for position in range(1, 96):
        rows.append(
            {
                "round": round_id,
                "position": position,
                "top20_participation": participation[position],
                "repeated_in_top20": position in repeated,
                "top_decile_mutability": position in mutability,
                "top_decile_combinability": position in combinability,
                "n_sets": sum(
                    (
                        position in repeated,
                        position in mutability,
                        position in combinability,
                    )
                ),
                "in_any_set": position in repeated | mutability | combinability,
                "analysis_convention": POSITIONAL_CONVENTION,
            }
        )
    return pd.DataFrame(rows)


def top_position_sets(
    frame: pd.DataFrame,
    positional_scores: pd.DataFrame,
    winner_name: str,
    *,
    top_variant_count: int,
    top_decile_fraction: float,
    round_id: str,
) -> pd.DataFrame:
    """Compatibility wrapper for the first-party three-set position overlap."""

    del winner_name
    return position_set_overlap(
        frame,
        positional_scores,
        top_variant_count=top_variant_count,
        top_decile_fraction=top_decile_fraction,
        round_id=round_id,
    )


__all__ = [
    "AMINO_ACIDS",
    "POSITIONAL_CONVENTION",
    "AdditiveTables",
    "TopVariantTables",
    "additive_variant_tables",
    "additivity_baseline",
    "analytical_variants",
    "coverage_matrix",
    "coverage_summary",
    "motif_epistasis_matrix",
    "mutation_combinability_scores",
    "position_set_overlap",
    "top_variant_tables",
    "top_position_sets",
    "trajectory_table",
]
