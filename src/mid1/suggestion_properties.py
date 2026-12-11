"""Candidate-space reconstruction and property statistics for MID1sc13 suggestions."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, ShrakeRupley
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import ProtParamData
from scipy.stats import kruskal, mannwhitneyu, spearmanr

from .features.language_model import ESM2Model, esm2_masked_log_probabilities
from .features.structure import LigandMPNNScorer
from .numbering import reference_sequence
from .utils import load_config


AMINO_ACIDS = tuple("ACDEFGHIKLMNPQRSTVWY")
MUTATION_PATTERN = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d{1,2})([ACDEFGHIKLMNPQRSTVWY])$")

# Explicit, frozen scales. Units and sources are recorded in suggestion_properties.yaml.
NET_CHARGE = {amino_acid: 0.0 for amino_acid in AMINO_ACIDS}
NET_CHARGE.update({"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1})
SIDECHAIN_VOLUME = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5,
    "Q": 143.8, "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7,
    "L": 166.7, "K": 168.6, "M": 162.9, "F": 189.9, "P": 112.7,
    "S": 89.0, "T": 116.1, "W": 227.8, "Y": 193.6, "V": 140.0,
}
HELIX_PROPENSITY = {
    "A": 1.42, "R": 0.98, "N": 0.67, "D": 1.01, "C": 0.70,
    "Q": 1.11, "E": 1.51, "G": 0.57, "H": 1.00, "I": 1.08,
    "L": 1.21, "K": 1.16, "M": 1.45, "F": 1.13, "P": 0.57,
    "S": 0.77, "T": 0.83, "W": 1.08, "Y": 0.69, "V": 1.06,
}
MAXIMUM_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}


def resolve_suggestion_inputs(paths_config: str | Path) -> dict[str, Path]:
    """Resolve the fixed external suggestion inputs declared in paths.yaml."""
    configured = load_config(paths_config).get("suggestion_inputs")
    if not isinstance(configured, dict):
        raise ValueError("paths.yaml lacks suggestion_inputs")
    paths = {name: Path(value).expanduser().resolve() for name, value in configured.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing suggestion inputs: " + ", ".join(missing))
    return paths


def parse_mutation_set(value: object) -> tuple[str, ...]:
    """Parse comma- or plus-separated mature substitutions into position order."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or not str(value).strip():
        return ()
    mutations = tuple(part.strip() for part in re.split(r"[,+]", str(value)) if part.strip())
    parsed = []
    for mutation in mutations:
        match = MUTATION_PATTERN.fullmatch(mutation)
        if match is None:
            raise ValueError(f"invalid mature mutation: {mutation!r}")
        position = int(match.group(2))
        if not 1 <= position <= 95:
            raise ValueError(f"mature position outside 1..95: {mutation!r}")
        parsed.append((position, mutation))
    if len({position for position, _ in parsed}) != len(parsed):
        raise ValueError(f"duplicate mature position in mutation set: {value!r}")
    return tuple(mutation for _, mutation in sorted(parsed))


def mutation_positions(mutations: Sequence[str]) -> tuple[int, ...]:
    """Return mature positions for an already parsed mutation set."""
    return tuple(int(MUTATION_PATTERN.fullmatch(mutation).group(2)) for mutation in mutations)


def apply_mutations(parent_sequence: str, mutations: Sequence[str]) -> str:
    """Apply mature-numbered mutations to one 99-aa MAGS-tagged parent construct."""
    sequence = list(parent_sequence)
    for mutation in mutations:
        match = MUTATION_PATTERN.fullmatch(mutation)
        if match is None:
            raise ValueError(f"invalid mutation {mutation!r}")
        source, position, destination = match.group(1), int(match.group(2)), match.group(3)
        construct_index = position + 3
        if sequence[construct_index] != source:
            raise AssertionError(
                f"{mutation} source disagrees with MID1sc13 at mature position {position}"
            )
        sequence[construct_index] = destination
    return "".join(sequence)


def _rank_candidates(frame: pd.DataFrame, score: str, rank: str) -> pd.DataFrame:
    ranked = frame.sort_values([score, "sequence"], ascending=[False, True]).copy()
    ranked[rank] = np.arange(1, len(ranked) + 1, dtype=np.int64)
    return ranked


def load_candidate_spaces(paths: Mapping[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load, disambiguate and intersect ridge/CT candidate lists by exact sequence."""
    ridge = pd.read_csv(paths["ridge_singles"])
    contrastive = pd.read_csv(paths["contrastive_singles"])
    if "predicted_fitness" not in ridge or "predicted_improvement" not in contrastive:
        raise AssertionError("ridge and CT single files were not resolved by their full paths")
    if len(ridge) != 1882 or len(contrastive) != 1806:
        raise AssertionError("unexpected single-candidate input sizes")

    parent_rows = pd.concat(
        [
            ridge.loc[ridge["mutation"].isna()].assign(model="ridge").rename(
                columns={"predicted_fitness": "parent_score"}
            )[["model", "sequence", "parent_score"]],
            contrastive.loc[contrastive["mutation"].isna()].assign(model="contrastive").rename(
                columns={"predicted_improvement": "parent_score"}
            )[["model", "sequence", "parent_score"]],
        ],
        ignore_index=True,
    )
    if len(parent_rows) != 2 or parent_rows["sequence"].nunique() != 1:
        raise AssertionError("each single list must contain one explicit common parent row")

    ridge = ridge.loc[ridge["mutation"].notna()].copy()
    contrastive = contrastive.loc[contrastive["mutation"].notna()].copy()
    ridge["position"] = ridge["mutation"].str.extract(r"(-?\d+)").astype(int)
    contrastive["position"] = contrastive["mutation"].str.extract(r"(-?\d+)").astype(int)
    dropped_tag = int((ridge["position"] < 1).sum())
    ridge = ridge.loc[ridge["position"].between(1, 95)].copy()
    contrastive = contrastive.loc[contrastive["position"].between(1, 95)].copy()
    if dropped_tag != 76:
        raise AssertionError(f"expected 76 ridge tag candidates, found {dropped_tag}")
    if len(ridge) != 1805 or len(contrastive) != 1805:
        raise AssertionError("mature single spaces must each contain 95 x 19 candidates")
    ridge = _rank_candidates(ridge, "predicted_fitness", "ridge_rank")
    contrastive = _rank_candidates(
        contrastive, "predicted_improvement", "contrastive_rank"
    )
    singles = ridge.merge(
        contrastive,
        on=["sequence", "mutation", "position"],
        how="inner",
        validate="one_to_one",
    )
    if len(singles) != 1805:
        raise AssertionError(f"mature single intersection is {len(singles)}, expected 1805")
    singles["mutation_set"] = singles["mutation"]
    singles["variant_type"] = "single"
    singles["candidate_space"] = "ridge_ct_intersection"
    singles["ridge_tag_candidates_dropped"] = dropped_tag

    ridge_multi = pd.read_csv(paths["ridge_multis"]).rename(columns={"mutation": "mutation_raw"})
    ct_multi = pd.read_csv(paths["contrastive_multis"]).rename(columns={"mutations": "mutation_raw"})
    ridge_multi["mutation_set"] = ridge_multi["mutation_raw"].map(
        lambda value: ",".join(parse_mutation_set(value))
    )
    ct_multi["mutation_set"] = ct_multi["mutation_raw"].map(
        lambda value: ",".join(parse_mutation_set(value))
    )
    ridge_multi = _rank_candidates(ridge_multi, "predicted_fitness", "ridge_rank")
    ct_multi = _rank_candidates(ct_multi, "predicted_improvement", "contrastive_rank")
    multis = ridge_multi.merge(
        ct_multi,
        on=["sequence", "mutation_set"],
        how="outer",
        suffixes=("_ridge", "_contrastive"),
        indicator=True,
        validate="one_to_one",
    )
    multis["variant_type"] = "multi"
    multis["candidate_space"] = multis["_merge"].map(
        {"both": "ridge_ct_intersection", "left_only": "ridge_only", "right_only": "ct_only"}
    )
    if int(multis["candidate_space"].eq("ridge_ct_intersection").sum()) != 104:
        raise AssertionError("multi-mutant candidate-space intersection must contain 104 rows")
    multis = multis.rename(
        columns={"ridge_rank": "ridge_source_rank", "contrastive_rank": "contrastive_source_rank"}
    )
    multis["ridge_rank"] = np.nan
    multis["contrastive_rank"] = np.nan
    shared = multis["candidate_space"].eq("ridge_ct_intersection")
    multis.loc[shared, "ridge_rank"] = (
        multis.loc[shared, "predicted_fitness"].rank(method="first", ascending=False)
    )
    multis.loc[shared, "contrastive_rank"] = (
        multis.loc[shared, "predicted_improvement"].rank(method="first", ascending=False)
    )
    return singles, multis.drop(columns="_merge"), parent_rows


def load_suggested_variants(
    paths: Mapping[str, Path], singles: pd.DataFrame, multis: pd.DataFrame
) -> pd.DataFrame:
    """Load the 48 suggestions, assert sequences, and attach within-space ranks."""
    group = {"Both": "consensus", "RR": "ridge_only", "Contrastive": "ct_only"}
    pieces = []
    for key, variant_type in (("suggested_singles", "single"), ("suggested_multis", "multi")):
        frame = pd.read_excel(paths[key])
        if list(frame.columns) != ["aa_seq", "aa_variant", "model"] or len(frame) != 24:
            raise AssertionError(f"unexpected suggestion workbook contract: {paths[key]}")
        frame = frame.rename(columns={"aa_seq": "sequence", "aa_variant": "mutation_raw"})
        frame["mutation_set"] = frame["mutation_raw"].map(
            lambda value: ",".join(parse_mutation_set(value))
        )
        frame["variant_type"] = variant_type
        frame["selection_group"] = frame["model"].map(group)
        if frame["selection_group"].isna().any():
            raise AssertionError("unknown suggestion model label")
        pieces.append(frame)
    suggested = pd.concat(pieces, ignore_index=True)
    if len(suggested) != 48 or suggested["sequence"].nunique() != 48:
        raise AssertionError("suggestion set must contain 48 unique sequences")
    parent = reference_sequence("MID1sc13", construct=True, stop=False)
    for row in suggested.itertuples(index=False):
        expected = apply_mutations(parent, parse_mutation_set(row.mutation_set))
        if expected != row.sequence:
            raise AssertionError(f"suggestion sequence disagrees with {row.mutation_set}")

    single_columns = [
        "sequence", "predicted_fitness", "predicted_improvement", "ridge_rank",
        "contrastive_rank", "candidate_space",
    ]
    multi_columns = [
        "sequence", "predicted_fitness", "predicted_improvement", "ridge_rank",
        "contrastive_rank", "candidate_space",
    ]
    attached = pd.concat(
        [
            suggested.loc[suggested["variant_type"].eq("single")].merge(
                singles[single_columns], on="sequence", how="left", validate="one_to_one"
            ),
            suggested.loc[suggested["variant_type"].eq("multi")].merge(
                multis[multi_columns], on="sequence", how="left", validate="one_to_one"
            ),
        ],
        ignore_index=True,
    )
    if attached[["predicted_fitness", "predicted_improvement"]].isna().all(axis=1).any():
        raise AssertionError("a suggested variant is absent from both resolved candidate lists")
    return attached


def dms_position_properties(r3_path: str | Path) -> pd.DataFrame:
    """Return r3 single-substitution coverage and mean fitness for mature positions 1..95."""
    variants = pd.read_csv(r3_path)
    singles = variants.loc[
        variants["fitness_estimable"].astype(bool)
        & variants["tag_substitutions"].eq(0)
        & variants["nham"].eq(1)
    ].copy()
    singles["position"] = singles["mutations"].str.extract(r"(\d+)").astype(int)
    rows = []
    for position in range(1, 96):
        observed = singles.loc[singles["position"].eq(position)]
        rows.append(
            {
                "position": position,
                "n_observed_single_substitutions": int(len(observed)),
                "position_mutability": len(observed) / 19.0,
                "mean_substitution_fitness": (
                    float(observed["fitness_average"].mean()) if len(observed) else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def structure_position_properties(pdb_path: str | Path, cif_path: str | Path) -> pd.DataFrame:
    """Compute RSA, ligand distances and author secondary structure for 5OD1 positions."""
    structure = PDBParser(QUIET=True).get_structure("5OD1", str(pdb_path))
    model = next(structure.get_models())
    chain = model["A"]
    ShrakeRupley().compute(structure, level="R")
    zinc_atoms = [atom for residue in chain for atom in residue if residue.resname == "ZN"]
    ts_atoms = [
        atom for residue in chain for atom in residue
        if residue.resname == "9RQ" and str(atom.element).upper() != "H"
    ]
    if len(zinc_atoms) != 1 or not ts_atoms:
        raise AssertionError("5OD1 selection must contain one zinc and the 9RQ analogue")
    mmcif = MMCIF2Dict(str(cif_path))
    helix_ranges = [
        (int(start), int(stop))
        for chain_id, start, stop in zip(
            mmcif["_struct_conf.beg_auth_asym_id"],
            mmcif["_struct_conf.beg_auth_seq_id"],
            mmcif["_struct_conf.end_auth_seq_id"],
        )
        if chain_id == "A"
    ]
    rows = []
    for position in range(1, 96):
        residue = next(
            (candidate for candidate in chain if candidate.id[0] == " " and candidate.id[1] == position),
            None,
        )
        if residue is None:
            rows.append(
                {
                    "position": position, "structure_modeled": False, "rsa": np.nan,
                    "distance_zn": np.nan, "distance_ts": np.nan, "secondary_structure": np.nan,
                }
            )
            continue
        amino_acid = reference_sequence("MID1sc10")[position - 1]
        residue_atoms = [atom for atom in residue if str(atom.element).upper() != "H"]
        distance_zn = min(atom - zinc for atom in residue_atoms for zinc in zinc_atoms)
        distance_ts = min(atom - ligand for atom in residue_atoms for ligand in ts_atoms)
        rows.append(
            {
                "position": position,
                "structure_modeled": True,
                "rsa": float(residue.sasa) / MAXIMUM_ASA[amino_acid],
                "distance_zn": float(distance_zn),
                "distance_ts": float(distance_ts),
                "secondary_structure": (
                    "helix" if any(start <= position <= stop for start, stop in helix_ranges) else "loop"
                ),
            }
        )
    output = pd.DataFrame(rows)
    gap = output.loc[output["position"].eq(95)].iloc[0]
    structure_columns = ["rsa", "distance_zn", "distance_ts", "secondary_structure"]
    if bool(gap["structure_modeled"]) or not gap[structure_columns].isna().all():
        raise AssertionError("unmodeled mature position 95 must remain explicit NaN")
    for column in ("rsa", "distance_zn", "distance_ts"):
        missing_as_zero = (~output["structure_modeled"]) & output[column].eq(0)
        if missing_as_zero.any():
            raise AssertionError(f"missing structural values were silently zeroed in {column}")
    return output


def attach_simple_properties(
    variants: pd.DataFrame,
    position_properties: pd.DataFrame,
) -> pd.DataFrame:
    """Attach sequence, structural and DMS properties to candidate variants."""
    profiles = position_properties.set_index("position")
    rows = []
    for record in variants.to_dict("records"):
        mutations = parse_mutation_set(record["mutation_set"])
        positions = mutation_positions(mutations)
        profile = profiles.loc[list(positions)] if positions else profiles.iloc[0:0]
        modeled = profile.loc[profile["structure_modeled"].astype(bool)]
        hydrophobicity = 0.0
        charge = 0.0
        volume = 0.0
        helix = 0.0
        for mutation in mutations:
            match = MUTATION_PATTERN.fullmatch(mutation)
            source, destination = match.group(1), match.group(3)
            hydrophobicity += ProtParamData.kd[destination] - ProtParamData.kd[source]
            charge += NET_CHARGE[destination] - NET_CHARGE[source]
            volume += SIDECHAIN_VOLUME[destination] - SIDECHAIN_VOLUME[source]
            helix += HELIX_PROPENSITY[destination] - HELIX_PROPENSITY[source]
        row = dict(record)
        row.update(
            {
                "n_mutations": len(mutations),
                "modeled_structure_mutations": int(len(modeled)),
                "unmodeled_structure_mutations": int(len(profile) - len(modeled)),
                "mean_rsa": (
                    float(modeled["rsa"].mean()) if len(modeled) == len(profile) else np.nan
                ),
                "min_distance_zn": (
                    float(modeled["distance_zn"].min()) if len(modeled) == len(profile) else np.nan
                ),
                "min_distance_ts": (
                    float(modeled["distance_ts"].min()) if len(modeled) == len(profile) else np.nan
                ),
                "fraction_helix": (
                    float(modeled["secondary_structure"].eq("helix").mean())
                    if len(modeled) == len(profile) else np.nan
                ),
                "delta_hydrophobicity": hydrophobicity,
                "delta_net_charge": charge,
                "delta_sidechain_volume": volume,
                "delta_helix_propensity": helix,
                "position_mutability": (
                    float(profile["position_mutability"].mean()) if len(profile) else np.nan
                ),
                "mean_substitution_fitness": (
                    float(profile["mean_substitution_fitness"].mean())
                    if profile["mean_substitution_fitness"].notna().any() else np.nan
                ),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def score_esm2_pll(
    variants: pd.DataFrame,
    bundle: ESM2Model,
    *,
    batch_size: int,
) -> pd.DataFrame:
    """Attach exact parent-relative ESM-2 PLL, exploiting shared single-mutant contexts."""
    import torch

    output = variants.copy()
    parent = reference_sequence("MID1sc13", construct=True, stop=False)
    device = next(bundle.model.parameters()).device
    parent_tasks = [parent] * 95
    parent_positions = np.arange(4, 99, dtype=np.int64)
    parent_tokens = bundle.tokenizer(
        parent_tasks, return_tensors="pt", padding=False, add_special_tokens=True
    )["input_ids"].to(device)
    rows = torch.arange(95, device=device)
    token_positions = torch.as_tensor(parent_positions + 1, device=device)
    observed = parent_tokens[rows, token_positions].clone()
    parent_tokens[rows, token_positions] = int(bundle.tokenizer.mask_token_id)
    parent_log_probs = []
    with torch.inference_mode():
        for start in range(0, 95, batch_size):
            tokens = parent_tokens[start : start + batch_size]
            positions = token_positions[start : start + batch_size]
            local_rows = torch.arange(len(tokens), device=device)
            logits = bundle.model(tokens).logits
            parent_log_probs.append(
                torch.log_softmax(logits[local_rows, positions].float(), dim=-1).cpu()
            )
    parent_matrix = torch.cat(parent_log_probs, dim=0)
    parent_observed = parent_matrix[torch.arange(95), observed.cpu()].numpy()

    scores = np.full(len(output), np.nan, dtype=float)
    complex_sequences: list[str] = []
    complex_positions: list[int] = []
    complex_rows: list[int] = []
    for row_index, record in enumerate(output.itertuples(index=False)):
        mutations = parse_mutation_set(record.mutation_set)
        if len(mutations) == 1:
            mutation = MUTATION_PATTERN.fullmatch(mutations[0])
            position = int(mutation.group(2))
            mutant_token = bundle.tokenizer.convert_tokens_to_ids(mutation.group(3))
            scores[row_index] = (
                float(parent_matrix[position - 1, mutant_token])
                - float(parent_observed[position - 1])
            )
            continue
        scores[row_index] = 0.0
        for mutation_text in mutations:
            mutation = MUTATION_PATTERN.fullmatch(mutation_text)
            position = int(mutation.group(2))
            complex_sequences.append(record.sequence)
            complex_positions.append(position + 3)
            complex_rows.append(row_index)
    if complex_sequences:
        values = esm2_masked_log_probabilities(
            bundle, complex_sequences, complex_positions, batch_size
        )
        for value, row_index, position in zip(values, complex_rows, complex_positions):
            scores[row_index] += value - parent_observed[position - 4]
    output["pll_esm2"] = scores
    return output


def score_inverse_folding(
    variants: pd.DataFrame,
    scorer: LigandMPNNScorer,
) -> pd.DataFrame:
    """Attach 5OD1 parent-relative IF log-likelihood over modeled substitutions."""
    output = variants.copy()
    parent = reference_sequence("MID1sc13", construct=True, stop=False)
    parent_probabilities = scorer.log_probabilities([parent])[0]
    mutations_by_row = [parse_mutation_set(value) for value in output["mutation_set"]]
    complex_rows = [index for index, mutations in enumerate(mutations_by_row) if len(mutations) > 1]
    complex_probabilities = (
        scorer.log_probabilities(output.iloc[complex_rows]["sequence"].tolist())
        if complex_rows else np.empty((0, 94, 21), dtype=np.float32)
    )
    complex_lookup = {row: index for index, row in enumerate(complex_rows)}
    scores = np.zeros(len(output), dtype=float)
    unseen = np.zeros(len(output), dtype=np.int64)
    for row_index, record in enumerate(output.itertuples(index=False)):
        mutations = mutations_by_row[row_index]
        probabilities = (
            complex_probabilities[complex_lookup[row_index]]
            if row_index in complex_lookup else parent_probabilities
        )
        for mutation_text in mutations:
            mutation = MUTATION_PATTERN.fullmatch(mutation_text)
            position = int(mutation.group(2))
            if position == 95:
                unseen[row_index] += 1
                continue
            source_index = scorer.residue_index(mutation.group(1))
            destination_index = scorer.residue_index(mutation.group(3))
            scores[row_index] += (
                probabilities[position - 1, destination_index]
                - parent_probabilities[position - 1, source_index]
            )
    output["if_loglik"] = scores
    output["if_unmodeled_mutations"] = unseen
    output.loc[output["if_unmodeled_mutations"].gt(0), "if_loglik"] = np.nan
    if output.loc[output["mutation_set"].str.contains(r"95[A-Z]"), "if_unmodeled_mutations"].eq(0).any():
        raise AssertionError("position-95 substitutions must be marked unmodeled by 5OD1")
    return output


def reconstruct_single_selection_rule(
    singles: pd.DataFrame,
    suggested: pd.DataFrame,
    position_properties: pd.DataFrame,
    *,
    rank_cutoff: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Test the recalled mean-rank/top-rank plus positive-mutability selection rule."""
    frame = singles.copy()
    if "position_mutability" not in frame:
        frame = frame.merge(
            position_properties[["position", "position_mutability"]],
            on="position",
            validate="many_to_one",
        )
    frame["consensus_rank"] = (frame["ridge_rank"] + frame["contrastive_rank"]) / 2.0
    frame["rule_selected"] = frame["consensus_rank"].le(rank_cutoff) | (
        (frame["ridge_rank"].le(rank_cutoff) | frame["contrastive_rank"].le(rank_cutoff))
        & frame["position_mutability"].gt(0)
    )
    selected = set(
        suggested.loc[suggested["variant_type"].eq("single"), "mutation_set"].astype(str)
    )
    predicted = set(frame.loc[frame["rule_selected"], "mutation_set"].astype(str))
    frame["actually_suggested"] = frame["mutation_set"].isin(selected)
    summary = {
        "actual_n": len(selected),
        "rule_n": len(predicted),
        "true_positive_n": len(selected & predicted),
        "recall": len(selected & predicted) / len(selected),
        "precision": len(selected & predicted) / len(predicted),
        "unexplained": sorted(selected - predicted),
        "extra": sorted(predicted - selected),
    }
    return frame, summary


def reconstruct_multi_selection_rule(
    multi_union: pd.DataFrame,
    suggested: pd.DataFrame,
    position_properties: pd.DataFrame,
    *,
    rank_cutoff: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Test the recalled rule on multi-mutants using any positive-mutability position."""
    mutability = position_properties.set_index("position")["position_mutability"]
    frame = multi_union.copy()
    frame["position_mutability"] = frame["mutation_set"].map(
        lambda value: max(
            mutability.loc[list(mutation_positions(parse_mutation_set(value)))]
        )
    )
    frame["consensus_rank"] = (frame["ridge_rank"] + frame["contrastive_rank"]) / 2.0
    frame["rule_selected"] = frame["consensus_rank"].le(rank_cutoff) | (
        (frame["ridge_source_rank"].le(rank_cutoff)
         | frame["contrastive_source_rank"].le(rank_cutoff))
        & frame["position_mutability"].gt(0)
    )
    selected = set(
        suggested.loc[suggested["variant_type"].eq("multi"), "mutation_set"].astype(str)
    )
    predicted = set(frame.loc[frame["rule_selected"], "mutation_set"].astype(str))
    frame["actually_suggested"] = frame["mutation_set"].isin(selected)
    summary = {
        "actual_n": len(selected),
        "rule_n": len(predicted),
        "true_positive_n": len(selected & predicted),
        "recall": len(selected & predicted) / len(selected),
        "precision": len(selected & predicted) / len(predicted),
        "unexplained": sorted(selected - predicted),
        "extra": sorted(predicted - selected),
    }
    return frame, summary


def deterministic_matched_controls(
    singles: pd.DataFrame,
    suggested: pd.DataFrame,
    *,
    seed: int,
) -> pd.DataFrame:
    """Choose one non-suggested single per suggestion with exact position-mutability matching."""
    rng = np.random.default_rng(seed)
    suggestions = suggested.loc[suggested["variant_type"].eq("single")].copy()
    excluded = set(suggestions["sequence"])
    pool = singles.loc[~singles["sequence"].isin(excluded) & singles["position_mutability"].gt(0)].copy()
    available = set(pool.index)
    rows = []
    for suggestion in suggestions.sort_values("mutation_set").itertuples(index=False):
        exact = pool.loc[
            pool.index.isin(available)
            & np.isclose(pool["position_mutability"], suggestion.position_mutability)
        ]
        if exact.empty:
            remaining = pool.loc[pool.index.isin(available)].copy()
            distance = (remaining["position_mutability"] - suggestion.position_mutability).abs()
            exact = remaining.loc[distance.eq(distance.min())]
        chosen_index = int(rng.choice(exact.index.to_numpy()))
        available.remove(chosen_index)
        chosen = pool.loc[chosen_index].to_dict()
        chosen["matched_to_sequence"] = suggestion.sequence
        chosen["matched_to_mutation"] = suggestion.mutation_set
        rows.append(chosen)
    return pd.DataFrame(rows)


def cliffs_delta(first: Sequence[float], second: Sequence[float]) -> float:
    """Return Cliff's delta, positive when values in the first group are larger."""
    left = np.asarray(first, dtype=float)
    right = np.asarray(second, dtype=float)
    left = left[np.isfinite(left)]
    right = right[np.isfinite(right)]
    if not len(left) or not len(right):
        return np.nan
    return float((np.greater.outer(left, right).sum() - np.less.outer(left, right).sum()) / (len(left) * len(right)))


def bootstrap_cliffs_delta(
    first: Sequence[float], second: Sequence[float], *, iterations: int, seed: int
) -> tuple[float, float]:
    """Bootstrap a percentile interval for Cliff's delta by resampling variants."""
    left = np.asarray(first, dtype=float)
    right = np.asarray(second, dtype=float)
    left = left[np.isfinite(left)]
    right = right[np.isfinite(right)]
    if len(left) < 2 or len(right) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    values = np.empty(iterations, dtype=float)
    for index in range(iterations):
        values[index] = cliffs_delta(
            rng.choice(left, size=len(left), replace=True),
            rng.choice(right, size=len(right), replace=True),
        )
    return tuple(np.quantile(values, [0.025, 0.975]))


def bootstrap_spearman(
    first: Sequence[float], second: Sequence[float], *, iterations: int, seed: int
) -> tuple[float, float]:
    """Bootstrap a percentile interval for Spearman correlation over variants."""
    frame = pd.DataFrame({"first": first, "second": second}).dropna()
    if len(frame) < 5:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(iterations):
        sampled = frame.iloc[rng.integers(0, len(frame), len(frame))]
        value = spearmanr(sampled["first"], sampled["second"]).correlation
        if np.isfinite(value):
            values.append(value)
    return tuple(np.quantile(values, [0.025, 0.975])) if values else (np.nan, np.nan)


def benjamini_hochberg(values: Iterable[float]) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted p-values, preserving NaNs."""
    pvalues = np.asarray(list(values), dtype=float)
    adjusted = np.full(len(pvalues), np.nan)
    finite = np.flatnonzero(np.isfinite(pvalues))
    if not len(finite):
        return adjusted
    order = finite[np.argsort(pvalues[finite])]
    ranked = pvalues[order] * len(order) / np.arange(1, len(order) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted[order] = np.minimum(ranked, 1.0)
    return adjusted


def property_contrasts(
    suggested: pd.DataFrame,
    full_spaces: Mapping[str, pd.DataFrame],
    matched_singles: pd.DataFrame,
    properties: Sequence[str],
    *,
    iterations: int,
    seed: int,
) -> pd.DataFrame:
    """Compare suggestions with full-space and mutability-matched controls by variant type."""
    rows = []
    for variant_type in ("single", "multi"):
        selected = suggested.loc[suggested["variant_type"].eq(variant_type)]
        full = full_spaces[variant_type]
        full = full.loc[~full["sequence"].isin(selected["sequence"])]
        controls = matched_singles if variant_type == "single" else full.iloc[0:0]
        for contrast, control in (("full_intersected_space", full), ("mutability_matched", controls)):
            for offset, property_name in enumerate(properties):
                left = selected[property_name].dropna().to_numpy(dtype=float)
                right = control[property_name].dropna().to_numpy(dtype=float)
                status = "tested" if len(left) >= 5 and len(right) >= 5 else "descriptive_n_lt_5"
                pvalue = (
                    float(mannwhitneyu(left, right, alternative="two-sided").pvalue)
                    if status == "tested" else np.nan
                )
                low, high = bootstrap_cliffs_delta(
                    left, right, iterations=iterations, seed=seed + offset
                )
                rows.append(
                    {
                        "variant_type": variant_type,
                        "contrast": contrast,
                        "property": property_name,
                        "suggested_n": len(left),
                        "control_n": len(right),
                        "suggested_median": float(np.median(left)) if len(left) else np.nan,
                        "control_median": float(np.median(right)) if len(right) else np.nan,
                        "cliffs_delta": cliffs_delta(left, right),
                        "cliffs_delta_ci_low": low,
                        "cliffs_delta_ci_high": high,
                        "pvalue": pvalue,
                        "status": status,
                    }
                )
    output = pd.DataFrame(rows)
    output["pvalue_bh"] = np.nan
    for _, indices in output.groupby(["variant_type", "contrast"]).groups.items():
        output.loc[indices, "pvalue_bh"] = benjamini_hochberg(output.loc[indices, "pvalue"])
    return output


def selection_group_tests(
    suggested: pd.DataFrame, properties: Sequence[str]
) -> pd.DataFrame:
    """Run Kruskal-Wallis only where all three selection groups have at least five values."""
    rows = []
    groups = ("consensus", "ridge_only", "ct_only")
    for variant_type in ("single", "multi"):
        subset = suggested.loc[suggested["variant_type"].eq(variant_type)]
        for property_name in properties:
            values = [
                subset.loc[subset["selection_group"].eq(group), property_name].dropna().to_numpy()
                for group in groups
            ]
            status = "tested" if all(len(group) >= 5 for group in values) else "descriptive_group_n_lt_5"
            statistic, pvalue = kruskal(*values) if status == "tested" else (np.nan, np.nan)
            rows.append(
                {
                    "variant_type": variant_type,
                    "property": property_name,
                    "consensus_n": len(values[0]),
                    "ridge_only_n": len(values[1]),
                    "ct_only_n": len(values[2]),
                    "kruskal_statistic": statistic,
                    "pvalue": pvalue,
                    "status": status,
                }
            )
    output = pd.DataFrame(rows)
    output["pvalue_bh"] = np.nan
    for variant_type, indices in output.groupby("variant_type").groups.items():
        output.loc[indices, "pvalue_bh"] = benjamini_hochberg(output.loc[indices, "pvalue"])
    return output


def rank_property_correlations(
    singles: pd.DataFrame,
    properties: Sequence[str],
    *,
    iterations: int,
    seed: int,
) -> pd.DataFrame:
    """Correlate each model's within-intersection rank with every predeclared property."""
    rows = []
    for model, rank in (("ridge", "ridge_rank"), ("contrastive", "contrastive_rank")):
        for offset, property_name in enumerate(properties):
            data = singles[[rank, property_name]].dropna()
            correlation = spearmanr(data[rank], data[property_name])
            low, high = bootstrap_spearman(
                data[rank], data[property_name], iterations=iterations, seed=seed + offset
            )
            rows.append(
                {
                    "model": model,
                    "property": property_name,
                    "n": len(data),
                    "spearman_rank_vs_property": correlation.correlation,
                    "spearman_ci_low": low,
                    "spearman_ci_high": high,
                    "pvalue": correlation.pvalue,
                }
            )
    output = pd.DataFrame(rows)
    output["pvalue_bh"] = np.nan
    for model, indices in output.groupby("model").groups.items():
        output.loc[indices, "pvalue_bh"] = benjamini_hochberg(output.loc[indices, "pvalue"])
    return output


def activity_property_correlations(
    activity: pd.DataFrame,
    properties: Sequence[str],
    *,
    iterations: int,
    seed: int,
) -> pd.DataFrame:
    """Relate properties to preliminary polyclonal rates, separately by variant type."""
    rows = []
    for variant_type in ("single", "multi"):
        subset = activity.loc[activity["variant_type"].eq(variant_type)]
        for offset, property_name in enumerate(properties):
            data = subset[[property_name, "preliminary_polyclonal_rate_mean"]].dropna()
            if len(data) < 5:
                correlation, pvalue, low, high, status = np.nan, np.nan, np.nan, np.nan, "descriptive_n_lt_5"
            else:
                result = spearmanr(data[property_name], data["preliminary_polyclonal_rate_mean"])
                low, high = bootstrap_spearman(
                    data[property_name], data["preliminary_polyclonal_rate_mean"],
                    iterations=iterations, seed=seed + offset,
                )
                correlation, pvalue, status = result.correlation, result.pvalue, "tested_preliminary"
            rows.append(
                {
                    "variant_type": variant_type,
                    "property": property_name,
                    "n": len(data),
                    "spearman": correlation,
                    "spearman_ci_low": low,
                    "spearman_ci_high": high,
                    "pvalue": pvalue,
                    "status": status,
                }
            )
    output = pd.DataFrame(rows)
    output["pvalue_bh"] = np.nan
    for variant_type, indices in output.groupby("variant_type").groups.items():
        output.loc[indices, "pvalue_bh"] = benjamini_hochberg(output.loc[indices, "pvalue"])
    return output
