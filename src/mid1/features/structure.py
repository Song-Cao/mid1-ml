"""5OD1 preparation, mature-number verification and inverse-folding scoring."""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from Bio.PDB import MMCIFParser, PDBIO, Select
from Bio.SeqUtils import seq1

from mid1.features.language_model import construct_difference_indices
from mid1.numbering import MATURE_LENGTH, reference_sequence


@dataclass(frozen=True)
class StructureSelection:
    """Exact 5OD1 chain and non-protein residues retained for one score."""

    name: str
    chain: str
    hetero_residues: tuple[tuple[str, int], ...]


SELECTIONS = (
    StructureSelection("ligandmpnn", "A", (("ZN", 101), ("9RQ", 102))),
    StructureSelection("ligandmpnn_no_ts", "A", (("ZN", 101),)),
    StructureSelection("proteinmpnn", "A", ()),
)


def fetch_structure(url: str, destination: str | Path, expected_sha256: str) -> Path:
    """Fetch one public structure and require its pinned SHA-256 digest."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"structure checksum mismatch: expected {expected_sha256}, found {digest}")
    return path


def pdb_to_mature_mapping(
    cif_path: str | Path, *, chain_id: str = "A", reference_name: str = "MID1sc10"
) -> pd.DataFrame:
    """Map 5OD1 author residue numbers onto mature 1..95 and assert identities."""
    structure = MMCIFParser(QUIET=True).get_structure("5OD1", str(cif_path))
    chain = next(structure.get_models())[chain_id]
    residues = {residue.id[1]: residue for residue in chain if residue.id[0] == " "}
    reference = reference_sequence(reference_name)
    rows = []
    mismatches = []
    for position in range(1, MATURE_LENGTH + 1):
        residue = residues.get(position)
        observed = None if residue is None else seq1(residue.resname)
        expected = reference[position - 1]
        if observed is not None and observed != expected:
            mismatches.append((position, observed, expected))
        rows.append(
            {
                "mature_position": position,
                "pdb_chain": chain_id if residue is not None else "",
                "pdb_author_resseq": position if residue is not None else np.nan,
                "pdb_insertion_code": "" if residue is None else residue.id[2].strip(),
                "pdb_residue": observed if observed is not None else "",
                "reference_residue": expected,
                "modeled": residue is not None,
            }
        )
    unexpected = sorted(set(residues) - set(range(1, MATURE_LENGTH + 1)))
    if unexpected:
        raise AssertionError(f"unexpected standard chain-A residue numbers: {unexpected}")
    if mismatches:
        raise AssertionError(f"5OD1 residue identities disagree with MID1sc10: {mismatches}")
    return pd.DataFrame(rows)


class _Selection(Select):
    def __init__(self, selection: StructureSelection) -> None:
        self.selection = selection

    def accept_model(self, model) -> bool:
        return model.id == 0

    def accept_chain(self, chain) -> bool:
        return chain.id == self.selection.chain

    def accept_residue(self, residue) -> bool:
        if residue.id[0] == " ":
            return True
        return (residue.resname, residue.id[1]) in self.selection.hetero_residues


def prepare_5od1(cif_path: str | Path, output_root: str | Path) -> dict[str, object]:
    """Write three exact chain-A selections and the asserted mature mapping."""
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    mapping = pdb_to_mature_mapping(cif_path)
    mapping_path = root / "5OD1_mature_mapping.csv"
    mapping.to_csv(mapping_path, index=False)
    structure = MMCIFParser(QUIET=True).get_structure("5OD1", str(cif_path))
    outputs: dict[str, str] = {}
    for selection in SELECTIONS:
        destination = root / f"5OD1_chainA_{selection.name}.pdb"
        writer = PDBIO()
        writer.set_structure(structure)
        writer.save(str(destination), _Selection(selection))
        outputs[selection.name] = destination.name
    manifest = {
        "pdb_id": "5OD1",
        "chain": "A",
        "mapping": "PDB author residue n -> mature residue n",
        "mapped_positions": mapping.loc[mapping["modeled"], "mature_position"].astype(int).tolist(),
        "explicit_gaps": mapping.loc[~mapping["modeled"], "mature_position"].astype(int).tolist(),
        "selections": {
            selection.name: {
                "protein": "chain A standard residues",
                "hetero_residues": [f"{name}:A:{number}" for name, number in selection.hetero_residues],
                "file": outputs[selection.name],
            }
            for selection in SELECTIONS
        },
    }
    (root / "5OD1_selection_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return manifest


def parent_relative_structure_score(
    sequences: Sequence[str],
    parent_sequences: Sequence[str],
    scorer: Callable[[Sequence[str], Sequence[Sequence[int]]], np.ndarray],
) -> np.ndarray:
    """Return IF log-likelihood differences at construct differences modeled by 5OD1."""
    if len(sequences) != len(parent_sequences):
        raise ValueError("variant and parent sequence batches must align")
    task_sequences: list[str] = []
    task_positions: list[tuple[int, ...]] = []
    for sequence, parent in zip(sequences, parent_sequences):
        positions = tuple(
            position
            for position in construct_difference_indices(sequence, parent)
            if 4 <= position < 98
        )
        task_sequences.extend((sequence, parent))
        task_positions.extend((positions, positions))
    values = np.asarray(scorer(task_sequences, task_positions), dtype=np.float64)
    if values.shape != (len(task_sequences),):
        raise ValueError("structure scorer must return one scalar per sequence-position task")
    return (values[0::2] - values[1::2]).astype(np.float32)[:, None]


class LigandMPNNScorer:
    """Batched single-residue log-likelihood scorer using the official LigandMPNN code."""

    def __init__(
        self,
        repository: str | Path,
        pdb_path: str | Path,
        checkpoint_path: str | Path,
        *,
        model_type: str,
        use_atom_context: bool,
        batch_size: int,
        cutoff_angstrom: float,
        device: str = "cuda",
    ) -> None:
        self.device = torch.device(device)
        self.batch_size = batch_size
        data_utils, model_utils = _ligandmpnn_modules(Path(repository))
        self._restype_to_int = data_utils.restype_str_to_int
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        atom_context_num = checkpoint["atom_context_num"] if model_type == "ligand_mpnn" else 1
        self.model = model_utils.ProteinMPNN(
            node_features=128,
            edge_features=128,
            hidden_dim=128,
            num_encoder_layers=3,
            num_decoder_layers=3,
            k_neighbors=checkpoint["num_edges"],
            device=self.device,
            atom_context_num=atom_context_num,
            model_type=model_type,
            ligand_mpnn_use_side_chain_context=0,
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self._cat_neighbors_nodes = model_utils.cat_neighbors_nodes
        protein_dict, _, _, _, _ = data_utils.parse_PDB(
            str(pdb_path), device=self.device, chains="A", parse_all_atoms=False
        )
        protein_dict["chain_mask"] = torch.ones_like(protein_dict["R_idx"], device=self.device)
        self.template = data_utils.featurize(
            protein_dict,
            cutoff_for_score=cutoff_angstrom,
            use_atom_context=int(use_atom_context),
            number_of_ligand_atoms=atom_context_num,
            model_type=model_type,
        )
        self.template["symmetry_residues"] = [[]]

    @torch.inference_mode()
    def __call__(
        self,
        construct_sequences: Sequence[str],
        construct_positions: Sequence[Sequence[int]],
    ) -> np.ndarray:
        """Score requested construct positions 5..98; tags and mature 95 are gaps."""
        if len(construct_sequences) != len(construct_positions):
            raise ValueError("structure sequences and construct positions must align")
        outputs: list[np.ndarray] = []
        for start in range(0, len(construct_sequences), self.batch_size):
            batch = list(construct_sequences[start : start + self.batch_size])
            batch_positions = list(construct_positions[start : start + self.batch_size])
            mature = [sequence[4:98] for sequence in batch]
            if any(len(sequence) != 94 for sequence in mature):
                raise ValueError("structure scoring requires 99-aa constructs")
            if any(
                position < 4 or position >= 98
                for positions in batch_positions
                for position in positions
            ):
                raise ValueError("5OD1 only models construct positions 5..98")
            encoded = torch.tensor(
                [[self._restype_to_int[residue] for residue in sequence] for sequence in mature],
                dtype=torch.long,
                device=self.device,
            )
            features = _repeat_template(self.template, len(batch))
            features["S"] = encoded
            features["randn"] = torch.ones((len(batch), 94), device=self.device)
            log_probs = _single_aa_log_probs_batch(
                self.model, features, self._cat_neighbors_nodes
            )
            observed = torch.gather(log_probs, 2, encoded.unsqueeze(-1)).squeeze(-1)
            totals = torch.zeros(len(batch), dtype=torch.float32, device=self.device)
            for row, positions in enumerate(batch_positions):
                if positions:
                    modeled_positions = torch.as_tensor(
                        [position - 4 for position in positions],
                        dtype=torch.long,
                        device=self.device,
                    )
                    totals[row] = observed[row, modeled_positions].sum()
            outputs.append(totals.cpu().numpy())
        return np.concatenate(outputs).astype(np.float64)

    @torch.inference_mode()
    def log_probabilities(self, construct_sequences: Sequence[str]) -> np.ndarray:
        """Return amino-acid log probabilities with shape N by 94 by 21 for 5OD1."""
        outputs: list[np.ndarray] = []
        for start in range(0, len(construct_sequences), self.batch_size):
            batch = list(construct_sequences[start : start + self.batch_size])
            mature = [sequence[4:98] for sequence in batch]
            if any(len(sequence) != 94 for sequence in mature):
                raise ValueError("structure scoring requires 99-aa constructs")
            encoded = torch.tensor(
                [[self._restype_to_int[residue] for residue in sequence] for sequence in mature],
                dtype=torch.long,
                device=self.device,
            )
            features = _repeat_template(self.template, len(batch))
            features["S"] = encoded
            features["randn"] = torch.ones((len(batch), 94), device=self.device)
            outputs.append(
                _single_aa_log_probs_batch(
                    self.model, features, self._cat_neighbors_nodes
                ).float().cpu().numpy()
            )
        return np.concatenate(outputs, axis=0).astype(np.float32)

    def residue_index(self, amino_acid: str) -> int:
        """Return the model vocabulary index for one standard amino acid."""
        return int(self._restype_to_int[amino_acid])


def _repeat_template(template: Mapping[str, object], batch_size: int) -> dict[str, object]:
    repeated: dict[str, object] = {}
    for name, value in template.items():
        if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == 1:
            repeated[name] = value.repeat(batch_size, *([1] * (value.ndim - 1)))
        else:
            repeated[name] = value
    return repeated


def _single_aa_log_probs_batch(model, features, cat_neighbors_nodes):
    """Vectorise LigandMPNN's single-aa score over distinct sequences on one backbone."""
    sequence = features["S"]
    mask = features["mask"]
    random_order = features["randn"]
    batch_size, length = sequence.shape
    device = sequence.device
    encoded_nodes, encoded_edges, neighbor_index = model.encode(features)
    output = torch.zeros((batch_size, length, 21), device=device, dtype=torch.float32)
    for position in range(length):
        nodes = encoded_nodes.clone()
        neighbors = neighbor_index.clone()
        order_mask = torch.ones(length, device=device, dtype=torch.float32)
        order_mask[position] = 0.0
        decoding_order = torch.argsort((order_mask + 0.0001) * torch.abs(random_order))
        permutation = torch.nn.functional.one_hot(decoding_order, num_classes=length).float()
        backward = torch.einsum(
            "ij,biq,bjp->bqp",
            1 - torch.triu(torch.ones(length, length, device=device)),
            permutation,
            permutation,
        )
        attend = torch.gather(backward, 2, neighbors).unsqueeze(-1)
        one_dimensional_mask = mask.view((batch_size, length, 1, 1))
        mask_backward = one_dimensional_mask * attend
        mask_forward = one_dimensional_mask * (1.0 - attend)
        sequence_nodes = model.W_s(sequence)
        sequence_edges = cat_neighbors_nodes(sequence_nodes, encoded_edges, neighbors)
        empty_sequence_edges = cat_neighbors_nodes(
            torch.zeros_like(sequence_nodes), encoded_edges, neighbors
        )
        encoded_context = cat_neighbors_nodes(nodes, empty_sequence_edges, neighbors)
        encoded_context_forward = mask_forward * encoded_context
        for layer in model.decoder_layers:
            sequence_context = cat_neighbors_nodes(nodes, sequence_edges, neighbors)
            sequence_context = mask_backward * sequence_context + encoded_context_forward
            nodes = layer(nodes, sequence_context, mask)
        logits = model.W_out(nodes)
        output[:, position, :] = torch.log_softmax(logits[:, position, :], dim=-1)
    return output


def _ligandmpnn_modules(repository: Path):
    repository_string = str(repository.resolve())
    if repository_string not in sys.path:
        sys.path.insert(0, repository_string)
    return importlib.import_module("data_utils"), importlib.import_module("model_utils")
