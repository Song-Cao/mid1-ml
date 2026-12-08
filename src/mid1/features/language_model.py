"""Batched ESM-2 and ESM-C embeddings and parent-relative representations."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from crossfit.esmc import masked_log_probabilities as esmc_masked_log_probabilities
from mid1.numbering import construct_to_mature, mature_to_construct

MaskedScorer = Callable[[Sequence[str], Sequence[int], int], np.ndarray]


@dataclass(frozen=True)
class ESM2Model:
    """A Hugging Face ESM-2 masked model with its tokenizer."""

    model: torch.nn.Module
    tokenizer: object


def load_esm2(checkpoint: str, device: str | torch.device = "cuda") -> ESM2Model:
    """Load ESM-2 650M from a pinned Hugging Face checkpoint."""
    from transformers import AutoTokenizer, EsmForMaskedLM

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = EsmForMaskedLM.from_pretrained(checkpoint).to(device).eval()
    return ESM2Model(model=model, tokenizer=tokenizer)


@torch.inference_mode()
def extract_esm2_residue(
    bundle: ESM2Model, sequences: Sequence[str], *, batch_size: int
) -> np.ndarray:
    """Return float32 ESM-2 states of shape N by 101 by 1280, including BOS/EOS."""
    values = _validate_equal_sequences(sequences)
    device = next(bundle.model.parameters()).device
    rows: list[np.ndarray] = []
    for start in range(0, len(values), batch_size):
        batch = values[start : start + batch_size]
        tokens = bundle.tokenizer(
            batch, return_tensors="pt", padding=False, add_special_tokens=True
        )["input_ids"].to(device)
        output = bundle.model(tokens, output_hidden_states=True)
        hidden = output.hidden_states[-1]
        if hidden.shape[1] != len(values[0]) + 2:
            raise AssertionError("ESM-2 token count is not construct length plus BOS/EOS")
        rows.append(hidden.float().cpu().numpy())
    return np.concatenate(rows, axis=0)


@torch.inference_mode()
def extract_esmc_residue(
    model: torch.nn.Module, sequences: Sequence[str], *, batch_size: int
) -> np.ndarray:
    """Return float32 ESM-C states of shape N by 101 by 1152, including BOS/EOS."""
    values = _validate_equal_sequences(sequences)
    model.eval()
    rows: list[np.ndarray] = []
    for start in range(0, len(values), batch_size):
        batch = values[start : start + batch_size]
        tokens = model._tokenize(batch)
        hidden = model(sequence_tokens=tokens).embeddings
        if hidden.shape[1] != len(values[0]) + 2:
            raise AssertionError("ESM-C token count is not construct length plus BOS/EOS")
        rows.append(hidden.float().cpu().numpy())
    return np.concatenate(rows, axis=0)


def mean_pool(residue: np.ndarray) -> np.ndarray:
    """Mean-pool N by (L+2) by d states over residue tokens, excluding BOS/EOS."""
    values = np.asarray(residue, dtype=np.float32)
    if values.ndim != 3 or values.shape[1] < 3:
        raise ValueError("residue embeddings must have shape N by (L+2) by d")
    return values[:, 1:-1].mean(axis=1, dtype=np.float32)


def residue_delta(variant: np.ndarray, parent: np.ndarray) -> np.ndarray:
    """Subtract aligned parent token states from variant states in float32."""
    variant_values = np.asarray(variant, dtype=np.float32)
    parent_values = np.asarray(parent, dtype=np.float32)
    if variant_values.shape != parent_values.shape or variant_values.ndim != 3:
        raise ValueError("variant and parent residues must have identical N by tokens by d shapes")
    return variant_values - parent_values


def mutation_token_indices(sequence: str, parent_sequence: str) -> tuple[int, ...]:
    """Return BOS-aware token indices for mature substitutions, asserting the +4 offset."""
    if len(sequence) != 99 or len(parent_sequence) != 99:
        raise ValueError("mutation-indexed features require two 99-aa constructs")
    positions: list[int] = []
    for construct_position, (observed, parent) in enumerate(
        zip(sequence, parent_sequence), start=1
    ):
        if observed == parent or construct_position <= 4:
            continue
        mature_position = construct_to_mature(construct_position)
        token_index = mature_to_construct(mature_position)
        if token_index != mature_position + 4:
            raise AssertionError("mature-to-construct numbering is not the required +4 offset")
        positions.append(token_index)
    return tuple(positions)


def construct_difference_indices(sequence: str, parent_sequence: str) -> tuple[int, ...]:
    """Return zero-based construct coordinates that differ from the named parent."""
    if len(sequence) != 99 or len(parent_sequence) != 99:
        raise ValueError("difference-indexed features require two 99-aa constructs")
    return tuple(
        position
        for position, (observed, parent) in enumerate(zip(sequence, parent_sequence))
        if observed != parent
    )


def mutation_pool(
    residue: np.ndarray,
    sequences: Sequence[str],
    parent_sequences: Sequence[str],
) -> np.ndarray:
    """Pool token states over mature substitutions; zero encodes no mature substitutions."""
    values = np.asarray(residue, dtype=np.float32)
    if values.ndim != 3 or len(values) != len(sequences) or len(values) != len(parent_sequences):
        raise ValueError("residues, sequences and parents must align")
    pooled = np.zeros((len(values), values.shape[-1]), dtype=np.float32)
    for row, (sequence, parent) in enumerate(zip(sequences, parent_sequences)):
        positions = mutation_token_indices(sequence, parent)
        if positions:
            pooled[row] = values[row, list(positions)].mean(axis=0, dtype=np.float32)
    return pooled


def parent_relative_pll(
    sequences: Sequence[str],
    parent_sequences: Sequence[str],
    scorer: MaskedScorer,
    *,
    batch_size: int,
) -> np.ndarray:
    """Sum observed masked log-probability differences over construct substitutions."""
    variants = _validate_equal_sequences(sequences)
    parents = _validate_equal_sequences(parent_sequences)
    if len(variants) != len(parents) or len(variants[0]) != len(parents[0]):
        raise ValueError("variant and parent sequence batches must align")
    task_sequences: list[str] = []
    task_positions: list[int] = []
    task_rows: list[int] = []
    task_signs: list[float] = []
    for row, (sequence, parent) in enumerate(zip(variants, parents)):
        for construct_index in construct_difference_indices(sequence, parent):
            task_sequences.extend((sequence, parent))
            task_positions.extend((construct_index, construct_index))
            task_rows.extend((row, row))
            task_signs.extend((1.0, -1.0))
    scores = np.zeros((len(variants), 1), dtype=np.float64)
    if not task_sequences:
        return scores
    values = scorer(task_sequences, task_positions, batch_size)
    if np.asarray(values).shape != (len(task_sequences),):
        raise ValueError("masked scorer must return one value per task")
    np.add.at(scores[:, 0], np.asarray(task_rows), np.asarray(values) * np.asarray(task_signs))
    return scores


@torch.inference_mode()
def esm2_masked_log_probabilities(
    bundle: ESM2Model,
    sequences: Sequence[str],
    positions: Sequence[int],
    batch_size: int,
) -> np.ndarray:
    """Score observed ESM-2 residues in batched singly-masked constructs."""
    if len(sequences) != len(positions) or not sequences:
        raise ValueError("masked tasks must align and be non-empty")
    device = next(bundle.model.parameters()).device
    outputs: list[np.ndarray] = []
    for start in range(0, len(sequences), batch_size):
        batch = list(sequences[start : start + batch_size])
        batch_positions = np.asarray(positions[start : start + batch_size], dtype=np.int64)
        tokens = bundle.tokenizer(
            batch, return_tensors="pt", padding=False, add_special_tokens=True
        )["input_ids"].to(device)
        row = torch.arange(len(batch), device=device)
        token_positions = torch.as_tensor(batch_positions + 1, device=device)
        observed = tokens[row, token_positions].clone()
        tokens[row, token_positions] = int(bundle.tokenizer.mask_token_id)
        logits = bundle.model(tokens).logits
        log_probabilities = torch.log_softmax(logits[row, token_positions].float(), dim=-1)
        outputs.append(log_probabilities[row, observed].cpu().numpy())
    return np.concatenate(outputs).astype(np.float64)


def esmc_scorer(model: torch.nn.Module) -> MaskedScorer:
    """Bind the reused CROSSFIT ESM-C masked scorer to one resident model."""
    return lambda sequences, positions, batch_size: esmc_masked_log_probabilities(
        model, sequences, positions, batch_size=batch_size
    )


def _validate_equal_sequences(sequences: Sequence[str]) -> list[str]:
    values = [str(sequence) for sequence in sequences]
    if not values or len({len(sequence) for sequence in values}) != 1:
        raise ValueError("a non-empty batch of equal-length sequences is required")
    return values
