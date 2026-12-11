"""ESM-C loading and masked inference reused from Interpretable_PLM."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch

_ESMC_FACTORY: Callable[..., torch.nn.Module] | None = None


def set_esmc_factory(factory: Callable[..., torch.nn.Module] | None) -> None:
    """Set a process-local model factory for managed execution runtimes."""
    global _ESMC_FACTORY
    _ESMC_FACTORY = factory


def load_esmc(
    model_name: str,
    device: str | torch.device = "cuda",
    *,
    repository: str | None = None,
    expected_revision: str | None = None,
) -> torch.nn.Module:
    """Load a pinned open ESM-C checkpoint in inference mode."""
    if _ESMC_FACTORY is not None:
        model = _ESMC_FACTORY(
            model_name=model_name,
            device=device,
            repository=repository,
            expected_revision=expected_revision,
        )
        if not isinstance(model, torch.nn.Module):
            raise TypeError("the managed ESM-C factory did not return a torch module")
        return model.eval()
    from esm.models.esmc import ESMC

    if repository is not None and expected_revision is not None:
        from esm.models.esmc.model import EsmcForMaskedLM

        target_device = torch.device(device)
        native = EsmcForMaskedLM.from_pretrained(
            repository,
            device=target_device,
            dtype=torch.bfloat16 if target_device.type != "cpu" else None,
            attn_implementation="flash_attention_2",
            revision=expected_revision,
        )
        model = ESMC(model=native)
    else:
        model = ESMC.from_pretrained(model_name, device=torch.device(device))
    return model.eval()


@torch.inference_mode()
def masked_log_probabilities(
    model: torch.nn.Module,
    sequences: Sequence[str],
    positions: Sequence[int],
    *,
    batch_size: int,
) -> np.ndarray:
    """Read log P(observed residue | masked context) for zero-based positions."""
    values = [str(value) for value in sequences]
    position_values = np.asarray(positions, dtype=np.int64)
    if len(values) != len(position_values) or not values:
        raise ValueError("masked tasks must align and be non-empty")
    if any(position < 0 or position >= len(sequence) for sequence, position in zip(values, position_values)):
        raise ValueError("masked position is outside its sequence")
    outputs: list[np.ndarray] = []
    model.eval()
    for start in range(0, len(values), batch_size):
        batch = values[start : start + batch_size]
        batch_positions = position_values[start : start + batch_size]
        tokens = model._tokenize(batch)
        row = torch.arange(len(batch), device=tokens.device)
        token_positions = torch.as_tensor(batch_positions + 1, device=tokens.device)
        observed = tokens[row, token_positions].clone()
        tokens[row, token_positions] = int(model.tokenizer.mask_token_id)
        logits = model(sequence_tokens=tokens).sequence_logits
        log_probabilities = torch.log_softmax(logits[row, token_positions].float(), dim=-1)
        outputs.append(log_probabilities[row, observed].cpu().numpy())
    return np.concatenate(outputs).astype(np.float64)
