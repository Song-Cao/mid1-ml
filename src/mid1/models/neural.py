"""Neural absolute and contrastive architectures for the MID1 benchmark."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class MLPRegressor(nn.Module):
    """Map N by d pooled embeddings to N scalar fitness predictions."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


class DifferenceMLP(nn.Module):
    """Use one shared MLP scorer and predict score(B) minus score(A)."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.scorer = MLPRegressor(input_dim, hidden_dim, dropout)

    def forward(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        first_fitness: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del first_fitness
        return self.scorer(second) - self.scorer(first)


class ResidueCNN(nn.Module):
    """Map N by 101 by d residue states to N scalar predictions."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        middle = min(128, hidden_dim)
        self.stem = nn.Sequential(
            nn.Conv1d(input_dim, middle, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(middle),
            nn.ReLU(),
            nn.Conv1d(middle, hidden_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        pooled = self.stem(features.transpose(1, 2)).squeeze(-1)
        return self.head(pooled).squeeze(-1)


class TransformerBlock1D(nn.Module):
    """Inherited pre-normalized self-attention block over residue tokens."""

    def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        normalized = self.norm1(features)
        query = self.q_proj(normalized).transpose(0, 1)
        key = self.k_proj(normalized).transpose(0, 1)
        value = self.v_proj(normalized).transpose(0, 1)
        attended, _ = self.attention(query, key, value, need_weights=False)
        features = features + attended.transpose(0, 1)
        return features + self.feed_forward(self.norm2(features))


class ConvStem1D(nn.Module):
    """Suggestion-notebook convolutional stem for N by L by d inputs."""

    def __init__(self, input_dim: int, channels: tuple[int, ...]) -> None:
        super().__init__()
        layers = []
        in_channels = input_dim
        kernels = (7, 3, 3)
        for out_channels, kernel in zip(channels, kernels):
            layers.extend(
                [
                    nn.Conv1d(
                        in_channels,
                        out_channels,
                        kernel_size=kernel,
                        stride=2,
                        padding=kernel // 2,
                        bias=False,
                    ),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(),
                ]
            )
            in_channels = out_channels
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features.transpose(1, 2)).transpose(1, 2)


class CTContrastive(nn.Module):
    """Inherited CT contrastive model with selectable training or suggestion stem."""

    def __init__(
        self,
        input_dim: int,
        *,
        stem: str,
        d_model: int,
        nhead: int,
        dim_ff: int,
        blocks: int,
        dropout: float,
        use_first_fitness: bool,
    ) -> None:
        super().__init__()
        self.use_first_fitness = use_first_fitness
        self.stem_name = stem
        if stem == "linear":
            self.stem = nn.Linear(input_dim, d_model)
            self.groups = nn.ModuleList(
                [
                    nn.Sequential(
                        TransformerBlock1D(d_model, nhead, dim_ff, dropout),
                        TransformerBlock1D(d_model, nhead, dim_ff, dropout),
                    )
                    for _ in range(3)
                ]
            )
            self.transformers = None
        elif stem == "conv":
            self.stem = ConvStem1D(input_dim, (128, 256, d_model))
            self.groups = None
            self.transformers = nn.Sequential(
                *[TransformerBlock1D(d_model, nhead, dim_ff, dropout) for _ in range(blocks)]
            )
        else:
            raise ValueError("CT stem must be 'linear' or 'conv'")
        self.position = nn.Embedding(101, d_model)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(d_model + int(use_first_fitness), 1)

    def forward(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        first_fitness: torch.Tensor | None = None,
    ) -> torch.Tensor:
        features = self.stem(second - first)
        positions = torch.arange(features.shape[1], device=features.device).unsqueeze(0)
        features = features + self.position(positions)
        if self.groups is not None:
            for group in self.groups:
                features = group(features)
                features = F.avg_pool1d(
                    features.transpose(1, 2), kernel_size=2, stride=2
                ).transpose(1, 2)
        else:
            features = self.transformers(features)
        pooled = self.pool(features.transpose(1, 2)).squeeze(-1)
        if self.use_first_fitness:
            if first_fitness is None:
                raise ValueError("first_fitness is required by this CT configuration")
            pooled = torch.cat([pooled, first_fitness.reshape(-1, 1)], dim=1)
        return self.head(pooled).squeeze(-1)
