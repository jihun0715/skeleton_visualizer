"""Paper-inspired temporal encoder, independently implemented with PyTorch.

IMUPoser (Mollyn et al., CHI 2023), Section 4.1, motivates the FC/BiLSTM
encoder. This model regresses segment XYZ and 6D rotations, without SMPL or any
IMUPoser source, weights, rotation refinement, or forward-kinematics module.
"""

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


def rotation_6d_to_matrix(value):
    """Orthonormalize two predicted columns; deterministic fallbacks at degeneracy."""
    first, second = value[..., :3], value[..., 3:]
    norm = first.norm(dim=-1, keepdim=True)
    first = torch.where(norm > 1e-6, first / norm.clamp_min(1e-6),
                        first.new_tensor([1., 0., 0.]))
    # Cross products implement Gram-Schmidt without subtracting nearly equal
    # vectors. Recompute both remaining columns to retain orthogonality in fp32.
    third = torch.linalg.cross(first, second, dim=-1)
    norm = third.norm(dim=-1, keepdim=True)
    basis = F.one_hot(first.abs().argmin(-1), num_classes=3).to(value.dtype)
    fallback = F.normalize(torch.linalg.cross(first, basis, dim=-1), dim=-1, eps=1e-6)
    third = torch.where(norm > 1e-6, third / norm.clamp_min(1e-6), fallback)
    second = F.normalize(torch.linalg.cross(third, first, dim=-1), dim=-1, eps=1e-6)
    third = F.normalize(torch.linalg.cross(first, second, dim=-1), dim=-1, eps=1e-6)
    return torch.stack((first, second, third), dim=-1)


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int = 24
    num_segments: int = 15
    root_index: int = 0
    embedding_size: int = 512
    hidden_size: int = 512
    num_layers: int = 2
    dropout: float = 0.2

    def __post_init__(self):
        for key in ("input_dim", "num_segments", "embedding_size", "hidden_size", "num_layers"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.num_segments < 2 or not 0 <= self.root_index < self.num_segments:
            raise ValueError("At least two segments and a valid root_index are required")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self):
        return asdict(self)


class TemporalBackbone(nn.Module):
    """Returns one feature per frame; bidirectional, so uses the full window."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Linear(config.input_dim, config.embedding_size),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )
        self.temporal_encoder = nn.LSTM(
            input_size=config.embedding_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )
        self.output_dim = 2 * config.hidden_size

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features, _ = self.temporal_encoder(self.input_projection(inputs))
        return features


class PoseEstimator(nn.Module):
    """Frame-wise pose/trunk motion and window-level balance/energy heads."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.backbone = TemporalBackbone(config)
        self.position_dim = (config.num_segments - 1) * 3
        self.pose_head = nn.Linear(self.backbone.output_dim, self.position_dim + config.num_segments * 6)
        with torch.no_grad():
            self.pose_head.bias[self.position_dim:].copy_(
                self.pose_head.bias.new_tensor([1., 0., 0., 0., 1., 0.]).repeat(config.num_segments))
        self.balance_head = nn.Linear(self.backbone.output_dim, 3)
        self.energy_head = nn.Linear(self.backbone.output_dim, 1)
        self.trunk_head = nn.Linear(self.backbone.output_dim, 4)
        self.register_buffer(
            "nonroot_indices",
            torch.tensor([i for i in range(config.num_segments) if i != config.root_index]),
        )

    def forward_features(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3 or inputs.shape[-1] != self.config.input_dim:
            raise ValueError(f"Expected [batch,time,{self.config.input_dim}], got {tuple(inputs.shape)}")
        return self.backbone(inputs)

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.forward_features(inputs)
        pose_output = self.pose_head(features)
        nonroot = pose_output[..., :self.position_dim].reshape(*inputs.shape[:2], -1, 3)
        rotation_6d = pose_output[..., self.position_dim:].reshape(*inputs.shape[:2], self.config.num_segments, 6)
        pose = nonroot.new_zeros((*inputs.shape[:2], self.config.num_segments, 3))
        pooled = features.mean(dim=1)
        return {
            "pose": pose.index_copy(2, self.nonroot_indices, nonroot),
            "orientation": rotation_6d_to_matrix(rotation_6d),
            "trunk_motion": self.trunk_head(features),
            "balance_logits": self.balance_head(pooled),
            "energy": 100.0 * torch.sigmoid(self.energy_head(pooled).squeeze(-1)),
        }
