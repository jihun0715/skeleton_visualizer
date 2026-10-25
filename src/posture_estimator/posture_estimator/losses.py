"""Position regression and optional supervised temporal-velocity loss."""

import math

import torch
from torch import nn


class PoseLoss(nn.Module):
    """MSE in m² plus velocity_weight * velocity MSE in (m/s)².

The deterministic zero pelvis is excluded. Velocity compares prediction to
GT velocity; it does not penalize genuine fast motion as a zero-velocity prior.
"""

    def __init__(self, root_index: int, sample_rate_hz: float, velocity_weight: float = 0.0):
        super().__init__()
        if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be finite and positive")
        if not math.isfinite(velocity_weight) or velocity_weight < 0:
            raise ValueError("velocity_weight must be finite and nonnegative")
        self.root_index = root_index
        self.sample_rate_hz = sample_rate_hz
        self.velocity_weight = velocity_weight

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        if prediction.shape != target.shape or prediction.ndim != 4 or prediction.shape[-1] != 3:
            raise ValueError("Prediction and target must have matching [B,T,J,3] shapes")
        if prediction.shape[2] < 2 or not 0 <= self.root_index < prediction.shape[2]:
            raise ValueError("Invalid root index or segment count")
        keep = torch.arange(prediction.shape[2], device=prediction.device) != self.root_index
        residual = prediction[:, :, keep] - target[:, :, keep]
        position = residual.square().mean()
        velocity = position.new_zeros(())
        if self.velocity_weight:
            if prediction.shape[1] < 2:
                raise ValueError("Velocity loss needs at least two frames")
            velocity = (residual[:, 1:] - residual[:, :-1]).mul(self.sample_rate_hz).square().mean()
        return {
            "total": position + self.velocity_weight * velocity,
            "position": position,
            "velocity": velocity,
        }
