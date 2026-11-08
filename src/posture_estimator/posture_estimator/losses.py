"""Position/rotation supervision, optional temporal velocity, and auxiliary tasks."""

import math

import torch
from torch import nn
from torch.nn import functional as F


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


class MultiTaskLoss(PoseLoss):
    """Pose on all windows; auxiliary means use only their labelled subset.

    Energy residuals are divided by 100 before MSE. An absent task never enters
    the autograd graph, keeping that head's gradients None (also with AdamW).
    """

    def __init__(self, root_index, sample_rate_hz, velocity_weight=0.0, *,
                 pose_weight=1.0, balance_weight=0.01, energy_weight=0.1, orientation_weight=0.01,
                 trunk_weight=0.01):
        super().__init__(root_index, sample_rate_hz, velocity_weight)
        for name, value in (("pose_weight", pose_weight), ("balance_weight", balance_weight),
                            ("energy_weight", energy_weight), ("orientation_weight", orientation_weight),
                            ("trunk_weight", trunk_weight)):
            if not math.isfinite(value) or value < 0 or (name == "pose_weight" and value == 0):
                raise ValueError(f"Invalid {name}")
            setattr(self, name, value)

    def forward(self, outputs, target, balance_target, energy_target, energy_mask, *,
                orientation_target=None, orientation_valid=None,
                trunk_target=None, trunk_valid=None):
        losses = super().forward(outputs["pose"], target)
        orientation = losses["total"].new_zeros(())
        if "orientation" in outputs:
            predicted = outputs["orientation"]
            if (orientation_target is None or orientation_valid is None
                    or predicted.shape != (*target.shape[:-1], 3, 3)
                    or orientation_target.shape != predicted.shape
                    or orientation_valid.shape != target.shape[:-1]
                    or orientation_valid.dtype != torch.bool):
                raise ValueError("Orientation supervision needs [B,T,J,3,3] rotations and [B,T,J] boolean mask")
            if orientation_valid.any().item():
                # Chordal SO(3) loss avoids acos gradients at zero/pi and q/-q ambiguity.
                orientation = (predicted[orientation_valid] - orientation_target[orientation_valid]).square().mean()
        pose_loss = losses["total"] + self.orientation_weight * orientation
        batch_size = target.shape[0]
        if (outputs["balance_logits"].shape != (batch_size, 3) or outputs["energy"].shape != (batch_size,)
                or any(value.shape != (batch_size,) for value in (balance_target, energy_target, energy_mask))):
            raise ValueError("Auxiliary outputs/targets must contain one prediction/label per window")
        if balance_target.dtype != torch.long or energy_mask.dtype != torch.bool:
            raise ValueError("Balance targets must be int64 and energy_mask must be bool")
        if ((balance_target < -1) | (balance_target > 2)).any().item():
            raise ValueError("Balance labels must be -1 (missing), 0, 1 or 2")
        balance_mask = balance_target >= 0
        balance = losses["total"].new_zeros(())
        energy = losses["total"].new_zeros(())
        if balance_mask.any().item():
            balance = F.cross_entropy(outputs["balance_logits"][balance_mask], balance_target[balance_mask])
        if energy_mask.any().item():
            energy = ((outputs["energy"][energy_mask] - energy_target[energy_mask]) / 100.0).square().mean()
        total = self.pose_weight * pose_loss
        if self.balance_weight and balance_mask.any().item():
            total = total + self.balance_weight * balance
        if self.energy_weight and energy_mask.any().item():
            total = total + self.energy_weight * energy
        trunk_height, trunk_velocity = losses["total"].new_zeros(()), losses["total"].new_zeros(())
        if "trunk_motion" in outputs:
            predicted = outputs["trunk_motion"]
            if (trunk_target is None or trunk_valid is None or predicted.shape != (*target.shape[:2], 4)
                    or trunk_target.shape != predicted.shape or trunk_valid.shape != predicted.shape
                    or trunk_valid.dtype != torch.bool):
                raise ValueError("Trunk supervision needs [B,T,4] targets and boolean validity masks")
            heights, velocities = trunk_valid[..., 0], trunk_valid[..., 1:]
            if heights.any().item():
                trunk_height = (predicted[..., 0][heights] - trunk_target[..., 0][heights]).square().mean()
                if self.trunk_weight:
                    total = total + self.trunk_weight * trunk_height
            if velocities.any().item():
                trunk_velocity = (predicted[..., 1:][velocities] - trunk_target[..., 1:][velocities]).square().mean()
                if self.trunk_weight:
                    total = total + self.trunk_weight * trunk_velocity
        return {**losses, "pose": pose_loss, "orientation": orientation,
                "trunk_height": trunk_height, "trunk_velocity": trunk_velocity,
                "trunk": trunk_height + trunk_velocity,
                "balance": balance, "energy": energy, "total": total}
