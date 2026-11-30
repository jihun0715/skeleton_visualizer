"""Position, rotation and trunk supervision with optional pose velocity loss."""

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


class PoseTrunkLoss(PoseLoss):
    """Supervise position, orientation and trunk motion on labelled frames."""

    def __init__(self, root_index, sample_rate_hz, velocity_weight=0.0, *,
                 pose_weight=1.0, orientation_weight=0.01,
                 trunk_weight=0.01):
        super().__init__(root_index, sample_rate_hz, velocity_weight)
        for name, value in (("pose_weight", pose_weight), ("orientation_weight", orientation_weight),
                            ("trunk_weight", trunk_weight)):
            if not math.isfinite(value) or value < 0 or (name == "pose_weight" and value == 0):
                raise ValueError(f"Invalid {name}")
            setattr(self, name, value)

    def forward(self, outputs, target, *,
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
        total = self.pose_weight * pose_loss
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
                "total": total}
