"""Streaming window-frame metrics; root is excluded from aggregate accuracy."""

import numpy as np
import torch


class PoseMetrics:
    def __init__(self, segment_names: list[str], root_index: int):
        self.names = list(segment_names)
        self.root_index = root_index
        self.distance_sum = np.zeros(len(self.names), dtype=np.float64)
        self.square_sum = np.zeros(len(self.names), dtype=np.float64)
        self.frames = 0
        self.windows = 0

    def update(self, prediction: torch.Tensor, target: torch.Tensor):
        error = (prediction.detach() - target.detach()).cpu().double()
        self.distance_sum += error.norm(dim=-1).sum(dim=(0, 1)).cpu().numpy()
        self.square_sum += error.square().sum(dim=(0, 1, 3)).cpu().numpy()
        self.frames += error.shape[0] * error.shape[1]
        self.windows += error.shape[0]

    def compute(self) -> dict:
        if not self.frames:
            raise ValueError("No frames were evaluated")
        indices = [i for i in range(len(self.names)) if i != self.root_index]
        lower = [i for i, name in enumerate(self.names) if name in (
            "LThigh", "RThigh", "LShank", "RShank", "LFoot", "RFoot"
        ) and i != self.root_index]
        return {
            "mpjpe_mm": float(self.distance_sum[indices].sum() / (self.frames * len(indices)) * 1000),
            "coordinate_rmse_mm": float(np.sqrt(
                self.square_sum[indices].sum() / (self.frames * len(indices) * 3)
            ) * 1000),
            "lower_body_mpjpe_mm": (
                float(self.distance_sum[lower].sum() / (self.frames * len(lower)) * 1000)
                if lower else None
            ),
            "per_segment_mm": dict(zip(self.names, (self.distance_sum / self.frames * 1000).tolist())),
            "windows": self.windows,
            "window_frames": self.frames,
            "root_excluded": self.names[self.root_index],
            "aggregation": "window-frame weighted; overlapping timestamps are counted per window",
            "target": "pelvis-relative mocap segment origins, not anatomical joint centers",
        }
