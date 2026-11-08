"""Trunk target contract and frame-wise errors in physical units."""

import numpy as np


TRUNK_DEFINITION = {
    "segment": "Trunk", "height": "mocap_world_z", "ground_height_m": 0.0,
    "velocity": "R_trunk_to_world.T @ d(world_trunk_position)/dt",
    "components": ["height_m", "vx_mps", "vy_mps", "vz_mps"],
    "derivative": "whole-bag central differences; one-sided at valid-run boundaries",
}


class TrunkMetrics:
    def __init__(self):
        self.absolute = np.zeros(4)
        self.squared = np.zeros(4)
        self.count = np.zeros(4, dtype=np.int64)

    def update(self, prediction, target, valid):
        residual = np.where(valid, np.asarray(prediction) - target, 0.0).astype(np.float64)
        self.absolute += np.abs(residual).reshape(-1, 4).sum(axis=0)
        self.squared += np.square(residual).reshape(-1, 4).sum(axis=0)
        self.count += valid.reshape(-1, 4).sum(axis=0)

    def compute(self):
        result = {}
        for i, name in enumerate(("height_m", "vx_mps", "vy_mps", "vz_mps")):
            result[f"trunk_{name}_mae"] = float(self.absolute[i] / self.count[i]) if self.count[i] else None
            result[f"trunk_{name}_rmse"] = float(np.sqrt(self.squared[i] / self.count[i])) if self.count[i] else None
        count = self.count[1:].sum()
        result["trunk_velocity_mps_mae"] = float(self.absolute[1:].sum() / count) if count else None
        result["trunk_height_frames"] = int(self.count[0])
        result["trunk_velocity_frames"] = int(self.count[1])
        return result
