"""Coordinate transforms for targets and sensor mounting augmentation."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from .imu import perturb_tilt


TARGET_TRANSFORM = {
    "name": "pelvis_thigh_yaw",
    "version": 2,
    "up_axis": "z",
    "forward_axis": "x",
    "left_axis": "y",
    "heading_segments": ["LThigh", "RThigh"],
    "per_frame": True,
    "orientation": "segment-to-mocap rotations left-multiplied by the same yaw normalization",
}


def normalize_pose_yaw(pose: np.ndarray, segment_names: Sequence[str], *, return_transform=False):
    """Center on Pelvis and remove each frame's heading inferred from thigh origins.

    Mocap must be Z-up. The horizontal RThigh -> LThigh vector defines +Y;
    +X = +Y cross +Z. This transforms labels only, never IMU inputs.
    """
    names = list(segment_names)
    missing = {"Pelvis", "LThigh", "RThigh"} - set(names)
    if missing:
        raise ValueError(f"Yaw normalization requires segments {sorted(missing)}.")
    if pose.ndim != 3 or pose.shape[1:] != (len(names), 3):
        raise ValueError("pose must have shape [T, len(segment_names), 3].")
    if pose.dtype.kind != "f" or not np.isfinite(pose).all():
        raise ValueError("pose must contain finite floating-point coordinates.")
    centered = pose - pose[:, names.index("Pelvis"), None, :]
    left_xy = centered[:, names.index("LThigh"), :2] - centered[:, names.index("RThigh"), :2]
    length = np.linalg.norm(left_xy, axis=-1)
    invalid = np.flatnonzero(length < 1e-5)
    if invalid.size:
        raise ValueError(
            f"Cannot determine yaw at frame {int(invalid[0])}: horizontal LThigh/RThigh "
            "separation is below 1e-5 m. Check segment positions and the Z-up convention."
        )
    left_xy = left_xy / length[:, None]
    lx, ly = left_xy[:, 0, None], left_xy[:, 1, None]
    result = np.empty_like(centered)
    result[..., 0] = ly * centered[..., 0] - lx * centered[..., 1]
    result[..., 1] = lx * centered[..., 0] + ly * centered[..., 1]
    result[..., 2] = centered[..., 2]
    if return_transform:
        transform = np.zeros((len(pose), 3, 3), dtype=pose.dtype)
        transform[:, 0, 0], transform[:, 0, 1] = ly[:, 0], -lx[:, 0]
        transform[:, 1, 0], transform[:, 1, 1] = lx[:, 0], ly[:, 0]
        transform[:, 2, 2] = 1
        return result, transform
    return result


def sample_mounting_rotations(rng: np.random.Generator, max_degrees: float,
                             count: int = 4) -> np.ndarray:
    """Uniform axes on S² and uniform angles in [0, max_degrees], in degrees.

    The bound applies to the rotation angle, not to individual Euler angles.
    This is angle-uniform sampling, not Haar-uniform sampling of an SO(3) ball.
    """
    if not np.isfinite(max_degrees) or not 0 <= max_degrees <= 180:
        raise ValueError("rotation_max_degrees must be in [0, 180].")
    if max_degrees == 0:
        return np.broadcast_to(np.eye(3), (count, 3, 3)).copy()
    # Uniform sphere sampling without a near-zero Gaussian normalization case.
    z = rng.uniform(-1.0, 1.0, count)
    azimuth = rng.uniform(0.0, 2.0 * np.pi, count)
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    axes = np.stack((radius * np.cos(azimuth), radius * np.sin(azimuth), z), axis=-1)
    angles = np.deg2rad(rng.uniform(0.0, max_degrees, count))
    skew = np.zeros((count, 3, 3))
    skew[:, 0, 1], skew[:, 0, 2] = -axes[:, 2], axes[:, 1]
    skew[:, 1, 0], skew[:, 1, 2] = axes[:, 2], -axes[:, 0]
    skew[:, 2, 0], skew[:, 2, 1] = -axes[:, 1], axes[:, 0]
    return (np.eye(3) + np.sin(angles)[:, None, None] * skew
            + (1.0 - np.cos(angles))[:, None, None] * (skew @ skew))


def randomize_imu_rotations(features: np.ndarray, max_degrees: float,
                            rng: np.random.Generator) -> np.ndarray:
    """Apply independent, temporally constant mounting offsets to one IMU window.

    R maps sensor coordinates into the IMU reference frame: R_new = R @ Q.
    Current inputs: local acceleration and gyro both become Q.T @ vector;
    selected roll/pitch become the tilt of R @ Q, with no discarded-yaw use.
    Legacy helper inputs: reference acceleration in the first 12 stays unchanged.
    A consistent local acceleration would be Q.T @ a_local, so R_new @ a_new
    equals R @ a_local. Sensor-frame gyro also becomes Q.T @ gyro.
    Supports legacy [acc12, ori36] and current [acc12, gyro12, ori36].
    The original feature array is never modified.
    """
    if features.ndim != 2 or features.shape[1] not in (24, 32, 48, 60):
        raise ValueError("IMU features must have shape [T,24] or [T,32] (legacy helpers: 48/60).")
    offsets = sample_mounting_rotations(rng, max_degrees).astype(features.dtype)
    if features.shape[1] in (24, 32):
        block = features.reshape(-1, 4, features.shape[1] // 4)
        result = block.copy()
        result[..., :3] = np.einsum('sji,tsj->tsi', offsets, block[..., :3])
        result[..., 3:6] = np.einsum('sji,tsj->tsi', offsets, block[..., 3:6])
        if features.shape[1] == 32:
            result[..., 6:8] = perturb_tilt(block, offsets)
        return result.reshape(features.shape)
    result = features.copy()
    orientations = features[:, -36:].reshape(-1, 4, 3, 3)
    # Explicit contraction avoids float32 batched-matmul errors in some BLAS builds.
    result[:, -36:] = np.einsum('tsij,sjk->tsik', orientations, offsets).reshape(-1, 36)
    if features.shape[1] == 60:
        result[:, 12:24] = np.einsum('sji,tsj->tsi', offsets,
                                     features[:, 12:24].reshape(-1, 4, 3)).reshape(-1, 12)
    return result
