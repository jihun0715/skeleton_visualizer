"""Gaussian offsets for one NPZ window, without changing the stored dataset.

Each point/IMU gets its own offset, constant over the window and resampled
for the next training epoch. Rotation vectors are Gaussian in so(3); their
exponential maps are proper SO(3) matrices, not elementwise matrix noise.
"""

from dataclasses import asdict, dataclass, fields
import math

import numpy as np
from .imu import perturb_tilt


@dataclass(frozen=True)
class NoiseConfig:
    mocap_noise: bool = False
    imu_noise: bool = False
    mocap_noise_std_mm: float = 1.0
    imu_lin_noise_std_mps2: float = 0.01
    imu_rot_noise_std_degrees: float = 0.1

    def __post_init__(self):
        for key in ("mocap_noise", "imu_noise"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be true or false")
        for key in ("mocap_noise_std_mm", "imu_lin_noise_std_mps2", "imu_rot_noise_std_degrees"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be a finite nonnegative number")

    @classmethod
    def from_settings(cls, settings):
        """Missing fields keep old checkpoints/configs noise-free."""
        return cls(**{field.name: settings[field.name] for field in fields(cls)
                      if field.name in settings})

    def metadata(self, seed):
        return {**asdict(self), "seed": seed if self.mocap_noise or self.imu_noise else None,
                "scope": "per-window constant offsets",
                "rotation_model": "local right-multiplicative orientation error; no orientation noise in none mode"}


def gaussian_so3(rng: np.random.Generator, std_degrees: float, count: int = 4) -> np.ndarray:
    """Exp([w]x), where each component of w is N(0, radians(std_degrees)^2).

    std_degrees is a per-component standard deviation, not an angle bound.
    Gaussian tails are not clipped. Sinc coefficients avoid division by zero.
    """
    if not math.isfinite(std_degrees) or std_degrees < 0:
        raise ValueError("imu_rot_noise_std_degrees must be finite and nonnegative")
    vectors = rng.normal(0.0, np.deg2rad(std_degrees), size=(count, 3))
    theta = np.linalg.norm(vectors, axis=-1)
    skew = np.zeros((count, 3, 3), dtype=np.float64)
    skew[:, 0, 1], skew[:, 0, 2] = -vectors[:, 2], vectors[:, 1]
    skew[:, 1, 0], skew[:, 1, 2] = vectors[:, 2], -vectors[:, 0]
    skew[:, 2, 0], skew[:, 2, 1] = -vectors[:, 1], vectors[:, 0]
    a = np.sinc(theta / np.pi)
    b = 0.5 * np.sinc(theta / (2.0 * np.pi)) ** 2
    return np.eye(3) + a[:, None, None] * skew + b[:, None, None] * (skew @ skew)


def apply_window_noise(features: np.ndarray, pose: np.ndarray, config: NoiseConfig, *,
                       root_index: int, acc_divisor: float, gravity_vector=None,
                       seed: int = 0, sample_index: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return noisy selected [T,24/32] features and [T,J,3] targets.

    Pose noise is added AFTER yaw normalization; Pelvis stays at zero. The
    offset is independent per segment/XYZ, so temporal velocities are preserved.

    Current inputs: local acceleration noise is independent of orientation;
    orientation error uses R' = R @ Q and affects selected tilt only.
    For legacy helper inputs, R' = Q @ R. Because input acceleration
    was constructed as a = R @ a_sensor + g, apply a' = Q @ (a - g) + g.
    Independent acceleration noise is then added in the resulting reference
    frame, in m/s^2 before reapplying the dataset's feature_acc_divisor.
    Unlike transforms.py's right-multiplied mounting offsets, this models an
    erroneous orientation estimate with the sensor measurement held fixed.
    """
    if features.ndim != 2 or features.shape[1] not in (24, 32, 48, 60):
        raise ValueError("IMU features must have shape [T,24] or [T,32] (legacy helpers: 48/60)")
    if pose.ndim != 3 or pose.shape[0] != features.shape[0] or pose.shape[-1] != 3:
        raise ValueError("Pose must have shape [T,J,3] with matching T")
    if not 0 <= root_index < pose.shape[1]:
        raise ValueError("Invalid root_index")
    if not math.isfinite(acc_divisor) or acc_divisor <= 0:
        raise ValueError("acc_divisor must be finite and positive")
    if (features.dtype.kind != "f" or pose.dtype.kind != "f"
            or not np.isfinite(features).all() or not np.isfinite(pose).all()):
        raise ValueError("Features and pose must contain finite floating-point values")
    gravity = np.zeros(3) if gravity_vector is None else np.asarray(gravity_vector, dtype=np.float64)
    if gravity.shape != (3,) or not np.isfinite(gravity).all():
        raise ValueError("gravity_vector must be null or a finite 3-vector")
    for key, value in (("seed", seed), ("sample_index", sample_index)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    # Independent RNG streams keep IMU noise unchanged when toggling mocap
    # noise, and rotation noise unchanged when changing acceleration noise.
    def rng(component):
        return np.random.default_rng([seed, sample_index, component, 0x4E4F4953])

    noisy_features, noisy_pose = features.copy(), pose.copy()
    if config.mocap_noise and config.mocap_noise_std_mm > 0:
        offset = rng(0).normal(0.0, config.mocap_noise_std_mm / 1000.0, size=pose.shape[1:])
        offset[root_index] = 0.0
        noisy_pose += offset.astype(pose.dtype)[None]

    if config.imu_noise:
        if features.shape[1] in (24, 32):
            block = noisy_features.reshape(-1, 4, features.shape[1] // 4)
            if features.shape[1] == 32 and config.imu_rot_noise_std_degrees > 0:
                rotation = gaussian_so3(rng(1), config.imu_rot_noise_std_degrees)
                block[..., 6:8] = perturb_tilt(block, rotation)
            if config.imu_lin_noise_std_mps2 > 0:
                offset = rng(2).normal(0.0, config.imu_lin_noise_std_mps2, size=(4, 3))
                block[..., :3] += (offset / acc_divisor).astype(features.dtype)[None]
            return noisy_features, noisy_pose
        if config.imu_rot_noise_std_degrees > 0:
            rotation = gaussian_so3(rng(1), config.imu_rot_noise_std_degrees)
            orientations = features[:, -36:].reshape(-1, 4, 3, 3)
            noisy_features[:, -36:] = np.einsum('sij,tsjk->tsik', rotation, orientations).reshape(-1, 36)
            # Sensor-frame gyro is unchanged by a reference-frame orientation error.
            acceleration = features[:, :12].reshape(-1, 4, 3).astype(np.float64) * acc_divisor
            acceleration = np.einsum('sij,tsj->tsi', rotation, acceleration - gravity) + gravity
            noisy_features[:, :12] = (acceleration / acc_divisor).reshape(-1, 12)
        if config.imu_lin_noise_std_mps2 > 0:
            offset = rng(2).normal(0.0, config.imu_lin_noise_std_mps2, size=(4, 3))
            noisy_features[:, :12] += (offset.reshape(1, 12) / acc_divisor).astype(features.dtype)
    return noisy_features, noisy_pose


def apply_energy_label_noise(targets, mask, indices, *, std=10.0, seed=0):
    """One independent Gaussian offset per labelled window, in 0–100 points.

    Do not clip noisy targets: clipping would bias targets near 0/100 inward.
    The inference output remains bounded by the model's sigmoid. Call only for
    training; validation/test and metrics always retain the original labels.
    """
    targets, mask, indices = np.asarray(targets), np.asarray(mask), np.asarray(indices)
    if targets.ndim != 1 or mask.shape != targets.shape or indices.shape != targets.shape:
        raise ValueError("Energy targets, mask and indices must be matching 1D arrays")
    if mask.dtype != np.bool_ or targets.dtype.kind != "f" or indices.dtype.kind not in "iu":
        raise ValueError("Energy noise expects floating targets, boolean mask and integer indices")
    if not math.isfinite(std) or std < 0 or type(seed) is not int or seed < 0 or np.any(indices < 0):
        raise ValueError("Energy noise std/seed/indices must be finite and nonnegative")
    if not np.isfinite(targets[mask]).all() or np.any((targets[mask] < 0) | (targets[mask] > 100)):
        raise ValueError("Clean energy labels must be finite values in [0, 100]")
    noisy = targets.copy()
    if std:
        for row in np.flatnonzero(mask):
            rng = np.random.default_rng([seed, int(indices[row]), 0x454E4552])
            noisy[row] += rng.normal(0.0, std)
    return noisy
