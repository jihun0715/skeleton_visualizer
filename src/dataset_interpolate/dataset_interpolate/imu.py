"""Fixed NPZ column selection; Euler conversions are only for augmentation."""

import numpy as np


INPUT_LAYOUT = "per_imu[ax,ay,az]/acc_divisor,[gx,gy,gz]_rad_s,[roll,pitch,yaw]_rad;9x9"
EULER_CONVENTION = "R_sensor_to_reference=Rz(yaw)@Ry(pitch)@Rx(roll);xyzw"
INPUT_COLUMNS = {
    "no_yaw": np.array([9 * sensor + component for sensor in range(9) for component in range(8)]),
    "none": np.array([9 * sensor + component for sensor in range(9) for component in range(6)]),
}


def input_columns(mode):
    if mode not in INPUT_COLUMNS:
        raise ValueError("imu_orientation must be 'no_yaw' or 'none'")
    return INPUT_COLUMNS[mode]


def matrix_to_rpy(rotation):
    """R=Rz(yaw) Ry(pitch) Rx(roll); matches dataset_forming schema 3."""
    r = np.asarray(rotation)
    cosine = np.hypot(r[..., 0, 0], r[..., 1, 0])
    singular = cosine < 1e-7
    return np.stack((
        np.where(singular, 0.0, np.arctan2(r[..., 2, 1], r[..., 2, 2])),
        np.arctan2(-r[..., 2, 0], cosine),
        np.where(singular, np.arctan2(-r[..., 0, 1], r[..., 1, 1]),
                 np.arctan2(r[..., 1, 0], r[..., 0, 0])),
    ), axis=-1)


def rpy_matrix(rpy):
    roll, pitch, yaw = np.moveaxis(np.asarray(rpy), -1, 0)
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.stack((cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr,
                     sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr,
                     -sp, cp*sr, cp*cr), axis=-1).reshape((*np.shape(roll), 3, 3))


def perturb_tilt(features, offsets):
    """Apply R @ Q to selected roll/pitch, without consulting discarded yaw.

    For R=Rz(yaw)Ry(pitch)Rx(roll), the tilt of R@Q is independent of yaw.
    Hence yaw=0 is a representative for this augmentation, not an extra input.
    """
    rpy = np.zeros((*features.shape[:-1], 3), dtype=features.dtype)
    rpy[..., :2] = features[..., 6:8]
    rotation = np.einsum('tsij,sjk->tsik', rpy_matrix(rpy), offsets)
    return matrix_to_rpy(rotation)[..., :2]
