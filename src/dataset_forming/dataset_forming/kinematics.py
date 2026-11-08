"""Precompute Euler inputs and world/body trunk targets before window slicing."""

import numpy as np


INPUT_LAYOUT = "per_imu[ax,ay,az]/acc_divisor,[gx,gy,gz]_rad_s,[roll,pitch,yaw]_rad;4x9"
EULER_CONVENTION = "R_sensor_to_reference=Rz(yaw)@Ry(pitch)@Rx(roll);xyzw"
TRUNK_DEFINITION = {
    "segment": "Trunk", "height": "mocap_world_z", "ground_height_m": 0.0,
    "velocity": "R_trunk_to_world.T @ d(world_trunk_position)/dt",
    "components": ["height_m", "vx_mps", "vy_mps", "vz_mps"],
    "derivative": "whole-bag central differences; one-sided at valid-run boundaries",
}


def matrix_to_rpy(rotation):
    """ZYX Euler radians; a quaternion z component is NOT a yaw angle.

    The caller supplies sensor-to-reference rotations. Heading removal assumes
    that reference Z is vertical; the ROS message alone does not establish it.
    At exact gimbal lock roll is set to zero; yaw absorbs the coupled rotation.
    """
    r = np.asarray(rotation)
    cosine = np.hypot(r[..., 0, 0], r[..., 1, 0])
    singular = cosine < 1e-7
    roll = np.where(singular, 0.0, np.arctan2(r[..., 2, 1], r[..., 2, 2]))
    pitch = np.arctan2(-r[..., 2, 0], cosine)
    yaw = np.where(singular, np.arctan2(-r[..., 0, 1], r[..., 1, 1]),
                   np.arctan2(r[..., 1, 0], r[..., 0, 0]))
    return np.stack((roll, pitch, yaw), axis=-1)


def trunk_targets(position, rotations, position_valid, rotation_valid, time_ns):
    """Return [T,4] targets/masks. Never differentiate across missing positions.

    Height remains usable when rotation is missing. Derivatives are calculated
    here, once per complete bag, so overlapping windows have identical GT.
    """
    target = np.zeros((len(position), 4), dtype=np.float64)
    valid = np.zeros(target.shape, dtype=bool)
    height_valid = position_valid & np.isfinite(position).all(axis=-1)
    target[height_valid, 0] = position[height_valid, 2]
    valid[:, 0] = height_valid
    world_velocity = np.zeros_like(position, dtype=np.float64)
    velocity_valid = np.zeros(len(position), dtype=bool)
    edges = np.flatnonzero(np.diff(np.r_[False, height_valid, False].astype(np.int8)))
    for lo, hi in edges.reshape(-1, 2):
        if hi - lo < 2:
            continue
        seconds = (time_ns[lo:hi] - time_ns[lo]).astype(np.float64) / 1e9
        world_velocity[lo:hi] = np.gradient(position[lo:hi], seconds, axis=0)
        velocity_valid[lo:hi] = True
    velocity_valid &= rotation_valid
    target[velocity_valid, 1:] = np.einsum(
        'tji,tj->ti', rotations[velocity_valid], world_velocity[velocity_valid])
    valid[:, 1:] = velocity_valid[:, None]
    return target, valid
