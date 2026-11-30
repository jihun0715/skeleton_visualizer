"""Feature preparation and clean, contiguous training windows on the trial clock."""

import numpy as np
from scipy.spatial.transform import Rotation

from .alignment import MODEL_MAX_GAP_NS, align_stream, aligned_mocap
from .schema import ALIGNED, MISSING, OBSERVED, SCHEMA, heading_matrix, metadata


ACC_DIVISOR = 30.0
CHANNELS = {'none': 6, 'no_yaw': 8}


def contract(data):
    names = list(map(str, data['imu_names']))
    segments = list(map(str, data['segment_names']))
    meta = metadata(data)
    if meta.get('schema') != SCHEMA:
        raise ValueError(f'Expected trial schema {SCHEMA}')
    topics = list(meta['imu_topics'])
    if len(names) != 9 or len(set(names)) != 9 or len(topics) != 9 or len(set(topics)) != 9:
        raise ValueError('Expected nine distinct IMU names and their nine ordered topics')
    if len(segments) != len(set(segments)) or not {'Pelvis', 'Trunk', 'LThigh', 'RThigh'} <= set(segments):
        raise ValueError('segment_names must be unique and include Pelvis, Trunk, LThigh and RThigh')
    rate = float(data['sample_rate_hz'])
    stamps = np.asarray(data['time_ns'])
    if not np.isfinite(rate) or rate <= 0 or stamps.ndim != 1 or stamps.dtype != np.int64:
        raise ValueError('Expected a positive sample rate and an int64 timeline')
    delta = np.diff(stamps)
    if np.any(delta <= 0) or np.any(np.abs(delta - 1e9 / rate) > 1.01):
        raise ValueError('Trial timeline must be continuous at its declared sample rate')
    return {'imu_names': names, 'imu_topics': topics, 'segment_names': segments, 'sample_rate_hz': rate}


def _vectors(data, key, mask_key, raw_channel, width):
    grid = data['time_ns']
    shape = (len(grid), 9)
    if 'raw_imu_time_0' in data:
        values = np.empty((*shape, width), dtype=np.float64)
        valid = np.empty(shape, dtype=bool)
        for j in range(9):
            values[:, j], source = align_stream(
                data[f'raw_imu_time_{j}'], data[f'raw_imu_{raw_channel}_{j}'], grid,
                quaternion=raw_channel == 'quat', max_gap_ns=MODEL_MAX_GAP_NS)
            valid[:, j] = source != MISSING
        return values, valid
    # Input-only callers may supply already aligned tensors instead of raw packets.
    values = np.asarray(data[key], dtype=np.float64)
    valid = np.asarray(data[mask_key])
    if values.shape != (*shape, width) or valid.shape != shape or valid.dtype != np.bool_:
        raise ValueError(f'Invalid shape or mask for {key}')
    return values, valid & np.isfinite(values).all(axis=-1)


def _tilt(up_in_sensor):
    # The third row of R_sensor_to_world is invariant to a global yaw.
    x, y, z = np.moveaxis(up_in_sensor, -1, 0)
    horizontal = np.hypot(y, z)
    roll = np.where(horizontal > 1e-7, np.arctan2(y, z), 0.)
    return np.stack((roll, np.arctan2(-x, horizontal)), axis=-1)


def features(data, mode):
    """Read only selected sensor quantities. In none mode no IMU quaternion is read."""
    if mode not in CHANNELS:
        raise ValueError("mode must be 'none' or 'no_yaw'")
    acc, acc_ok = _vectors(data, 'acc_sensor', 'acc_valid', 'acc', 3)
    gyro, gyro_ok = _vectors(data, 'gyro', 'gyro_valid', 'gyro', 3)
    blocks = [acc / ACC_DIVISOR, gyro]
    ok = acc_ok & gyro_ok
    if mode == 'no_yaw':
        quat, usable = _vectors(data, 'imu_quat', 'imu_orientation_valid', 'quat', 4)
        usable &= np.linalg.norm(quat, axis=-1) > 1e-8
        tilt = np.full((*usable.shape, 2), np.nan)
        if usable.any():
            tilt[usable] = _tilt(Rotation.from_quat(quat[usable]).as_matrix()[:, 2, :])
        blocks.append(tilt)
        ok &= usable
    x = np.concatenate(blocks, axis=-1).reshape(len(acc), 9 * CHANNELS[mode]).astype(np.float32)
    return x, ok.all(axis=1) & np.isfinite(x).all(axis=1)


def augmented(x, rng, mount_degrees, acc_noise, gyro_noise):
    """Apply one fixed mounting change per sensor over the window, then local white noise."""
    blocks = x.copy().reshape(len(x), 9, -1)
    if mount_degrees:
        axes = rng.normal(size=(9, 3))
        angle = rng.uniform(0., np.deg2rad(mount_degrees), size=(9, 1))
        mounting = Rotation.from_rotvec(axes / np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-12)
                                        * angle).as_matrix()
        for channel in (slice(0, 3), slice(3, 6)):
            blocks[..., channel] = np.einsum('tsi,sij->tsj', blocks[..., channel], mounting)
        if blocks.shape[2] == 8:
            roll, pitch = blocks[..., 6], blocks[..., 7]
            up = np.stack((-np.sin(pitch), np.cos(pitch) * np.sin(roll),
                           np.cos(pitch) * np.cos(roll)), axis=-1)
            blocks[..., 6:8] = _tilt(np.einsum('tsi,sij->tsj', up, mounting))
    if acc_noise:
        blocks[..., :3] += rng.normal(0., acc_noise / ACC_DIVISOR, size=blocks[..., :3].shape)
    if gyro_noise:
        blocks[..., 3:6] += rng.normal(0., gyro_noise, size=blocks[..., 3:6].shape)
    return blocks.reshape(x.shape)


def labels(data, segments):
    if 'raw_time_0' in data:
        data = aligned_mocap(data, max_gap_ns=MODEL_MAX_GAP_NS)
    world = np.asarray(data['mocap_pos'], dtype=np.float64)
    quat = np.asarray(data['mocap_quat'], dtype=np.float64)
    pos_source = np.asarray(data['pos_source'])
    rot_source = np.asarray(data['rot_source'])
    shape = (len(data['time_ns']), len(segments))
    if (world.shape != (*shape, 3) or quat.shape != (*shape, 4)
            or pos_source.shape != shape or rot_source.shape != shape):
        raise ValueError('Mocap target shapes disagree with time_ns and segment_names')
    measured = np.isin(pos_source, (OBSERVED, ALIGNED)) & np.isfinite(world).all(axis=-1)
    head = heading_matrix(world[:, segments.index('LThigh')], world[:, segments.index('RThigh')])
    good = measured.all(axis=1) & np.isfinite(head).all(axis=(1, 2))
    offset = world - world[:, segments.index('Pelvis'), None]
    pose = np.einsum('twi,tsw->tsi', head, offset).astype(np.float32)
    good &= np.isfinite(pose).all(axis=(1, 2))
    rot_ok = (np.isin(rot_source, (OBSERVED, ALIGNED)) & np.isfinite(quat).all(axis=-1)
              & (np.linalg.norm(quat, axis=-1) > 1e-8))
    rot_ok &= good[:, None]
    rotation = np.zeros((*shape, 3, 3), dtype=np.float32)
    if rot_ok.any():
        times = np.nonzero(rot_ok)[0]
        rotation[rot_ok] = head[times].transpose(0, 2, 1) @ Rotation.from_quat(quat[rot_ok]).as_matrix()
    trunk = np.asarray(data['trunk_motion'], dtype=np.float32)
    trunk_ok = np.asarray(data['trunk_motion_valid'])
    if trunk.shape != (shape[0], 4) or trunk_ok.shape != trunk.shape or trunk_ok.dtype != np.bool_:
        raise ValueError('Expected trunk targets with a boolean [T,4] mask')
    trunk_ok = trunk_ok & np.isfinite(trunk)
    trunk_ok[:, 0] &= measured[:, segments.index('Trunk')]
    trunk_ok[:, 1:] &= rot_ok[:, segments.index('Trunk'), None]
    return {'pose': pose, 'rotation': rotation, 'rot_ok': rot_ok,
            'trunk': np.where(trunk_ok, trunk, 0.), 'trunk_ok': trunk_ok}, good


def window_starts(valid, width, stride=1):
    """Start indices for windows containing no invalid frame."""
    if width < 2 or stride < 1:
        raise ValueError('window_frames must be >= 2 and stride >= 1')
    if len(valid) < width:
        return np.empty(0, dtype=np.int64)
    invalid_count = np.concatenate(([0], np.cumsum(~valid, dtype=np.int64)))
    clean = invalid_count[width:] == invalid_count[:-width]
    return np.flatnonzero(clean[::stride]) * stride
