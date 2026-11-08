"""Gap-aware vector interpolation and quaternion SLERP on an integer time grid."""

from dataclasses import dataclass

import numpy as np

from .config import Config
from .reader import Bag
from .kinematics import matrix_to_rpy, trunk_targets


def interpolate(times, values, grid, max_gap_ns, quaternion=False, diagnostics=False):
    """Never extrapolate or interpolate across invalid samples/long gaps."""
    hi = np.searchsorted(times, grid, side='left')
    hi = np.clip(hi, 0, len(times) - 1)
    lo = np.maximum(hi - 1, 0)
    exact = times[hi] == grid
    lo[exact] = hi[exact]
    span = times[hi] - times[lo]
    fraction = np.divide(grid - times[lo], span, out=np.zeros(len(grid)), where=span != 0)
    left, right = values[lo].copy(), values[hi].copy()
    outside = (grid < times[0]) | (grid > times[-1])
    long_gap = span > max_gap_ns
    invalid_values = ~np.isfinite(left).all(axis=1) | ~np.isfinite(right).all(axis=1)
    valid = ~outside & ~long_gap & ~invalid_values
    if quaternion:
        # Inputs are normalized by Stream.arrays; choose the shorter arc, including q/-q.
        dot = np.sum(left * right, axis=1)
        right[dot < 0] *= -1
        dot = np.clip(np.abs(dot), 0, 1)
        theta = np.arccos(dot)
        sine = np.sin(theta)
        out = (1 - fraction[:, None]) * left + fraction[:, None] * right
        curved = valid & (dot < 0.9995)
        f, th, si = fraction[curved], theta[curved], sine[curved]
        out[curved] = (
            (np.sin((1 - f) * th) / si)[:, None] * left[curved]
            + (np.sin(f * th) / si)[:, None] * right[curved]
        )
        length = np.linalg.norm(out, axis=1)
        valid &= np.isfinite(length) & (length > 1e-8)
        out[valid] /= length[valid, None]
    else:
        out = left + fraction[:, None] * (right - left)
    out[~valid] = np.nan
    if diagnostics:
        return out, valid, {
            'invalid_frames': int((~valid).sum()),
            'total_frames': len(grid),
            'outside_range_frames': int(outside.sum()),
            'over_gap_frames': int(long_gap.sum()),
            'invalid_value_frames': int(invalid_values.sum()),
        }
    return out, valid


def quaternion_matrix(quat):
    """xyzw active rotations (sensor to its reference frame)."""
    x, y, z, w = np.moveaxis(quat, -1, 0)
    return np.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w),
        2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w),
        2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y),
    ), axis=-1).reshape(quat.shape[:-1] + (3, 3))


@dataclass
class Aligned:
    group: str
    arrays: dict[str, np.ndarray]
    windows: list[tuple[int, int]]
    report: dict


def find_windows(valid, window_frames, stride_frames):
    """Evaluate every candidate start, including starts after a rejected window, in O(T)."""
    starts = np.arange(0, max(0, len(valid) - window_frames + 1), stride_frames)
    bad_prefix = np.r_[0, np.cumsum(~valid, dtype=np.int64)]
    accepted = (bad_prefix[starts + window_frames] - bad_prefix[starts]) == 0
    windows = [(int(i), int(i + window_frames)) for i in starts[accepted]]
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False].astype(np.int8)))
    run_lengths = edges[1::2] - edges[::2]
    longest = int(run_lengths.max()) if len(run_lengths) else 0
    reason = None
    if not windows:
        if len(valid) < window_frames:
            reason = 'insufficient_overlap'
        elif not valid.any():
            reason = 'no_valid_frames'
        elif longest < window_frames:
            reason = 'valid_runs_too_short'
        else:
            reason = 'stride_missed_valid_runs'
    return windows, {
        'candidate_windows': len(starts), 'saved_windows': len(windows),
        'window_frames': window_frames, 'stride_frames': stride_frames,
        'rejected_window_indices': np.flatnonzero(~accepted).tolist(),
        'longest_valid_run_frames': longest,
        'no_windows_reason': reason,
        'tail_frames_dropped': int(len(valid) - (starts[-1] + window_frames)) if len(starts) else len(valid),
    }


def align_group(bag: Bag, group: str, config: Config) -> Aligned:
    mapping = bag.groups[group]
    missing = set(config.target_segments) - set(mapping)
    if missing:
        raise ValueError(f'필수 segment 누락: {sorted(missing)}')
    imu = [bag.imu[t].arrays(config) for t in config.imu_topics]
    poses = [bag.poses[mapping[s]].arrays(config) for s in config.target_segments]
    pose_frames = {frame for s in config.target_segments for frame in bag.poses[mapping[s]].frames}
    if len(pose_frames) > 1:
        raise ValueError(f'mocap segment 사이에 frame_id가 다릅니다: {sorted(pose_frames)}')
    start = max(int(a[0][0]) for a in imu + poses)
    end = min(int(a[0][-1]) for a in imu + poses)
    if end <= start:
        raise ValueError('4개 IMU와 모든 mocap segment가 겹치는 시간이 없습니다.')
    count = int(np.floor((end - start) * config.sample_rate_hz / 1e9)) + 1
    # Float math uses RELATIVE time to avoid loss of precision at Unix-epoch magnitudes.
    grid = start + np.rint(np.arange(count) * (1e9 / config.sample_rate_hz)).astype(np.int64)
    grid = grid[grid <= end]
    gap = round(config.max_gap_seconds * 1e9)
    input_quality = []
    sensor_acc, sensor_quat, gyro, iv, gv, ov = [], [], [], [], [], []
    for topic, (times, vector, quat, angular) in zip(config.imu_topics, imu):
        a, av, ad = interpolate(times, vector, grid, gap, diagnostics=True)
        q, qv, qd = interpolate(times, quat, grid, gap, quaternion=True, diagnostics=True)
        input_quality.extend([
            {'topic': topic, 'component': 'acceleration', **ad},
            {'topic': topic, 'component': 'orientation', **qd},
        ])
        g, valid_g, gd = interpolate(times, angular, grid, gap, diagnostics=True)
        input_quality.append({'topic': topic, 'component': 'gyro', **gd})
        sensor_acc.append(a * config.imu_acc_scale_to_mps2)
        sensor_quat.append(q)
        gyro.append(g)
        iv.append(av)
        ov.append(qv)
        gv.append(valid_g)
    acc_sensor = np.stack(sensor_acc, axis=1)
    imu_quat = np.stack(sensor_quat, axis=1)
    ori = quaternion_matrix(imu_quat)
    # Cache all three Euler channels independently of training input mode.
    # Do not rotate local acceleration or gyro into a heading-dependent frame.
    imu_rpy = matrix_to_rpy(ori)
    if config.imu_reference_to_mocap is not None:
        ori = np.asarray(config.imu_reference_to_mocap) @ ori
    acc = np.einsum('tsij,tsj->tsi', ori, acc_sensor)
    if config.gravity_vector is not None:
        acc += np.asarray(config.gravity_vector)
    pos, pose_quat, pv, qv = [], [], [], []
    for segment, (times, vector, quat, _) in zip(config.target_segments, poses):
        p, vp, pd = interpolate(times, vector, grid, gap, diagnostics=True)
        input_quality.append({'topic': mapping[segment], 'component': 'position', **pd})
        q, vq = interpolate(times, quat, grid, gap, quaternion=True)
        pos.append(p * config.position_scale)
        pose_quat.append(q)
        pv.append(vp)
        qv.append(vq)
    position = np.stack(pos, axis=1)
    imu_valid, mocap_valid = np.stack(iv, axis=1), np.stack(pv, axis=1)
    gyro_valid = np.stack(gv, axis=1)
    imu_orientation_valid = np.stack(ov, axis=1)
    valid = imu_valid.all(axis=1) & gyro_valid.all(axis=1) & mocap_valid.all(axis=1)
    root_index = config.target_segments.index('Pelvis')
    relative = position - position[:, root_index:root_index+1]
    x = np.concatenate((acc_sensor / config.feature_acc_divisor,
                        np.stack(gyro, axis=1), imu_rpy), axis=-1).reshape(len(grid), 36)
    mocap_quat = np.stack(pose_quat, axis=1)
    mocap_orientation_valid = np.stack(qv, axis=1)
    trunk = np.zeros((len(grid), 4))
    trunk_valid = np.zeros(trunk.shape, dtype=bool)
    if 'Trunk' in config.target_segments:
        ti = config.target_segments.index('Trunk')
        trunk, trunk_valid = trunk_targets(position[:, ti], quaternion_matrix(mocap_quat[:, ti]),
                                          mocap_valid[:, ti], mocap_orientation_valid[:, ti], grid)
    size = config.window_frames
    windows, window_report = find_windows(valid, size, config.stride_frames)
    arrays = {
        'time_ns': grid,
        'time': (grid - grid[0]) / 1e9,
        'acc_sensor': acc_sensor, 'imu_quat': imu_quat, 'imu_rpy': imu_rpy,
        'acc': acc, 'ori': ori, 'gyro': np.stack(gyro, axis=1),
        'mocap_pos': position, 'mocap_quat': mocap_quat,
        'trunk_motion': trunk, 'trunk_motion_valid': trunk_valid,
        'root_pos': position[:, root_index], 'pose': relative,
        'x': x, 'y': relative.reshape(len(grid), -1),
        'imu_valid': imu_valid, 'mocap_valid': mocap_valid,
        'gyro_valid': gyro_valid,
        'imu_orientation_valid': imu_orientation_valid,
        'mocap_orientation_valid': mocap_orientation_valid,
    }
    arrays = {k: v.astype(np.float32) if v.dtype.kind == 'f' and k != 'time' else v
              for k, v in arrays.items()}
    # An unused orientation must not discard good acceleration/gyro windows.
    local_inputs = arrays['x'].reshape(len(grid), 4, 9)[..., :6]
    if not np.isfinite(local_inputs[valid]).all() or not np.isfinite(arrays['y'][valid]).all():
        raise ValueError('학습 feature/target에서 float32 범위 초과가 발생했습니다.')
    if not np.isfinite(arrays['trunk_motion'][arrays['trunk_motion_valid']]).all():
        raise ValueError('Trunk target에서 float32 범위 초과가 발생했습니다.')
    report = {
        'group': group, 'topics': mapping,
        'overlap_start_ns': start, 'overlap_end_ns': end,
        'overlap_seconds': (end - start) / 1e9,
        'aligned_frames': len(grid), 'valid_frames': int(valid.sum()),
        **window_report,
        'longest_valid_run_seconds': window_report['longest_valid_run_frames'] / config.sample_rate_hz,
        'invalid_sources': sorted((s for s in input_quality if s['invalid_frames']),
                                  key=lambda s: (-s['invalid_frames'], s['topic'], s['component'])),
        'frame_ids': sorted(pose_frames),
    }
    return Aligned(group, arrays, windows, report)


def choose_group(bag: Bag, config: Config):
    best = None
    candidates = []
    # Sort first so an equal score has a deterministic, documented final tie-break.
    for group in sorted(bag.groups):
        try:
            candidate = align_group(bag, group, config)
        except ValueError as error:
            candidates.append({'group': group, 'error': str(error)})
            continue
        candidates.append(candidate.report)
        score = (len(candidate.windows), candidate.report['valid_frames'], group.endswith('_dynamic'))
        if best is None or score > best[0]:
            best = (score, candidate)
    if best is None:
        details = '; '.join(f'{c["group"]}: {c.get("error", "")} ' for c in candidates)
        raise ValueError(f'사용할 mocap 그룹이 없습니다. {details}')
    return best[1], candidates
