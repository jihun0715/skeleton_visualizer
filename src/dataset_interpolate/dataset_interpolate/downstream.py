"""Export posture_estimator schema 3 while retaining reconstruction provenance."""

import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from .schema import MISSING, FILLED, metadata, trunk_targets, validate_trial
from .windows import ACC_DIVISOR, window_starts

FOUR_IMUS = ('LThigh', 'RThigh', 'LShank', 'RShank')
INPUT_LAYOUT = 'per_imu[ax,ay,az]/acc_divisor,[gx,gy,gz]_rad_s,[roll,pitch,yaw]_rad;4x9'
EULER = 'R_sensor_to_reference=Rz(yaw)@Ry(pitch)@Rx(roll);xyzw'
TARGET = 'mocap segment origins minus Pelvis origin; NOT anatomical joint centers'
TRUNK = {'segment': 'Trunk', 'height': 'mocap_world_z', 'ground_height_m': 0.,
         'velocity': 'R_trunk_to_world.T @ d(world_trunk_position)/dt',
         'components': ['height_m', 'vx_mps', 'vy_mps', 'vz_mps'],
         'derivative': 'whole-bag central differences; one-sided at valid-run boundaries'}


def _sensor_indices(names, topics):
    indices = []
    for i, segment in enumerate(FOUR_IMUS, start=1):
        if segment in names:
            idx = names.index(segment)
        else:
            topic = f'/ebimu/imu_{i}/data'
            if topic not in topics:
                raise ValueError(f'No four-IMU mounting assignment for {segment}; provide its canonical sensor name')
            idx = topics.index(topic)
            if names[idx] not in {f'imu{i}', f'imu_{i}', topic}:
                raise ValueError(f'Conflicting mounting assignment for {segment}: {topic} is named {names[idx]!r}. '
                                 'Verify the sensor placement and provide the four canonical mounting names.')
        indices.append(idx)
    if len(set(indices)) != 4:
        raise ValueError('Ambiguous four-IMU mounting assignments')
    return indices


def _rpy(quats, good):
    angles = np.full((*good.shape, 3), np.nan, np.float32)
    if good.any():
        r = Rotation.from_quat(quats[good]).as_matrix()
        c = np.hypot(r[:, 0, 0], r[:, 1, 0])
        pole = c < 1e-7
        angles[good] = np.column_stack((
            np.where(pole, 0., np.arctan2(r[:, 2, 1], r[:, 2, 2])),
            np.arctan2(-r[:, 2, 0], c),
            np.where(pole, np.arctan2(-r[:, 0, 1], r[:, 1, 1]), np.arctan2(r[:, 1, 0], r[:, 0, 0])),
        ))
    return angles


def _components(data, field, source, include_filled):
    flag = np.array(data[f'{source}_source'], copy=True)
    value = np.asarray(data[f'mocap_{field}'], dtype=np.float32).copy()
    if include_filled:
        if f'filled_{field}' not in data or f'filled_{source}_source' not in data:
            raise ValueError('--include-filled requires a repaired trial')
        chosen = (flag == MISSING) & (data[f'filled_{source}_source'] == FILLED)
        value[chosen] = data[f'filled_{field}'][chosen]
        flag[chosen] = FILLED
    valid = np.isfinite(value).all(axis=-1)
    if field == 'quat':
        length = np.linalg.norm(value, axis=-1)
        valid &= np.isfinite(length) & (length > 1e-8)
    flag[~valid] = MISSING
    value[flag == MISSING] = np.nan
    return value, flag


def _trunk_source(pos, rot, valid):
    source = np.zeros(valid.shape, dtype=np.uint8)
    source[:, 0] = np.where(valid[:, 0], pos, MISSING)
    boundaries = np.flatnonzero(np.diff(np.r_[False, valid[:, 0], False])).reshape(-1, 2)
    for lo, hi in boundaries:
        if hi - lo < 2:
            continue
        idx = np.arange(lo, hi)
        # Includes coordinates on both sides of central derivatives, even outside this exported window.
        kinds = np.maximum.reduce([pos[np.maximum(lo, idx-1)], pos[idx],
                                   pos[np.minimum(hi-1, idx+1)], rot[idx]])
        source[idx, 1:] = np.where(valid[idx, 1:], kinds[:, None], MISSING)
    return source


def export_windows(data, dest, *, include_filled=False, stride=1, imu_orientation='none', window_seconds=1.):
    """Write all complete one-trial schema-3 windows into a new or empty directory."""
    validate_trial(data)
    if imu_orientation not in ('none', 'no_yaw') or type(stride) is not int or stride <= 0:
        raise ValueError('Specify a positive integer stride and none/no_yaw orientation mode')
    rate = float(data['sample_rate_hz'])
    frames = rate * window_seconds
    if not np.isfinite(frames) or frames < 2 or abs(round(frames)-frames) > 1e-8:
        raise ValueError('Window duration times sample rate must be a whole number of at least two frames')
    width = round(frames)
    meta = metadata(data)
    topics = meta['imu_topics']
    indices = _sensor_indices(data['imu_names'].tolist(), topics)
    names = data['segment_names'].tolist()
    acc = np.asarray(data['acc_sensor'][:,indices], np.float32)
    gyro = np.asarray(data['gyro'][:,indices], np.float32)
    iq = data['imu_quat'][:,indices]
    iv = data['acc_valid'][:,indices] & np.isfinite(acc).all(axis=-1)
    gv = data['gyro_valid'][:,indices] & np.isfinite(gyro).all(axis=-1)
    ov = data['imu_orientation_valid'][:,indices] & np.isfinite(iq).all(axis=-1) & (np.linalg.norm(iq, axis=-1)>1e-8)
    x = np.concatenate((acc / ACC_DIVISOR, gyro, _rpy(iq, ov)), axis=-1).reshape(-1,36)
    pos, ps = _components(data, 'pos', 'pos', include_filled)
    quat, qs = _components(data, 'quat', 'rot', include_filled)
    root, left, right, trunk = (names.index(s) for s in ('Pelvis','LThigh','RThigh','Trunk'))
    pose = pos - pos[:,root,None]
    valid = ((ps != MISSING).all(1) & np.isfinite(pose).all(axis=(1,2)) & iv.all(1) & gv.all(1)
             & (np.linalg.norm(pose[:,left,:2] - pose[:,right,:2], axis=1) >= 1e-5))
    if imu_orientation == 'no_yaw':
        valid &= ov.all(1)
    y = pose.reshape(len(pose),-1)
    t = data['time_ns']
    values, mask = trunk_targets(dict(mocap_pos=pos, mocap_quat=quat, pos_source=ps, rot_source=qs,
                                      time_ns=t, segment_names=data['segment_names']), include_filled=include_filled)
    trunk_src = _trunk_source(ps[:,trunk], qs[:,trunk], mask)
    heading_src = np.maximum(ps[:,left], ps[:,right])
    # Readers normalize positions against the pelvis and thigh yaw, and rotate every target orientation.
    pose_src = np.maximum(ps, np.maximum(ps[:,root], heading_src)[:,None])
    rot_src = np.where(qs == MISSING, MISSING, np.maximum(qs, heading_src[:,None])).astype(np.uint8)
    arrays = dict(time_ns=t, x=x, y=y, pose=pose, root_pos=pos[:,root], mocap_pos=pos, mocap_quat=quat,
                  imu_valid=iv, gyro=gyro, gyro_valid=gv, imu_orientation_valid=ov, acc_sensor=acc,
                  imu_quat=iq, mocap_valid=(ps != MISSING), mocap_orientation_valid=(qs != MISSING),
                  trunk_motion=np.where(mask, values, 0.), trunk_motion_valid=mask,
                  pos_source=ps, rot_source=qs, pose_target_source=pose_src, rotation_target_source=rot_src,
                  trunk_motion_source=trunk_src)
    unit = {'mm':'millimeter', 'cm':'centimeter', 'm':'meter'}[meta['source_position_unit']]
    config = dict(sample_rate_hz=rate, window_seconds=float(window_seconds), stride_frames=stride,
                  target_segments=names, imu_topics=[topics[i] for i in indices], mocap_position_unit=unit,
                  imu_acc_scale_to_mps2=1., feature_acc_divisor=ACC_DIVISOR, time_source=meta['time_source'],
                  imu_time_offset_seconds=0., mocap_time_offset_seconds=0.)
    shared = dict(schema_version=3, source_bag=meta['source_bag'], source_fingerprint=meta['bag_id'],
                  bag_id=meta['bag_id'], source_relative=meta['relative_bag'], group=meta['group'],
                  target_definition=TARGET, input_layout=INPUT_LAYOUT, imu_euler_convention=EULER,
                  trunk_definition=TRUNK, config=config, include_filled=include_filled,
                  source_trial_schema=meta['schema'], repair=meta.get('repair'), subject_id=meta.get('subject_id'),
                  source_codes={'0':'missing','1':'observed','2':'time-aligned','3':'filled'})
    destination = Path(dest)
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise FileExistsError(f'Expected an empty downstream directory: {destination}')
    starts = window_starts(valid, width, stride)
    with tempfile.TemporaryDirectory(dir=destination) as staging:
        filenames = []
        for start in starts:
            i = int(start)
            chunk = slice(i, i+width)
            uses_filled = any((f[chunk] == FILLED).any() for f in (pose_src,rot_src,trunk_src))
            record = dict(shared, start_frame=i, start_ns=int(t[i]), window_index=i//stride,
                          end_exclusive_ns=int(t[i]) + round(window_seconds * 1e9),
                          contains_filled_labels=uses_filled)
            filename = f'window_{i:08d}.npz'
            np.savez_compressed(Path(staging) / filename, **{k:v[chunk] for k,v in arrays.items()},
                                imu_names=np.array(FOUR_IMUS), segment_names=data['segment_names'],
                                sample_rate_hz=np.array(rate), metadata_json=np.array(json.dumps(record, allow_nan=False)))
            filenames.append(filename)
        published = []
        try:
            for name in filenames:
                os.link(Path(staging) / name, destination / name)
                published.append(name)
        except BaseException:
            for name in published:
                (destination / name).unlink()
            raise
    return len(starts)
