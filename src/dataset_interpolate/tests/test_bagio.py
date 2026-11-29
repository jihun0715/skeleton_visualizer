"""Real CDR/ROS2 round trips and missing-component provenance."""

import json
from pathlib import Path

import numpy as np
import pytest
from rosbags.rosbag2 import Reader, StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore

from dataset_interpolate.alignment import align_stream, packet_period, regrid_mocap
from dataset_interpolate.bagio import (IMU_TYPE, POSE_TYPE, convert_bag, export_bag,
                                       read_repaired_bag, read_repair_sources)
from dataset_interpolate.schema import ALIGNED, FILLED, MISSING, OBSERVED, SEGMENTS

EPOCH = 1_792_719_180_000_000_000
STEP = 20_000_000
DELAY = 17_000_000
GROUP = '/vrpn_mocap/Body1_dynamic'
FOOT = GROUP + '_L_Foot/pose'
J = SEGMENTS.index('LFoot')


def write_bag(path, storage=StoragePlugin.SQLITE3, *, changed=False, extra_group=False, clock_reset=False):
    store = get_typestore(Stores.ROS2_HUMBLE)
    types = store.types
    def head(time, frame):
        s, ns = divmod(time, 10**9)
        return types['std_msgs/msg/Header'](types['builtin_interfaces/msg/Time'](s, ns), frame)
    def q(x=1.):
        return types['geometry_msgs/msg/Quaternion'](0., 0., 0., x)
    zero = types['geometry_msgs/msg/Vector3'](0., 0., 0.)
    cov = np.zeros(9)
    with Writer(path, version=8, storage_plugin=storage) as writer:
        imus = [writer.add_connection(f'/ebimu/imu_{i}/data', IMU_TYPE, typestore=store) for i in range(9)]
        foot = writer.add_connection(FOOT, POSE_TYPE, typestore=store)
        trunk = writer.add_connection(GROUP + '_Trunk/pose', POSE_TYPE, typestore=store)
        writer.add_connection('/Body3_static_Trunk/pose', POSE_TYPE, typestore=store)
        aux = writer.add_connection('/untouched', 'std_msgs/msg/String', typestore=store)
        if extra_group:
            other = writer.add_connection('/Body2_static_LFoot/pose', POSE_TYPE, typestore=store)
        for i in range(25):
            t = EPOCH + STEP * i
            for k, c in enumerate(imus):
                # imu_8 is entirely absent, imu_7 drops a packet.
                if k == 8 or (k == 7 and i == 6):
                    continue
                acc = types['geometry_msgs/msg/Vector3'](float(i), float(k), 3.)
                m = types[IMU_TYPE](head(t - DELAY, f'imu{k}'), q(), cov, zero, cov, acc, cov)
                writer.write(c, t, store.serialize_cdr(m, IMU_TYPE))
            if i < 2 or i >= 22:
                continue
            off = t + 5_000_000
            header_ns = off - DELAY - (10**9 if clock_reset and i >= 9 else 0)
            point = types['geometry_msgs/msg/Point'](1000.125 + i, 321.123456789, 1000.)
            tm = types[POSE_TYPE](head(header_ns, 'map'), types['geometry_msgs/msg/Pose'](point, q()))
            writer.write(trunk, off, store.serialize_cdr(tm, POSE_TYPE))
            if not 6 <= i <= 8:
                if i == 12:
                    tm.pose.orientation = q(0.)
                if i == 15:
                    tm.pose.position.x = np.nan
                if i == 17:  # Duplicate recorded time: retain the last original pose on /repaired.
                    tm.pose.position.z = 999.
                    writer.write(foot, off, store.serialize_cdr(tm, POSE_TYPE))
                    tm.pose.position.z = 1000.
                payload = store.serialize_cdr(tm, POSE_TYPE)
                writer.write(foot, off, payload)
                if extra_group:
                    writer.write(other, off, payload)
        writer.write(aux, EPOCH, store.serialize_cdr(types['std_msgs/msg/String'](str(changed)), aux.msgtype))


def fake_predictions(data):
    for component, raw, sources in [('pos', 'pos', 'pos'), ('quat', 'quat', 'rot')]:
        grid = data[f'mocap_{component}'].copy()
        flags = data[f'{sources}_source'].copy()
        missing = flags[:, J] == MISSING
        grid[missing, J] = [1., 2., 3.] if component == 'pos' else [0., 1., 0., 0.]
        flags[missing, J] = FILLED
        data[f'filled_{component}'] = grid
        data[f'filled_{sources}_source'] = flags
        for j in range(len(SEGMENTS)):
            v = data[f'raw_{raw}_{j}'].copy()
            good = np.isfinite(v).all(axis=1)
            src = np.where(good, OBSERVED, MISSING).astype(np.uint8)
            if j == J and component == 'quat':  # deliberately leave the invalid position unresolved
                v[~good] = [0., 1., 0., 0.]
                src[~good] = FILLED
            data[f'raw_filled_{raw}_{j}'] = v
            data[f'raw_filled_{sources}_source_{j}'] = src


def messages(path):
    with Reader(path) as reader:
        result = {c.topic: [] for c in reader.connections}
        for c, t, d in reader.messages():
            result[c.topic].append((c.msgtype, t, bytes(d)))
        return result


@pytest.mark.parametrize('storage', list(StoragePlugin))
def test_convert_export_round_trip(tmp_path, storage):
    path, out = tmp_path / 'input', tmp_path / 'out'
    write_bag(path, storage)
    before = messages(path)
    data = convert_bag(path)
    assert data['time_ns'].tolist() == [EPOCH + i * STEP for i in range(25)]
    assert data['acc_sensor'].shape == (25, 9, 3)
    assert not data['acc_valid'][:, 8].any() and not data['gyro_valid'][6, 7]
    assert data['acc_valid'][6, 6]
    assert data['pos_source'][0, J] == MISSING
    assert data['pos_source'][4, J] == ALIGNED and data['pos_source'][7, J] == MISSING
    masked_time = np.searchsorted(data[f'raw_time_{J}'], EPOCH + 12 * STEP + 5_000_000)
    assert not np.isfinite(data[f'raw_quat_{J}'][masked_time]).any()
    assert np.isfinite(data[f'raw_pos_{J}'][masked_time]).all()
    assert json.loads(str(data['metadata_json']))['diagnostics'][FOOT]['internal_gaps'] == 1
    # Even a masked evaluation NPZ cannot overwrite a valid original component at export.
    data[f'raw_quat_{J}'][0] = np.nan
    fake_predictions(data)
    export_bag(data, path, out)
    after = messages(out)
    assert before == {k: after[k] for k in before}
    assert messages(path) == before
    repaired = read_repaired_bag(out)['/repaired' + FOOT]
    times = repaired['time_ns']
    assert np.all(np.diff(times) > 0)
    assert times[0] == EPOCH + 2 * STEP + 5_000_000
    assert repaired['rot_source'][0] == OBSERVED
    np.testing.assert_array_equal(repaired['quat'][0], [0., 0., 0., 1.])
    assert times[-1] == EPOCH + 21 * STEP + 5_000_000
    np.testing.assert_array_equal(repaired['header_ns'], times - DELAY)
    k = times.tolist().index(EPOCH + 7 * STEP)
    assert repaired['pos_source'][k] == FILLED
    np.testing.assert_allclose(repaired['pos'][k], [1000, 2000, 3000])
    k = times.tolist().index(EPOCH + 12 * STEP + 5_000_000)
    assert [repaired['pos_source'][k], repaired['rot_source'][k]] == [OBSERVED, FILLED]
    np.testing.assert_array_equal(repaired['pos'][k], [1012.125, 321.123456789, 1000.])
    np.testing.assert_array_equal(repaired['quat'][k], [0., 1., 0., 0.])
    assert EPOCH + 15 * STEP + 5_000_000 not in times
    assert read_repair_sources(out)['bag_id'] == json.loads(str(data['metadata_json']))['bag_id']
    with pytest.raises(ValueError, match='new path'):
        export_bag(data, path, out)


def test_identity_group_clock_and_atomic_failure(tmp_path):
    a, b, other = (tmp_path / n for n in ('a', 'b', 'other'))
    write_bag(a, extra_group=True, clock_reset=True)
    write_bag(b, StoragePlugin.MCAP, extra_group=True, clock_reset=True)
    write_bag(other, changed=True, extra_group=True, clock_reset=True)
    with pytest.raises(ValueError, match='--group'):
        convert_bag(a)
    with pytest.raises(ValueError, match=r'No recorded mocap messages in /Body3_static.*Active groups:.*Body1_dynamic'):
        convert_bag(a, group='/Body3_static')
    data = convert_bag(a, group=GROUP)
    clone = convert_bag(b, group=GROUP)
    assert json.loads(str(data['metadata_json']))['bag_id'] == json.loads(str(clone['metadata_json']))['bag_id']
    fake_predictions(data)
    with pytest.raises(ValueError, match='identity'):
        export_bag(data, other, tmp_path / 'wrong')
    assert not (tmp_path / 'wrong').exists()
    export_bag(data, b, tmp_path / 'ok')
    rows = read_repaired_bag(tmp_path / 'ok')['/repaired' + FOOT]
    assert EPOCH + 7 * STEP not in rows['time_ns']
    assert 'unreliable_header_clock' in str(read_repair_sources(tmp_path / 'ok')['skipped_json'])


def test_masked_regrid_and_short_unknown_topic(tmp_path):
    path = tmp_path / 'a'
    write_bag(path)
    data = convert_bag(path)
    j = SEGMENTS.index('Trunk')
    before = data['trunk_motion_valid'][:, 0].sum()
    old = data['mocap_quat'].copy()
    data[f'raw_pos_{j}'][2:8] = np.nan
    regrid_mocap(data)
    assert data['trunk_motion_valid'][:, 0].sum() < before
    np.testing.assert_equal(data['mocap_quat'], old)
    t = np.array([EPOCH, EPOCH + STEP])
    p, _ = packet_period(t)
    assert p is None
    q = np.array([[0., 0., 0., -1.], [0., 0., 0., 1.]])
    grid = np.array([t[0], t[0] + STEP // 2, t[1]])
    v, f = align_stream(t, q, grid, p, True)
    assert f.tolist() == [OBSERVED, MISSING, OBSERVED]
    v, f = align_stream(t, q, grid, STEP, True)
    assert f.tolist() == [OBSERVED, ALIGNED, OBSERVED]
    np.testing.assert_allclose(v[1], [0., 0., 0., -1.])


def test_motion_qc_marks_holds_and_jumps_without_relabeling():
    from dataset_interpolate.alignment import motion_flags
    t = EPOCH + STEP * np.arange(60)
    p = np.zeros((60, 3))
    p[35:, 0] = 3.
    qc = motion_flags(t, p, STEP)
    assert np.all(qc[:35] & 1) and qc[35] & 2
    out, sources = align_stream(t, p, t, STEP)
    assert (sources == OBSERVED).all()
    np.testing.assert_array_equal(out, p)
    q = np.repeat([[0.,0.,0.,1.]], 60, axis=0)
    q[::2] *= -1
    assert (motion_flags(t, q, STEP, quaternion=True) == 1).all()
