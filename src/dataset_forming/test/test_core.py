"""Scientific/data-integrity regression tests without ROS or bag dependencies."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from dataset_forming.alignment import align_group, choose_group, find_windows, interpolate, quaternion_matrix
from dataset_forming.config import Config, SEGMENTS, load_config
from dataset_forming.discovery import discover, encoded_component
from dataset_forming.reader import Bag, Stream
from dataset_forming.topics import parse_topic


EPOCH = 1_792_719_180_000_000_000


def stream(kind, seconds=10.1, rate=50):
    result = Stream(kind)
    count = round(seconds * rate)
    result.recorded = [EPOCH + round(i * 1e9 / rate) for i in range(count)]
    result.header = list(result.recorded)
    result.vectors = [[i / rate, 0, 1] for i in range(count)]
    result.quaternions = [[0, 0, 0, 1] for _ in range(count)]
    result.frames = {'world'}
    if kind == 'imu':
        result.gyro = [[0, 0, 0] for _ in range(count)]
    return result


def bag_fixture(groups=('/vrpn_mocap/Body1_static',), seconds=10.1):
    config = Config(mocap_position_unit='meter')
    imu = {t: stream('imu', seconds) for t in config.imu_topics}
    poses, mapping = {}, {}
    for group in groups:
        mapping[group] = {}
        for i, segment in enumerate(SEGMENTS):
            topic = f'{group}_{segment}/pose'
            mapping[group][segment] = topic
            poses[topic] = stream('pose', seconds)
            poses[topic].vectors = [[p[0] + i, p[1], p[2]] for p in poses[topic].vectors]
    return Bag(imu, mapping, poses, {}, []), config


class TopicTests(unittest.TestCase):
    def test_namespaces_modes_and_aliases(self):
        for name in ('/Body0_static_LThigh/pose', '/vrpn_mocap/Body1_dynamic_L_Thigh/pose'):
            self.assertEqual(parse_topic(name).segment, 'LThigh')
        self.assertEqual(parse_topic('/Body0_dynamic_Head/Neck/pose').segment, 'HeadNeck')
        self.assertEqual(parse_topic('/vrpn_mocap/Body1_static_Head_Neck/pose').segment, 'HeadNeck')

    def test_helpers_and_joint_names_are_not_segment_targets(self):
        for name in ('PelvisWRTLab', 'TrunkWRTLab', 'LKnee', 'LASIS'):
            self.assertIsNone(parse_topic(f'/Body1_static_{name}/pose'))


class InterpolationTests(unittest.TestCase):
    def test_linear_exact_boundaries_and_no_extrapolation(self):
        times = np.array([100, 200, 300], dtype=np.int64)
        values = np.array([[1., 2, 3], [2, 4, 6], [3, 6, 9]])
        out, valid = interpolate(times, values, np.array([99, 100, 150, 300, 301]), 150)
        np.testing.assert_array_equal(valid, [False, True, True, True, False])
        np.testing.assert_allclose(out[2], [1.5, 3, 4.5])

    def test_long_gaps_do_not_invalidate_exact_observations(self):
        out, valid = interpolate(np.array([0, 1000]), np.ones((2, 3)), np.array([0, 500, 1000]), 100)
        np.testing.assert_array_equal(valid, [True, False, True])
        self.assertTrue(np.isnan(out[1]).all())

    def test_invalid_sample_is_not_removed_and_bridged(self):
        vals = np.array([[1., 1, 1], [np.nan, 0, 0], [3, 3, 3]])
        _, valid = interpolate(np.array([0, 100, 200]), vals, np.array([0, 50, 100, 150, 200]), 300)
        np.testing.assert_array_equal(valid, [True, False, False, False, True])

    def test_diagnostics_distinguish_gaps_and_invalid_values(self):
        values = np.array([[1., 0, 0], [2, 0, 0], [np.nan, 0, 0]])
        _, valid, detail = interpolate(np.array([0, 1000, 1100]), values,
                                       np.array([0, 500, 1000, 1050, 1100]), 100,
                                       diagnostics=True)
        np.testing.assert_array_equal(valid, [True, False, True, False, False])
        self.assertEqual(detail['invalid_frames'], 3)
        self.assertEqual(detail['over_gap_frames'], 1)
        self.assertEqual(detail['invalid_value_frames'], 2)

    def test_slerp_half_turn_and_antipodal_identity(self):
        q = np.array([[0., 0, 0, 1], [0, 0, 1, 0]])
        out, valid = interpolate(np.array([0, 100]), q, np.array([50]), 100, True)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(quaternion_matrix(out)[0] @ [1, 0, 0], [0, 1, 0], atol=1e-6)
        q[1] = -q[0]
        out, valid = interpolate(np.array([0, 100]), q, np.array([50]), 100, True)
        np.testing.assert_allclose(out[0], q[0])


class StreamTests(unittest.TestCase):
    def test_covariance_policy_preserves_raw_measurements(self):
        data = Stream('imu')
        vector = SimpleNamespace(x=-.0980665, y=-.20593965, z=.44129925)
        quaternion = SimpleNamespace(x=.7474, y=-.2202, z=.5999, w=.1813)
        for nanos in (0, 20_000_000):
            message = SimpleNamespace(
                header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=nanos), frame_id='imu_1'),
                linear_acceleration=vector, orientation=quaternion, angular_velocity=vector,
                linear_acceleration_covariance=[-1] + [0] * 8,
                orientation_covariance=[-1] + [0] * 8,
                angular_velocity_covariance=[-1] + [0] * 8,
            )
            data.append(message, EPOCH + nanos)
        strict = data.arrays(Config(ignore_imu_covariance=False))
        for array in strict[1:]:
            self.assertTrue(np.isnan(array).all())
        detail = data.diagnostics()
        self.assertEqual(detail['invalid_vector_samples'], 0)
        self.assertEqual(detail['invalid_quaternion_samples'], 0)
        self.assertEqual(detail['unavailable_orientation_count'], 2)
        self.assertEqual(detail['unavailable_acceleration_count'], 2)
        self.assertEqual(detail['unavailable_gyro_count'], 2)
        ignored = data.arrays(Config())
        np.testing.assert_allclose(ignored[1][0], [-.0980665, -.20593965, .44129925])
        np.testing.assert_allclose(np.linalg.norm(ignored[2], axis=1), 1)
        np.testing.assert_allclose(ignored[3], ignored[1])
        # Selecting strict handling again must not inherit the default override.
        self.assertTrue(np.isnan(data.arrays(Config(ignore_imu_covariance=False))[2]).all())

    def test_duplicate_timestamp_last_value_wins(self):
        data = stream('imu', seconds=.1)
        data.recorded[1] = data.recorded[0]
        data.vectors[1] = [9, 8, 7]
        t, p, _, _ = data.arrays(Config())
        self.assertEqual(len(t), 4)
        np.testing.assert_array_equal(p[0], [9, 8, 7])

    def test_header_zero_and_reset_are_rejected(self):
        for change in (0, EPOCH - 1):
            data = stream('imu', seconds=.1)
            data.header[1] = change
            with self.assertRaisesRegex(ValueError, 'header timestamp'):
                data.arrays(Config(time_source='header'))

    def test_frame_changes_rejected(self):
        data = stream('imu')
        data.frames.add('another_frame')
        with self.assertRaisesRegex(ValueError, 'frame_id'):
            data.arrays(Config())

    def test_time_offset_sign_and_nan_quaternion(self):
        data = stream('imu', seconds=.1)
        data.quaternions[0] = [0, 0, 0, 0]
        t, _, q, _ = data.arrays(Config(imu_time_offset_seconds=.025))
        self.assertEqual(t[0], EPOCH + 25_000_000)
        self.assertTrue(np.isnan(q[0]).all())


class AlignmentTests(unittest.TestCase):
    def test_shapes_root_relative_and_feature_order(self):
        bag, config = bag_fixture()
        for i, topic in enumerate(config.imu_topics):
            bag.imu[topic].vectors = [[30 * (i + 1), 0, 0]] * len(bag.imu[topic].recorded)
            bag.imu[topic].gyro = [[i + .25, -.5, .75]] * len(bag.imu[topic].recorded)
        aligned = align_group(bag, next(iter(bag.groups)), config)
        self.assertEqual(len(aligned.windows), 456)
        self.assertEqual(aligned.arrays['x'].shape[1], 36)
        self.assertEqual(aligned.arrays['y'].shape[1], 45)
        features = aligned.arrays['x'][0].reshape(4, 9)
        np.testing.assert_allclose(features[:, :3].reshape(-1), [1, 0, 0, 2, 0, 0, 3, 0, 0, 4, 0, 0])
        np.testing.assert_allclose(features[:, 3:6].reshape(-1),
                                   [.25, -.5, .75, 1.25, -.5, .75, 2.25, -.5, .75, 3.25, -.5, .75])
        np.testing.assert_allclose(features[:, 6:], 0)
        np.testing.assert_allclose(aligned.arrays['pose'][:, 0], 0)
        np.testing.assert_allclose(aligned.arrays['pose'][:, 9, 0], 9)

    def test_invalid_gyro_excludes_windows_and_appears_in_diagnostics(self):
        bag, config = bag_fixture()
        topic = config.imu_topics[0]
        bag.imu[topic].gyro[100] = [np.nan, 0, 0]
        aligned, _ = choose_group(bag, config)
        self.assertEqual(aligned.windows, [(i, i + 50) for i in range(456) if not i <= 100 < i + 50])
        self.assertFalse(aligned.arrays['gyro_valid'][100, 0])
        self.assertTrue(any(item['topic'] == topic and item['component'] == 'gyro'
                            for item in aligned.report['invalid_sources']))

    def test_one_bad_window_does_not_join_across_dropout(self):
        bag, config = bag_fixture()
        data = bag.imu[config.imu_topics[0]]
        data.vectors[100] = [np.nan, 0, 0]
        aligned, _ = choose_group(bag, config)
        self.assertEqual(aligned.windows, [(i, i + 50) for i in range(456) if not i <= 100 < i + 50])
        self.assertEqual(aligned.report['rejected_window_indices'], list(range(51, 101)))

    def test_failed_first_window_does_not_hide_later_off_grid_windows(self):
        bag, config = bag_fixture(seconds=1.3)
        bag.imu[config.imu_topics[0]].vectors[:10] = [[np.nan, 0, 0]] * 10
        aligned, _ = choose_group(bag, config)
        self.assertEqual(aligned.windows, [(i, i + 50) for i in range(10, 16)])
        self.assertEqual(aligned.report['candidate_windows'], 16)
        self.assertEqual(aligned.report['longest_valid_run_frames'], 55)
        config.stride_frames = 50
        aligned, _ = choose_group(bag, config)
        self.assertEqual(aligned.windows, [])
        self.assertEqual(aligned.report['no_windows_reason'], 'stride_missed_valid_runs')

    def test_invalid_orientation_preserves_windows_for_orientation_free_training(self):
        bag, config = bag_fixture(seconds=1.3)
        topic = config.imu_topics[0]
        bag.imu[topic].quaternions = [[0, 0, 0, 0]] * 65
        aligned, _ = choose_group(bag, config)
        self.assertEqual(len(aligned.windows), 16)
        self.assertIsNone(aligned.report['no_windows_reason'])
        self.assertEqual(aligned.report['longest_valid_run_frames'], 65)
        self.assertFalse(aligned.arrays['imu_orientation_valid'][:, 0].any())
        self.assertTrue(np.isfinite(aligned.arrays['x'].reshape(-1, 4, 9)[..., :6]).all())
        bad = aligned.report['invalid_sources'][0]
        self.assertEqual((bad['topic'], bad['component']), (topic, 'orientation'))
        self.assertEqual(bad['invalid_value_frames'], 65)

    def test_group_quality_precedes_dynamic_preference(self):
        groups = ['/vrpn_mocap/Body1_dynamic', '/vrpn_mocap/Body1_static']
        bag, config = bag_fixture(groups)
        bad = bag.poses[bag.groups[groups[0]]['LShank']]
        bad.vectors[100] = [np.nan, 0, 0]
        chosen, candidates = choose_group(bag, config)
        self.assertEqual(chosen.group, groups[1])
        self.assertEqual(len(candidates), 2)

    def test_dynamic_tiebreak_and_no_cross_group_fill(self):
        groups = ['/Body0_static', '/Body1_dynamic']
        bag, config = bag_fixture(groups)
        self.assertEqual(choose_group(bag, config)[0].group, '/Body1_dynamic')
        del bag.groups[groups[0]]['LThigh']
        del bag.groups[groups[1]]['RThigh']
        with self.assertRaisesRegex(ValueError, '사용할 mocap 그룹'):
            choose_group(bag, config)

    def test_common_interval_and_frame_check(self):
        bag, config = bag_fixture()
        pose = bag.poses[bag.groups[next(iter(bag.groups))]['Trunk']]
        pose.frames = {'local_segment'}
        with self.assertRaisesRegex(ValueError, 'frame_id'):
            align_group(bag, next(iter(bag.groups)), config)

    def test_mocap_invalid_orientation_does_not_remove_xyz(self):
        bag, config = bag_fixture()
        pose = bag.poses[bag.groups[next(iter(bag.groups))]['Trunk']]
        pose.quaternions = [[0, 0, 0, 0]] * len(pose.recorded)
        aligned, _ = choose_group(bag, config)
        self.assertEqual(len(aligned.windows), 456)
        self.assertFalse(aligned.arrays['mocap_orientation_valid'][:, 1].any())

    def test_rotation_calibration_and_gravity(self):
        bag, config = bag_fixture(seconds=5.1)
        config.imu_reference_to_mocap = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        config.gravity_vector = [0, 0, -9.80665]
        for data in bag.imu.values():
            data.vectors = [[1, 0, 9.80665]] * len(data.recorded)
        aligned, _ = choose_group(bag, config)
        np.testing.assert_allclose(aligned.arrays['acc'][0, 0], [0, 1, 0], atol=1e-6)

    def test_short_bag_does_not_pad_invented_frames(self):
        bag, config = bag_fixture(seconds=0.8)
        aligned, _ = choose_group(bag, config)
        self.assertEqual(aligned.windows, [])
        self.assertEqual(aligned.report['tail_frames_dropped'], 40)
        self.assertEqual(aligned.report['no_windows_reason'], 'insufficient_overlap')


class WindowTests(unittest.TestCase):
    def test_sliding_search_matches_brute_force_at_every_start(self):
        rng = np.random.default_rng(0)
        for length in (0, 1, 49, 50, 51, 165):
            for size in (2, 10, 50):
                for stride in (1, 3, 50):
                    for valid in (np.ones(length, dtype=bool), rng.random(length) > .1):
                        expected = [(i, i + size) for i in range(0, length - size + 1, stride)
                                    if valid[i:i + size].all()]
                        windows, _ = find_windows(valid, size, stride)
                        self.assertEqual(windows, expected)

    def test_fragmented_valid_frames_cannot_be_joined(self):
        valid = np.ones(120, dtype=bool)
        valid[::40] = False
        windows, report = find_windows(valid, 50, 1)
        self.assertEqual(windows, [])
        self.assertEqual(report['no_windows_reason'], 'valid_runs_too_short')
        self.assertEqual(report['longest_valid_run_frames'], 39)


class ConfigDiscoveryTests(unittest.TestCase):
    def test_configuration_rejects_unknown_and_invalid_fields(self):
        for options in ({'sample_rate_hz': 0}, {'window_seconds': float('nan')},
                        {'stride_frames': 0}, {'stride_frames': 1.5}, {'stride_frames': True},
                        {'ignore_imu_covariance': 'true'}, {'ignore_imu_covariance': 1},
                        {'target_segments': ['LThigh']}, {'imu_topics': ['/one']},
                        {'imu_reference_to_mocap': [[1, 0, 0], [0, 1, 0], [0, 0, -1]]}):
            with self.assertRaises(ValueError):
                Config(**options).validate()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'config.json'
            path.write_text(json.dumps({'typo': True}))
            with self.assertRaisesRegex(ValueError, '알 수 없는'):
                load_config(path)

    def test_deduplication_logical_bags_and_path_names(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'Soccer_Mocap'
            for name in ['rosbag2_one', 'rosbag2_one_humble', 'rosbag2_two']:
                bag = root / 'accel-decel' / '100' / name
                bag.mkdir(parents=True)
                (bag / 'metadata.yaml').write_text('')
                (bag / 'split_0.db3').touch()
                (bag / 'split_1.db3').touch()
            entries, duplicates = discover(root, Path(temp) / 'out')
            self.assertEqual(len(entries), 2)
            self.assertEqual(len(duplicates), 1)
            self.assertTrue(entries[0][0].name.endswith('_humble'))
            self.assertEqual(entries[0][1], 'Soccer_Mocap__accel-decel__100__take001')
            self.assertNotIn('rosbag2', entries[0][1])

    def test_path_encoding_is_unambiguous(self):
        self.assertEqual(encoded_component('Soccer_Mocap'), 'Soccer_Mocap')
        self.assertNotEqual(encoded_component('a__b'), 'a__b')
        self.assertNotEqual(encoded_component('a_') + '__b', 'a___b')
        self.assertNotEqual(encoded_component('a/b'), 'a/b')


if __name__ == '__main__':
    unittest.main()
