from array import array
from pathlib import Path
import unittest

import numpy as np

from skeleton_analyzer.analysis import analyze_bag, analyze_topic, estimate_period, gap_time_before
from skeleton_analyzer.model import BagData, TopicSamples, TrunkTrack, parse_topic


EPOCH = 1_790_000_000_000_000_000
PERIOD = 10_000_000  # 100 Hz


def samples(part='Trunk', indices=range(101), body='Body0_dynamic', namespace='', positions=True):
    key = parse_topic(f'{namespace}/{body}_{part}/pose')
    times = array('q', [EPOCH + index * PERIOD for index in indices])
    track = None
    if key.is_trunk and positions:
        track = TrunkTrack(
            array('q', times), array('d', [1000.0] * len(times)),
            array('d', [2000.0] * len(times)), {'world'},
        )
    return TopicSamples(key, times, track)


def analyze(*topics, scale=0.001):
    return analyze_bag(
        BagData(Path('/bags/test'), EPOCH, EPOCH + PERIOD * 100,
                {topic.key.name: topic for topic in topics}), scale,
    )


class AnalysisTests(unittest.TestCase):
    def test_namespaces_modes_slashes(self):
        for topic in (
            '/Body0_dynamic_Head/Neck/pose',
            '/vrpn_mocap/Body1_dynamic_L_UpperArm/pose',
            '/a/b/body12_static_Trunk/pose',
            '/Body3_Trunk/pose', '/Body4/pose',
        ):
            self.assertIsNotNone(parse_topic(topic), topic)
        self.assertEqual(parse_topic('/vrpn_mocap/Body1_dynamic_Trunk/pose').group,
                         '/vrpn_mocap/Body1_dynamic')
        for topic in ('/ebimu/imu_0/data', '/Body0_dynamic/pose_extra', '/SomeBody0_Trunk/pose'):
            self.assertIsNone(parse_topic(topic))

    def test_continuous_is_100_percent(self):
        report = analyze(samples())
        topic = report['topics'][0]
        self.assertEqual(topic['normal_percent'], 100.0)
        self.assertEqual(topic['normal_hz'], 100.0)
        self.assertEqual(topic['gap_count'], 0)
        self.assertEqual(report['events'], [])

    def test_ten_missing_samples(self):
        topic = samples(indices=[i for i in range(101) if not 40 <= i < 50])
        report = analyze(topic)
        self.assertAlmostEqual(report['topics'][0]['normal_percent'], 90)
        self.assertAlmostEqual(report['topics'][0]['missing_seconds'], 0.1)
        self.assertEqual(report['gaps'][0]['start_s'], 0.4)
        self.assertEqual(report['gaps'][0]['end_s'], 0.5)
        event = report['events'][0]
        self.assertEqual(event['position_method'], 'last_before_trunk_gap')
        self.assertEqual((event['x_m'], event['y_m']), (1.0, 2.0))

    def test_single_missing_sample(self):
        report = analyze(samples(indices=[i for i in range(101) if i != 20]))
        self.assertAlmostEqual(report['topics'][0]['normal_percent'], 99)

    def test_initial_final_gaps_are_excluded(self):
        report = analyze(samples(indices=range(10, 80)))
        self.assertEqual(report['topics'][0]['normal_percent'], 100)
        self.assertAlmostEqual(report['topics'][0]['analysis_duration_s'], 0.69)
        self.assertEqual(report['gaps'], [])
        self.assertEqual(report['events'], [])

    def test_internal_gap_uses_trimmed_denominator(self):
        report = analyze(samples(indices=[i for i in range(10, 81) if not 40 <= i < 50]))
        self.assertAlmostEqual(report['topics'][0]['normal_percent'], 100 * (1 - 0.1 / 0.7))
        self.assertEqual([row['kind'] for row in report['gaps']], ['internal'])

    def test_each_topic_has_its_own_trimmed_window(self):
        report = analyze(samples(), samples('LHand', range(20, 81)))
        self.assertEqual([row['normal_percent'] for row in report['topics']], [100, 100])
        self.assertEqual(report['gaps'], [])
        self.assertAlmostEqual(report['spatial_exposure']['window_s'], 0.6)

    def test_phase_offset_at_boundaries_not_a_gap(self):
        topic = samples(indices=range(100))
        topic.times = array('q', [t + PERIOD // 2 for t in topic.times])
        self.assertEqual(analyze(topic)['topics'][0]['normal_percent'], 100)

    def test_duplicate_and_reordered_timestamps(self):
        topic = samples(indices=list(reversed(range(101))) + [50, 50])
        row = analyze(topic)['topics'][0]
        self.assertEqual(row['normal_percent'], 100)
        self.assertEqual(row['duplicate_timestamps'], 2)
        self.assertEqual(row['out_of_order_messages'], 100)

    def test_zero_messages_and_few_are_unknown_not_zero(self):
        empty = analyze_topic(samples(indices=[]), EPOCH, EPOCH + 100 * PERIOD)
        short = analyze(samples(indices=[0, 1, 2]))['topics'][0]
        self.assertIsNone(empty.normal_percent)
        self.assertEqual(empty.status, 'no_messages')
        self.assertIsNone(short['normal_percent'])
        self.assertEqual(short['status'], 'insufficient_samples')
        self.assertIsNone(short['gap_count'])

    def test_zero_duration_is_unknown(self):
        topic = samples(indices=[0])
        result = analyze_topic(topic, EPOCH, EPOCH)
        self.assertIsNone(result.normal_percent)
        self.assertEqual(result.status, 'zero_duration')
        self.assertEqual(result.first_ns, EPOCH)
        self.assertEqual(result.last_ns, EPOCH)

    def test_regular_loss_cannot_reveal_real_hardware_hz(self):
        row = analyze(samples(indices=range(0, 101, 2)))['topics'][0]
        self.assertEqual(row['normal_hz'], 50)
        self.assertEqual(row['normal_percent'], 100)

    def test_small_jitter_is_not_missing_time(self):
        topic = samples()
        topic.times = array('q', [t + (i % 3) * 50_000 for i, t in enumerate(topic.times)])
        self.assertEqual(analyze_topic(topic, EPOCH, int(topic.times[-1])).normal_percent, 100)

    def test_long_gap_does_not_bias_rate_estimate(self):
        times = np.array([EPOCH + i * PERIOD for i in range(20)] +
                         [EPOCH + (10_000 + i) * PERIOD for i in range(20)], dtype=np.int64)
        period, support = estimate_period(times)
        self.assertEqual(period, PERIOD)
        self.assertGreater(support, 0.9)

    def test_unstable_intervals_not_reported_as_healthy(self):
        differences = (10 ** np.linspace(5, 12, 100)).astype(np.int64)
        times = np.concatenate((np.array([EPOCH], dtype=np.int64), EPOCH + np.cumsum(differences)))
        self.assertIsNone(estimate_period(times)[0])

    def test_epoch_precision_keeps_one_nanosecond_period(self):
        times = np.array([EPOCH + i for i in range(20)], dtype=np.int64)
        self.assertEqual(estimate_period(times)[0], 1)

    def test_two_joints_overlapping_form_one_episode(self):
        left = samples('LHand', [i for i in range(101) if not 40 <= i < 50])
        right = samples('RHand', [i for i in range(101) if not 45 <= i < 55])
        report = analyze(samples(), left, right)
        self.assertEqual(len(report['events']), 1)
        self.assertAlmostEqual(report['events'][0]['duration_s'], 0.15)
        self.assertEqual(report['events'][0]['position_method'], 'trunk_near_onset')
        self.assertEqual(len(report['events'][0]['affected_topics']), 2)
        self.assertAlmostEqual(report['bodies'][0]['all_scored_topics_normal_percent'], 85)
        self.assertAlmostEqual(report['mean_normal_percent'], (100 + 90 + 90) / 3)

    def test_disjoint_episodes_stay_separate(self):
        topic = samples(indices=[i for i in range(101) if not (20 <= i < 30 or 60 <= i < 70)])
        self.assertEqual(len(analyze(topic)['events']), 2)

    def test_group_matching_does_not_cross_body_mode_or_namespace(self):
        hand = samples('LHand', [i for i in range(101) if i != 40])
        for other_trunk in (
            samples(body='Body1_dynamic'), samples(body='Body0_static'),
            samples(namespace='/vrpn_mocap'),
        ):
            # Ensure the target group wins selection without borrowing its Trunk.
            event = analyze(hand, samples('RHand'), other_trunk)['events'][0]
            self.assertIsNone(event['x_m'])
            self.assertEqual(event['position_method'], 'no_trunk')

    def test_meter_and_millimeter(self):
        trunk = samples(indices=[i for i in range(101) if i != 40])
        self.assertEqual(analyze(trunk, scale=1)['events'][0]['x_m'], 1000)
        self.assertEqual(analyze(trunk, scale=0.001)['events'][0]['x_m'], 1)

    def test_old_position_is_not_mapped(self):
        trunk = samples()
        trunk.trunk.times = array('q', [EPOCH])
        trunk.trunk.x = array('d', [1000])
        trunk.trunk.y = array('d', [2000])
        hand = samples('LHand', [i for i in range(101) if i != 40])
        event = analyze(trunk, hand)['events'][0]
        self.assertIsNone(event['x_m'])
        self.assertEqual(event['position_method'], 'no_recent_trunk')

    def test_nonfinite_position_not_mapped(self):
        trunk = samples(indices=[i for i in range(101) if i != 40])
        trunk.trunk.x[39] = float('nan')
        self.assertIsNone(analyze(trunk)['events'][0]['x_m'])

    def test_frame_change_not_mapped(self):
        trunk = samples(indices=[i for i in range(101) if i != 40])
        trunk.trunk.frames.add('another_frame')
        event = analyze(trunk)['events'][0]
        self.assertIsNone(event['x_m'])
        self.assertEqual(event['position_method'], 'trunk_frame_changed')

    def test_inactive_static_excluded_from_bag_average(self):
        report = analyze(samples(), samples(body='Body0_static', indices=[]))
        self.assertEqual(report['mean_normal_percent'], 100)
        self.assertEqual(report['active_body_groups'], 1)
        self.assertEqual(len(report['bodies']), 1)
        self.assertEqual(len(report['topics']), 1)
        self.assertEqual(report['selection']['inactive_group_count'], 1)

    def test_absent_topic_in_selected_body_is_na_not_zero(self):
        report = analyze(samples(), samples('LHand', []))
        self.assertEqual(report['mean_normal_percent'], 100)
        self.assertEqual(report['bodies'][0]['unscored_topics'], 1)
        self.assertIsNone(report['topics'][0]['normal_percent'])
        self.assertEqual(report['bodies'][0]['all_scored_topics_normal_percent'], 100)
        self.assertEqual(report['events'], [])  # No known dropout onset for never-published topic.

    def test_unscored_topic_is_disclosed(self):
        report = analyze(samples(), samples('LHand', [0, 1]))
        self.assertEqual(report['active_topics'], 2)
        self.assertEqual(report['scored_active_topics'], 1)
        self.assertEqual(report['bodies'][0]['all_scored_topics_normal_percent'], 100)
        self.assertEqual(report['bodies'][0]['unscored_topics'], 1)
        self.assertTrue(report['warnings'])

    def test_empty_bag_has_no_fake_success(self):
        report = analyze()
        self.assertIsNone(report['mean_normal_percent'])
        self.assertEqual(report['status'], 'no_skeleton_topics')

    def test_inactive_only_bag_has_no_zero_percent_rows(self):
        report = analyze(samples(indices=[], body='Body0_static'))
        self.assertEqual(report['status'], 'no_active_skeleton')
        self.assertEqual(report['topics'], [])
        self.assertIsNone(report['mean_normal_percent'])

    def test_body1_dynamic_selected_without_inactive_body0_rows(self):
        report = analyze(samples(body='Body1_dynamic'), samples(body='Body0_static', indices=[]),
                         samples(body='Body1_static', indices=[]), samples(indices=[]))
        self.assertEqual(report['selected_group'], '/Body1_dynamic')
        self.assertEqual(len(report['bodies']), 1)
        self.assertTrue(all(row['body_group'] == '/Body1_dynamic' for row in report['topics']))

    def test_largest_active_group_wins_with_warning(self):
        report = analyze(samples(body='Body1_dynamic'), samples(body='Body0_static', indices=range(10)))
        self.assertEqual(report['selected_group'], '/Body1_dynamic')
        self.assertEqual(len(report['selection']['active_candidates']), 2)
        self.assertEqual(len(report['topics']), 1)
        self.assertTrue(report['warnings'])

    def test_selection_tie_is_deterministic(self):
        report = analyze(samples(body='Body1_dynamic'), samples(body='Body0_dynamic'))
        self.assertEqual(report['selected_group'], '/Body0_dynamic')


class ExposureTests(unittest.TestCase):
    def test_time_weighted_normal_and_dropout_share(self):
        report = analyze(samples(), samples('LHand', [i for i in range(101) if not 40 <= i < 50]))
        exposure = report['spatial_exposure']
        self.assertAlmostEqual(exposure['normal_s'], 0.9)
        self.assertAlmostEqual(exposure['dropout_s'], 0.1)
        self.assertAlmostEqual(exposure['unlocated_s'], 0)
        self.assertEqual(len(exposure['cells']), 1)

    def test_overlapping_joint_gaps_not_double_counted(self):
        exposure = analyze(
            samples(), samples('LHand', [i for i in range(101) if not 40 <= i < 50]),
            samples('RHand', [i for i in range(101) if not 45 <= i < 55]),
        )['spatial_exposure']
        self.assertAlmostEqual(exposure['normal_s'], 0.85)
        self.assertAlmostEqual(exposure['dropout_s'], 0.15)

    def test_unknown_trunk_gap_is_not_normal_exposure(self):
        exposure = analyze(samples(indices=[i for i in range(101) if not 40 <= i < 50]))['spatial_exposure']
        self.assertAlmostEqual(exposure['normal_s'], 0.9)
        self.assertAlmostEqual(exposure['dropout_s'], 0)
        self.assertAlmostEqual(exposure['unlocated_s'], 0.1)

    def test_unknown_trunk_never_invents_positions(self):
        exposure = analyze(samples('LHand'))['spatial_exposure']
        self.assertEqual(exposure['cells'], [])
        self.assertAlmostEqual(exposure['unlocated_s'], 1)

    def test_common_window_excludes_topic_edges(self):
        hand = samples('LHand', [i for i in range(20, 81) if not 40 <= i < 50])
        exposure = analyze(samples(), hand)['spatial_exposure']
        self.assertAlmostEqual(exposure['window_s'], 0.6)
        self.assertAlmostEqual(exposure['normal_s'], 0.5)
        self.assertAlmostEqual(exposure['dropout_s'], 0.1)

    def test_different_hz_produce_same_time_ratio(self):
        trunk = samples(indices=range(201))
        hand = samples('LHand', [i for i in range(201) if not 80 <= i < 100])
        for topic in (trunk, hand):
            topic.times = array('q', [EPOCH + (t - EPOCH) // 2 for t in topic.times])
        trunk.trunk.times = array('q', trunk.times)
        exposure = analyze(trunk, hand)['spatial_exposure']
        self.assertAlmostEqual(exposure['normal_s'], 0.9)
        self.assertAlmostEqual(exposure['dropout_s'], 0.1)

    def test_duplicate_and_reverse_coordinates_not_double_counted(self):
        exposure = analyze(samples(indices=list(reversed(range(101))) + [40, 50]))['spatial_exposure']
        self.assertAlmostEqual(exposure['normal_s'], 1)
        self.assertAlmostEqual(exposure['unlocated_s'], 0)

    def test_frame_change_is_unlocated(self):
        trunk = samples()
        trunk.trunk.frames.add('another_frame')
        exposure = analyze(trunk)['spatial_exposure']
        self.assertEqual(exposure['cells'], [])
        self.assertAlmostEqual(exposure['unlocated_s'], 1)

    def test_cumulative_gap_time_at_boundaries(self):
        gaps = [{'start_ns': EPOCH + 10, 'end_ns': EPOCH + 20},
                {'start_ns': EPOCH + 30, 'end_ns': EPOCH + 40}]
        actual = gap_time_before(np.array([EPOCH + i for i in (0, 10, 15, 20, 25, 30, 40, 50)]), gaps)
        np.testing.assert_array_equal(actual, [0, 0, 5, 10, 10, 10, 20, 20])


if __name__ == '__main__':
    unittest.main()
