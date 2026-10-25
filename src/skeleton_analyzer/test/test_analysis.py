from array import array
from pathlib import Path
import unittest

import numpy as np

from skeleton_analyzer.analysis import analyze_bag, analyze_topic, estimate_period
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

    def test_initial_final_gaps_use_full_bag(self):
        report = analyze(samples(indices=range(10, 80)))
        self.assertAlmostEqual(report['topics'][0]['normal_percent'], 70)
        self.assertEqual([row['kind'] for row in report['gaps']], ['leading', 'trailing'])
        self.assertIsNone(report['events'][0]['x_m'])
        self.assertEqual(report['events'][1]['position_method'], 'last_before_trunk_gap')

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

    def test_zero_messages_is_zero_but_few_is_unknown(self):
        empty = analyze(samples(indices=[]))['topics'][0]
        short = analyze(samples(indices=[0, 1, 2]))['topics'][0]
        self.assertEqual(empty['normal_percent'], 0)
        self.assertEqual(empty['status'], 'no_messages')
        self.assertIsNone(short['normal_percent'])
        self.assertEqual(short['status'], 'insufficient_samples')
        self.assertIsNone(short['gap_count'])

    def test_zero_duration_is_unknown(self):
        topic = samples(indices=[0])
        result = analyze_topic(topic, EPOCH, EPOCH)
        self.assertIsNone(result.normal_percent)
        self.assertEqual(result.status, 'zero_duration')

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
        self.assertAlmostEqual(report['bodies'][0]['all_topics_normal_percent'], 85)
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
            event = analyze(hand, other_trunk)['events'][0]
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
        self.assertEqual(report['bodies'][1]['mean_normal_percent'], 0)
        self.assertFalse(report['bodies'][1]['active'])

    def test_absent_topic_in_active_body_included_in_score(self):
        report = analyze(samples(), samples('LHand', []))
        self.assertEqual(report['mean_normal_percent'], 50)
        self.assertEqual(report['bodies'][0]['all_topics_normal_percent'], 0)
        self.assertEqual(report['events'], [])  # No known dropout onset for never-published topic.

    def test_unscored_topic_is_disclosed(self):
        report = analyze(samples(), samples('LHand', [0, 1]))
        self.assertEqual(report['active_topics'], 2)
        self.assertEqual(report['scored_active_topics'], 1)
        self.assertIsNone(report['bodies'][0]['all_topics_normal_percent'])
        self.assertEqual(report['bodies'][0]['unscored_topics'], 1)
        self.assertTrue(report['warnings'])

    def test_empty_bag_has_no_fake_success(self):
        report = analyze()
        self.assertIsNone(report['mean_normal_percent'])
        self.assertEqual(report['status'], 'no_skeleton_topics')


if __name__ == '__main__':
    unittest.main()
