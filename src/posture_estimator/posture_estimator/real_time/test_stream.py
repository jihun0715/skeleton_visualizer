"""Stream input parity with the offline bag converter. No ROS installation needed."""

from types import SimpleNamespace
import unittest

import numpy as np

from dataset_forming.alignment import align_group
from dataset_forming.config import Config, IMU_NAMES
from dataset_forming.reader import Bag, Stream
from ..imu import input_columns
from .buffer import ImuWindowBuffer, imu_sample
from .config import DEFAULT_CONFIG, load_settings


def xyz(x, y, z):
    return SimpleNamespace(x=x, y=y, z=z)


def schema(mode):
    return dict(window_frames=5, sample_rate_hz=50., imu_orientation=mode,
                imu_names=IMU_NAMES, feature_config=dict(imu_acc_scale_to_mps2=9.81,
                feature_acc_divisor=30., imu_time_offset_seconds=.003))


class StreamTests(unittest.TestCase):
    def test_async_imu_inputs_match_offline_windows(self):
        start = 1_700_000_000_000_000_000
        cfg = Config(sample_rate_hz=50, window_seconds=.1, imu_acc_scale_to_mps2=9.81,
                     imu_time_offset_seconds=.003, target_segments=["Pelvis"])
        inputs = {topic: Stream("imu") for topic in cfg.imu_topics}
        target = Stream("pose")
        events = []
        for sensor, stream in enumerate(inputs.values()):
            for i in range(37):
                stamp = start + i * 13_000_000 + sensor * 1_000_000
                angle = .13 * (i + sensor)
                sign = (-1)**i
                msg = SimpleNamespace(header=SimpleNamespace(frame_id=str(sensor), stamp=SimpleNamespace(
                    sec=stamp // 10**9, nanosec=stamp % 10**9)),
                    linear_acceleration=xyz(sensor, i*.3, -i), angular_velocity=xyz(.1*i, sensor, i*.22),
                    orientation=SimpleNamespace(x=sign*np.sin(angle), y=0., z=0., w=sign*np.cos(angle)),
                    orientation_covariance=[-1], linear_acceleration_covariance=[-1], angular_velocity_covariance=[-1])
                stream.append(msg, stamp)
                events.append((stamp, sensor, msg))
                if sensor == 3:
                    msg.pose = SimpleNamespace(position=xyz(0, 0, 0), orientation=msg.orientation)
                    target.append(msg, stamp + 3_000_000)
        bag = Bag(inputs, {"group": {"Pelvis": "pose"}}, {"pose": target}, {}, [])
        offline = align_group(bag, "group", cfg).arrays
        for mode in ("none", "no_yaw"):
            with self.subTest(mode=mode):
                buf = ImuWindowBuffer(schema(mode), stride_frames=2, max_gap_seconds=.1)
                windows = []
                for stamp, sensor, msg in sorted(events):
                    window = buf.push(sensor, stamp, imu_sample(msg, buf.use_tilt, True))
                    if window is not None:
                        windows.append(window)
                self.assertGreater(len(windows), 5)
                for i, window in enumerate(windows):
                    lo = 2*i
                    self.assertEqual(window.start_ns, offline["time_ns"][lo])
                    self.assertEqual(window.end_ns, offline["time_ns"][lo+4])
                    expected = offline["x"][lo:lo+5, :][:, input_columns(mode)]
                    np.testing.assert_allclose(window.features, expected, rtol=1e-6, atol=1e-6)
                    self.assertEqual(window.features.dtype, np.float32)

    def test_rewind_gap_and_invalid_frames_require_fresh_window(self):
        buf = ImuWindowBuffer(schema("none"), stride_frames=1, max_gap_seconds=.1)
        def feed(start, count):
            windows = []
            for i in range(count):
                for sensor in range(4):
                    result = buf.push(sensor, start + i*20_000_000, np.full(6, i + 1.))
                    if result is not None:
                        windows.append(result)
            return windows
        self.assertEqual(len(feed(10**9, 5)), 1)
        huge_jump = 10**18
        self.assertEqual(len(feed(huge_jump, 4)), 0)
        self.assertEqual(len(feed(huge_jump + 80_000_000, 1)), 1)
        generation = buf.generation
        self.assertEqual(len(feed(10**9, 4)), 0)
        self.assertGreater(buf.generation, generation)
        for sensor in range(4):
            buf.push(sensor, 1_080_000_000, np.full(6, np.nan if sensor == 2 else 1.))
        self.assertEqual(len(feed(1_100_000_000, 5)), 1)

    def test_none_never_reads_orientation(self):
        msg = SimpleNamespace(linear_acceleration=xyz(1,2,3), angular_velocity=xyz(4,5,6),
                              linear_acceleration_covariance=[-1], angular_velocity_covariance=[0])
        np.testing.assert_array_equal(imu_sample(msg, False, True), [1,2,3,4,5,6])
        self.assertTrue(np.isnan(imu_sample(msg, False, False)[:3]).all())

    def test_default_settings_checkpoint_is_config_relative(self):
        settings = load_settings(DEFAULT_CONFIG)
        self.assertEqual(settings.checkpoint, DEFAULT_CONFIG.parents[1] / "runs/baseline/best.pt")
        self.assertEqual(set(settings.imu_topics), set(IMU_NAMES))
