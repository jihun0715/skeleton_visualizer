"""Write actual CDR/sqlite3 v8/v9 bags and validate end-to-end NPZ conversion."""

import importlib.util
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from dataset_forming.cli import main
from dataset_forming.config import Config, SEGMENTS
from dataset_forming.pipeline import run


HAVE_ROSBAGS = importlib.util.find_spec('rosbags') is not None
EPOCH = 1_792_719_180_000_000_000


def write_bag(path, version=9, group='/vrpn_mocap/Body1_static', seconds=5.3, missing_imu=False,
              duplicate_empty_dynamic=True, storage=None, unavailable_orientation_until=0,
              unavailable_all_imu=False, imu_fault=None):
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore
    store = get_typestore(Stores.ROS2_HUMBLE)
    types = store.types
    def header(t, frame):
        return types['std_msgs/msg/Header'](
            types['builtin_interfaces/msg/Time'](t // 1_000_000_000, t % 1_000_000_000), frame)
    quat = types['geometry_msgs/msg/Quaternion'](0., 0., 0., 1.)
    def vector(values, point=False):
        return types['geometry_msgs/msg/Point' if point else 'geometry_msgs/msg/Vector3'](*map(float, values))
    def topic_for(name):
        if name == 'HeadNeck':
            name = 'Head_Neck'
        elif name[0] in 'LR':
            name = name[0] + '_' + name[1:]
        return f'{group}_{name}/pose'
    options = {'storage_plugin': storage} if storage is not None else {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with Writer(path, version=version, **options) as writer:
        topics = []
        for i in range(1, 5):
            if missing_imu and i == 4:
                continue
            topic = writer.add_connection(f'/ebimu/imu_{i}/data', 'sensor_msgs/msg/Imu', typestore=store)
            topics.append((topic, 'imu', i, 60))
        for i, name in enumerate(SEGMENTS):
            topic = writer.add_connection(topic_for(name), 'geometry_msgs/msg/PoseStamped', typestore=store)
            topics.append((topic, 'pose', i, 80))
            if duplicate_empty_dynamic:
                writer.add_connection(topic_for(name).replace('_static_', '_dynamic_'),
                                      'geometry_msgs/msg/PoseStamped', typestore=store)
        for connection, kind, index, rate in topics:
            for frame in range(round(seconds * rate)):
                relative = frame / rate
                t = EPOCH + round(relative * 1e9)
                if kind == 'imu':
                    orientation_covariance = np.zeros(9)
                    acceleration_covariance = np.zeros(9)
                    if unavailable_all_imu or (index == 1 and relative < unavailable_orientation_until):
                        orientation_covariance[0] = -1
                    if unavailable_all_imu:
                        acceleration_covariance[0] = -1
                    acceleration = vector([index * 30, 0, 0])
                    imu_quat = quat
                    if index == 1:
                        if imu_fault == 'long_gap' and .4 <= relative < .8:
                            continue
                        if imu_fault == 'nan_acceleration':
                            acceleration = vector([np.nan, 0, 0])
                        if imu_fault == 'zero_quaternion':
                            imu_quat = types['geometry_msgs/msg/Quaternion'](0., 0., 0., 0.)
                    msg = types['sensor_msgs/msg/Imu'](
                        header(t, f'imu_{index}'), imu_quat, orientation_covariance,
                        vector([0, 0, 0]), np.zeros(9), acceleration, acceleration_covariance)
                else:
                    pose = types['geometry_msgs/msg/Pose'](vector([relative * 1000, index * 100, 1000], True), quat)
                    msg = types['geometry_msgs/msg/PoseStamped'](header(t, 'world'), pose)
                writer.write(connection, t, store.serialize_cdr(msg, connection.msgtype))


@unittest.skipUnless(HAVE_ROSBAGS, 'rosbags is required for actual bag integration tests')
class IntegrationTests(unittest.TestCase):
    def test_default_cli_recovers_finite_measurements_without_covariance_option(self):
        with tempfile.TemporaryDirectory() as temp:
            root, output = Path(temp) / 'bags', Path(temp) / 'dataset'
            write_bag(root / 'rosbag2_covariance', seconds=1.3, unavailable_all_imu=True)
            original = run(root, output, Config(ignore_imu_covariance=False), log=lambda _: None)
            self.assertEqual(original['failed_bags'], 0)
            self.assertEqual(original['total_windows'], 0)
            log = io.StringIO()
            with redirect_stdout(log):
                default_config = Path(__file__).resolve().parents[1] / 'config' / 'default.json'
                code = main([str(root), '--output', str(output), '--config', str(default_config),
                             '--window-seconds', '1', '--overwrite'])
            self.assertEqual(code, 0)
            self.assertIn('covariance=-1 표시 무시 모드', log.getvalue())
            report = json.loads((output / 'bags__report.json').read_text())
            self.assertEqual(report['total_windows'], 16)
            record = report['bags'][0]
            self.assertTrue(any('covariance=-1' in warning for warning in record['warnings']))
            for index in range(1, 5):
                detail = record['topic_diagnostics'][f'/ebimu/imu_{index}/data']
                self.assertEqual(detail['invalid_vector_samples'], 0)
                self.assertEqual(detail['unavailable_acceleration_count'], 78)
                self.assertEqual(detail['unavailable_orientation_count'], 78)
            with np.load(output / record['files'][0], allow_pickle=False) as data:
                self.assertTrue(np.isfinite(data['x']).all())
                np.testing.assert_allclose(data['x'][0].reshape(4, 9)[:, :3].reshape(-1), [1, 0, 0, 2, 0, 0, 3, 0, 0, 4, 0, 0])
                self.assertTrue(json.loads(str(data['metadata_json']))['config']['ignore_imu_covariance'])

    def test_covariance_override_still_rejects_invalid_values_and_gaps(self):
        for fault in ('nan_acceleration', 'long_gap'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as temp:
                root, output = Path(temp) / 'bags', Path(temp) / 'dataset'
                write_bag(root / 'rosbag2_bad', seconds=1.3, unavailable_all_imu=True, imu_fault=fault)
                report = run(root, output, Config(ignore_imu_covariance=True), log=lambda _: None)
                self.assertEqual(report['failed_bags'], 0)
                self.assertEqual(report['total_windows'], 0)
                selection = report['bags'][0]['selection']
                self.assertEqual(selection['candidate_windows'], 16)
                self.assertEqual(selection['no_windows_reason'],
                                 'valid_runs_too_short' if fault == 'long_gap' else 'no_valid_frames')

    def test_v8_v9_static_selection_and_exact_npz_contract(self):
        for version in (8, 9):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as temp:
                root = Path(temp) / 'Soccer_Mocap'
                path = root / 'accel-decel' / '100' / 'rosbag2_example_humble'
                output = Path(temp) / 'dataset'
                write_bag(path, version)
                report = run(root, output, Config(), log=lambda _: None)
                self.assertEqual(report['failed_bags'], 0)
                self.assertEqual(report['total_windows'], 216)
                record = report['bags'][0]
                self.assertEqual(len(set(record['files'])), 216)
                self.assertEqual(len(list(output.rglob('*.npz'))), 216)
                with np.load(output / record['files'][-1], allow_pickle=False) as data:
                    metadata = json.loads(str(data['metadata_json']))
                    self.assertEqual(metadata['start_frame'], 215)
                    self.assertEqual(int(data['time_ns'][0]), EPOCH + 4_300_000_000)
                self.assertEqual(record['selection']['group'], '/vrpn_mocap/Body1_static')
                target = output / record['files'][0]
                expected_directory = Path('Soccer_Mocap/accel-decel/100/rosbag2_example_humble')
                self.assertEqual(target.parent, output / expected_directory)
                self.assertEqual(record['output_relative'], expected_directory.as_posix())
                self.assertTrue((output / record['manifest']).is_file())
                self.assertEqual(target.name, 'Soccer_Mocap__accel-decel__100__take001__window00000.npz')
                with np.load(target, allow_pickle=False) as data:
                    self.assertEqual(data['x'].shape, (50, 36))
                    self.assertEqual(data['y'].shape, (50, 45))
                    self.assertEqual(data['x'].dtype, np.float32)
                    self.assertEqual(data['time_ns'].dtype, np.int64)
                    np.testing.assert_allclose(data['x'][0].reshape(4, 9)[:, :3].reshape(-1), [1, 0, 0, 2, 0, 0, 3, 0, 0, 4, 0, 0])
                    self.assertEqual(data['trunk_motion'].shape, (50, 4))
                    self.assertTrue(data['trunk_motion_valid'].all())
                    np.testing.assert_allclose(data['pose'][:, 9, 1], .9, atol=1e-6)
                    np.testing.assert_allclose(data['pose'][:, :, 0], 0, atol=1e-6)
                    self.assertTrue(data['imu_valid'].all())
                    self.assertTrue(np.isfinite(data['x']).all())
                    self.assertEqual(json.loads(str(data['metadata_json']))['config']['time_source'], 'recorded')
                    for key in data.files:
                        self.assertNotEqual(data[key].dtype.kind, 'O')

    def test_orientation_dropout_is_saved_with_mask_without_dropping_local_input_windows(self):
        with tempfile.TemporaryDirectory() as temp:
            root, output = Path(temp) / 'bags', Path(temp) / 'dataset'
            write_bag(root / 'rosbag2_later', seconds=1.3, unavailable_orientation_until=.2)
            report = run(root, output, Config(ignore_imu_covariance=False), log=lambda _: None)
            self.assertEqual(report['failed_bags'], 0)
            self.assertEqual(report['total_windows'], 16)
            record = report['bags'][0]
            self.assertEqual(record['selection']['candidate_windows'], 16)
            self.assertEqual(len(list(output.rglob('*.npz'))), 16)
            for start, name in enumerate(record['files']):
                self.assertTrue(name.endswith(f'__window{start:05d}.npz'))
                with np.load(output / name, allow_pickle=False) as data:
                    self.assertEqual(data['x'].shape, (50, 36))
                    self.assertTrue(data['imu_valid'].all())
                    self.assertEqual(bool(data['imu_orientation_valid'].all()), start >= 10)
                    self.assertEqual(json.loads(str(data['metadata_json']))['start_frame'], start)

    def test_zero_windows_logs_the_blocking_topic_and_condition(self):
        with tempfile.TemporaryDirectory() as temp:
            root, output = Path(temp) / 'bags', Path(temp) / 'dataset'
            write_bag(root / 'rosbag2_bad_orientation', seconds=1.3, unavailable_orientation_until=10,
                      imu_fault='nan_acceleration')
            logs = []
            report = run(root, output, Config(ignore_imu_covariance=False), log=logs.append)
            self.assertEqual(report['failed_bags'], 0)
            self.assertEqual(report['total_windows'], 0)
            record = report['bags'][0]
            self.assertEqual(record['selection']['no_windows_reason'], 'no_valid_frames')
            self.assertEqual(record['selection']['candidate_windows'], 16)
            self.assertEqual(record['topic_diagnostics']['/ebimu/imu_1/data']['unavailable_orientation_count'], 78)
            self.assertIn('0개 이유:', '\n'.join(logs))
            self.assertIn('/ebimu/imu_1/data [orientation]', '\n'.join(logs))
            self.assertIn('gap 초과 0, 값 무효 65', '\n'.join(logs))

    def test_resume_configuration_conflict_and_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root, output = Path(temp) / 'bags', Path(temp) / 'dataset'
            write_bag(root / 'walk' / 'rosbag2_example', seconds=10.3)
            first = run(root, output, Config(stride_frames=50), log=lambda _: None)
            files = first['bags'][0]['files']
            mtimes = [(output / name).stat().st_mtime_ns for name in files]
            second = run(root, output, Config(stride_frames=50), log=lambda _: None)
            self.assertEqual(second['bags'][0]['status'], 'existing')
            self.assertEqual(mtimes, [(output / name).stat().st_mtime_ns for name in files])
            third = run(root, output, Config(window_seconds=10, stride_frames=50), log=lambda _: None)
            self.assertEqual(third['failed_bags'], 1)
            fourth = run(root, output, Config(window_seconds=10, stride_frames=50), overwrite=True, log=lambda _: None)
            self.assertEqual(fourth['failed_bags'], 0)
            self.assertEqual(fourth['total_windows'], 1)
            self.assertFalse((output / files[1]).exists())

    def test_failed_bag_does_not_stop_batch(self):
        with tempfile.TemporaryDirectory() as temp:
            root, output = Path(temp) / 'bags', Path(temp) / 'dataset'
            write_bag(root / 'a' / 'rosbag2_bad', missing_imu=True)
            write_bag(root / 'b' / 'rosbag2_good', group='/Body0_dynamic', duplicate_empty_dynamic=False)
            report = run(root, output, Config(stride_frames=50), log=lambda _: None)
            self.assertEqual(report['failed_bags'], 1)
            self.assertEqual(report['total_windows'], 5)
            self.assertIn('imu_4', report['bags'][0]['error'])
            self.assertEqual(report['bags'][1]['selection']['group'], '/Body0_dynamic')
            self.assertFalse((output / '.dataset_forming.lock').exists())

    def test_original_and_humble_are_not_both_exported(self):
        with tempfile.TemporaryDirectory() as temp:
            root, output = Path(temp) / 'bags', Path(temp) / 'dataset'
            for suffix in ('', '_humble'):
                write_bag(root / 'walk' / ('rosbag2_copy' + suffix))
            report = run(root, output, Config(stride_frames=50), log=lambda _: None)
            self.assertEqual(report['total_windows'], 5)
            self.assertEqual(len(report['duplicate_bags_excluded']), 1)

    def test_interrupted_output_requires_overwrite_and_cleans_stale_windows(self):
        with tempfile.TemporaryDirectory() as temp:
            root, output = Path(temp) / 'bags', Path(temp) / 'dataset'
            write_bag(root / 'walk' / 'rosbag2_example', seconds=10.3)
            first = run(root, output, Config(stride_frames=50), log=lambda _: None)
            files = first['bags'][0]['files']
            manifest = output / first['bags'][0]['manifest']
            manifest.unlink()
            failed = run(root, output, Config(window_seconds=10, stride_frames=50), log=lambda _: None)
            self.assertEqual(failed['failed_bags'], 1)
            fixed = run(root, output, Config(window_seconds=10, stride_frames=50), overwrite=True, log=lambda _: None)
            self.assertEqual(fixed['total_windows'], 1)
            self.assertEqual(fixed['failed_bags'], 0)
            self.assertFalse((output / files[1]).exists())

    def test_source_files_are_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            root, output = Path(temp) / 'bags', Path(temp) / 'dataset'
            path = root / 'rosbag2_example'
            write_bag(path)
            before = {str(p.relative_to(path)): (p.read_bytes(), p.stat().st_mtime_ns)
                      for p in path.rglob('*') if p.is_file()}
            run(root, output, Config(stride_frames=50), log=lambda _: None)
            after = {str(p.relative_to(path)): (p.read_bytes(), p.stat().st_mtime_ns)
                     for p in path.rglob('*') if p.is_file()}
            self.assertEqual(before, after)

    def test_mirrored_directories_and_overwrite_are_isolated_per_bag(self):
        with tempfile.TemporaryDirectory() as temp:
            root, output = Path(temp) / 'Soccer_Mocap', Path(temp) / 'dataset'
            for directory in ('accel-decel/70', 'accel-decel/100'):
                write_bag(root / directory / 'rosbag2_same_humble', seconds=2.3)
            config = Config(stride_frames=50)
            report = run(root, output, config, log=lambda _: None)
            self.assertEqual(report['failed_bags'], 0)
            self.assertEqual(report['total_windows'], 4)
            records = {record['parent_relative']: record for record in report['bags']}
            for directory, record in records.items():
                target = output / root.name / directory / 'rosbag2_same_humble'
                self.assertEqual(len(list(target.glob('*.npz'))), 2)
                saved_manifest = json.loads((output / record['manifest']).read_text())
                self.assertEqual(saved_manifest['files'], record['files'])
                self.assertTrue(all((output / name).is_file() for name in record['files']))
            self.assertEqual(list(output.glob('*.npz')), [])
            unchanged = {name: (output / name).stat().st_mtime_ns
                         for name in records['accel-decel/100']['files']}
            # Replacing one bag must not alter an identically named sibling bag.
            from dataset_forming.pipeline import convert_one
            selected = records['accel-decel/70']
            prefix = Path(selected['files'][0]).name.split('__window')[0]
            changed = convert_one(Path(selected['source_bag']), root.resolve(), output.resolve(), prefix,
                                  Config(window_seconds=2, stride_frames=50), overwrite=True)
            self.assertEqual(len(changed['files']), 1)
            self.assertFalse((output / selected['files'][1]).exists())
            self.assertEqual(unchanged, {name: (output / name).stat().st_mtime_ns for name in unchanged})

    def test_adding_earlier_bag_preserves_existing_output_and_cleans_old_take_on_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root, output = Path(temp) / 'bags', Path(temp) / 'dataset'
            write_bag(root / 'walk' / 'rosbag2_z', seconds=2.3)
            config = Config(stride_frames=50)
            first = run(root, output, config, log=lambda _: None)['bags'][0]
            mtimes = {name: (output / name).stat().st_mtime_ns for name in first['files']}
            write_bag(root / 'walk' / 'rosbag2_a', seconds=2.3)
            second = run(root, output, config, log=lambda _: None)
            self.assertEqual(second['failed_bags'], 0)
            self.assertEqual(second['bags'][1]['status'], 'existing')
            self.assertEqual(second['bags'][1]['files'], first['files'])
            self.assertEqual(mtimes, {name: (output / name).stat().st_mtime_ns for name in mtimes})
            third = run(root, output, config, overwrite=True, log=lambda _: None)
            self.assertEqual(third['total_windows'], 4)
            self.assertTrue(all('__take002__' in name for name in third['bags'][1]['files']))
            self.assertTrue(all(not (output / name).exists() for name in first['files']))
            self.assertEqual(len(list(output.rglob('*.npz'))), 4)

    def test_single_bag_root_keeps_its_directory_name(self):
        with tempfile.TemporaryDirectory() as temp:
            root, output = Path(temp) / 'rosbag2_single_humble', Path(temp) / 'dataset'
            write_bag(root, seconds=1.3)
            report = run(root, output, Config(stride_frames=50), log=lambda _: None)
            self.assertEqual(report['total_windows'], 1)
            record = report['bags'][0]
            self.assertEqual(record['output_relative'], root.name)
            self.assertEqual((output / record['files'][0]).parent, output / root.name)

    def test_mcap_storage(self):
        from rosbags.rosbag2 import StoragePlugin
        with tempfile.TemporaryDirectory() as temp:
            root, output = Path(temp) / 'bags', Path(temp) / 'dataset'
            write_bag(root / 'rosbag2_mcap', storage=StoragePlugin.MCAP)
            report = run(root, output, Config(stride_frames=50), log=lambda _: None)
            self.assertEqual(report['failed_bags'], 0)
            self.assertEqual(report['total_windows'], 5)

    def test_reject_output_inside_source_bag(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / 'bags'
            bag = root / 'rosbag2_sample'
            write_bag(bag)
            with self.assertRaisesRegex(ValueError, 'bag 내부'):
                run(root, bag / 'dataset', Config(), log=lambda _: None)

    def test_cli_bad_root_is_nonzero(self):
        self.assertEqual(main(['/nonexistent/dataset-forming-test-root', '--output', '/tmp/unused-dataset-output']), 2)


if __name__ == '__main__':
    unittest.main()
