from contextlib import redirect_stdout, redirect_stderr
import csv
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from skeleton_analyzer import cli
from skeleton_analyzer.config import Config, load_config, validate_config
from skeleton_analyzer.discovery import discover_bags
from skeleton_analyzer.bag_reader import storage_for
from skeleton_analyzer.reports import make_output_directory, write_reports

from test_analysis import analyze, samples


HAS_YAML = importlib.util.find_spec('yaml') is not None
HAS_PLOT = importlib.util.find_spec('matplotlib') is not None


class DiscoveryTests(unittest.TestCase):
    def test_split_bag_is_one_logical_bag(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            bag = root / 'recording'
            bag.mkdir()
            (bag / 'metadata.yaml').touch()
            (bag / 'recording_0.db3').touch()
            (bag / 'recording_1.db3').touch()
            (root / 'standalone.mcap').touch()
            (root / 'unrelated.txt').touch()
            nested = root / 'nested'
            nested.mkdir()
            (nested / 'another.db3').touch()
            self.assertEqual(set(discover_bags(root)), {
                bag, root / 'standalone.mcap', nested / 'another.db3',
            })

    def test_metadata_bag_root_and_nested_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / 'metadata.yaml').touch()
            (root / 'chunks').mkdir()
            (root / 'chunks' / 'part.mcap').touch()
            self.assertEqual(discover_bags(root), [root])

    def test_file_and_directory_symlinks_not_followed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / 'original.db3').touch()
            (root / 'alias.db3').symlink_to(root / 'original.db3')
            (root / 'loop').symlink_to(root, target_is_directory=True)
            self.assertEqual(discover_bags(root), [root / 'original.db3'])

    def test_no_bags(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(discover_bags(Path(directory)), [])


class ConfigValidationTests(unittest.TestCase):
    def test_path_and_units_without_ros_or_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config_path = root / 'analyzer.yaml'
            for unit, scale in (('meter', 1), ('millimeter', 0.001)):
                result = validate_config({'bag_root': '.', 'input_position_unit': unit}, config_path)
                self.assertEqual(result.bag_root, root)
                self.assertEqual(result.scale_to_meters, scale)

    def test_invalid_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'analyzer.yaml'
            for data in (None, [], {}, {'bag_root': ''}, {'bag_root': 123},
                         {'bag_root': 'missing'}, {'bag_root': '.', 'input_position_unit': 'feet'},
                         {'bag_root': '.', 'typo': True}):
                with self.subTest(data=data), self.assertRaises(ValueError):
                    validate_config(data, path)


@unittest.skipUnless(HAS_YAML, 'PyYAML not installed in this test environment')
class ConfigTests(unittest.TestCase):
    def test_relative_path_and_units(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'bags').mkdir()
            config = root / 'analyzer.yaml'
            config.write_text('bag_root: bags\ninput_position_unit: meter\n', encoding='utf-8')
            result = load_config(config)
            self.assertEqual(result.bag_root, (root / 'bags').resolve())
            self.assertEqual(result.scale_to_meters, 1)
            config.write_text('bag_root: bags\n', encoding='utf-8')
            self.assertEqual(load_config(config).scale_to_meters, 0.001)

    def test_invalid_config(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / 'analyzer.yaml'
            for content in (
                '', '[]', 'bag_root: ""', 'bag_root: 123', 'bag_root: missing',
                'bag_root: .\ninput_position_unit: feet', 'bag_root: .\nextra: 1',
            ):
                config.write_text(content, encoding='utf-8')
                with self.subTest(content=content), self.assertRaises(ValueError):
                    load_config(config)

    def test_compressed_rosbag_refused_without_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = root / 'metadata.yaml'
            content = ('rosbag2_bagfile_information:\n'
                       '  storage_identifier: sqlite3\n  compression_mode: file\n')
            metadata.write_text(content, encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '압축'):
                storage_for(root)
            self.assertEqual(metadata.read_text(encoding='utf-8'), content)
            self.assertEqual(list(root.iterdir()), [metadata])


@unittest.skipUnless(HAS_PLOT, 'Matplotlib not installed in this test environment')
class ReportTests(unittest.TestCase):
    def test_tables_json_and_headless_png(self):
        report = analyze(samples(indices=[i for i in range(101) if i != 40]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = make_output_directory(root)
            write_reports(output, Config(root), [report])
            self.assertEqual((output / 'dropout_map.png').read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
            with (output / 'topic_summary.csv').open(encoding='utf-8-sig') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(float(rows[0]['normal_percent']), 99)
            document = json.loads((output / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(document['config']['output_position_unit'], 'meter')
            self.assertEqual(document['bags'][0]['events'][0]['x_m'], 1)
            self.assertEqual(len(list(output.iterdir())), 7)

    def test_empty_results_still_produce_map_and_csv_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_reports(output, Config(output), [analyze()])
            self.assertTrue((output / 'dropout_map.png').is_file())
            with (output / 'dropout_events.csv').open(encoding='utf-8-sig') as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(list(reader), [])
                self.assertIn('position_method', reader.fieldnames)


class CliTests(unittest.TestCase):
    def test_bad_bag_does_not_stop_remaining_bags(self):
        paths = [Path('/bags/bad'), Path('/bags/good')]
        good_report = analyze(samples())
        with tempfile.TemporaryDirectory() as directory:
            config = Config(Path(directory))
            with patch.object(cli, 'load_config', return_value=config), \
                    patch.object(cli, 'discover_bags', return_value=paths), \
                    patch.object(cli, 'check_runtime'), \
                    patch.object(cli, 'read_bag', side_effect=[ValueError('broken'), object()]), \
                    patch.object(cli, 'analyze_bag', return_value=good_report), \
                    patch.object(cli, 'write_reports') as reports, \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                if not HAS_PLOT:
                    self.skipTest('Matplotlib needed for CLI preflight')
                self.assertEqual(cli.run(Path('config.yaml'), Path(directory)), 1)
                saved = reports.call_args.args[2]
                self.assertEqual([row['status'] for row in saved], ['error', 'ok'])

    def test_config_error_reported_cleanly(self):
        with patch.object(cli, 'run', side_effect=ValueError('bad config')), \
                redirect_stderr(io.StringIO()) as output:
            self.assertEqual(cli.main(['--config', 'bad', '--output-dir', 'logs']), 2)
        self.assertIn('bad config', output.getvalue())

    def test_no_bags_fails_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'should_not_exist'
            with patch.object(cli, 'load_config', return_value=Config(Path(directory))):
                with self.assertRaisesRegex(ValueError, 'bag을 찾지'):
                    cli.run(Path('config.yaml'), output)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
