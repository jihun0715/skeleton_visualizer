"""File-boundary tests for the YAML loader."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

from skeleton_visualizer.config_loader import load_graph_config
from skeleton_visualizer.validation import ConfigError


HAS_YAML = importlib.util.find_spec('yaml') is not None


class LoaderDependencyTest(unittest.TestCase):
    @unittest.skipIf(HAS_YAML, 'only applicable without PyYAML')
    def test_missing_pyyaml_has_clear_error(self) -> None:
        with self.assertRaises(ConfigError) as caught:
            load_graph_config('/tmp/not-needed.yaml')
        self.assertEqual(caught.exception.key, '$')
        self.assertIn('PyYAML is required', str(caught.exception))


@unittest.skipUnless(HAS_YAML, 'PyYAML is not installed on this host')
class LoaderWithYamlTest(unittest.TestCase):
    def test_invalid_yaml_reports_line_and_root_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'broken.yaml'
            path.write_text('root: [unterminated\n', encoding='utf-8')
            with self.assertRaises(ConfigError) as caught:
                load_graph_config(path)
            self.assertEqual(caught.exception.key, '$')
            self.assertIn('line', str(caught.exception))

    def test_empty_yaml_reports_root_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'empty.yaml'
            path.write_text('', encoding='utf-8')
            with self.assertRaises(ConfigError) as caught:
                load_graph_config(path)
            self.assertEqual(caught.exception.key, '$')
            self.assertIn('empty', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
