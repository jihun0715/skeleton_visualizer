"""Validate the shipped RViz display configuration."""

import importlib.util
from pathlib import Path
import unittest


HAS_YAML = importlib.util.find_spec('yaml') is not None
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(HAS_YAML, 'PyYAML is not installed on this host')
class RvizConfigTest(unittest.TestCase):
    """Catch property-name mistakes that silently select RViz defaults."""

    def test_marker_array_subscribes_to_visualizer_output(self) -> None:
        import yaml

        path = PACKAGE_ROOT / 'rviz' / 'skeleton_visualizer.rviz'
        document = yaml.safe_load(path.read_text(encoding='utf-8'))
        displays = document['Visualization Manager']['Displays']
        marker_display = next(
            display
            for display in displays
            if display['Class'] == 'rviz_default_plugins/MarkerArray'
        )

        # RosTopicDisplay names this property exactly "Topic". Unknown keys are
        # ignored by RViz, which otherwise silently uses visualization_marker_array.
        self.assertNotIn('Marker Topic', marker_display)
        self.assertNotIn('Queue Size', marker_display)
        self.assertEqual(
            marker_display['Topic']['Value'],
            '/skeleton_visualizer/markers',
        )


if __name__ == '__main__':
    unittest.main()
