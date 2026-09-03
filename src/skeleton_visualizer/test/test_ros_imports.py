"""Smoke-test ROS runtime imports and launch-description construction."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


HAS_ROS = importlib.util.find_spec('rclpy') is not None
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(HAS_ROS, 'ROS 2 Python packages are not installed')
class RosImportSmokeTest(unittest.TestCase):
    """Catch distribution-specific import failures before deployment."""

    def test_runtime_modules_import(self) -> None:
        import skeleton_visualizer.frame_transformer  # noqa: F401
        import skeleton_visualizer.marker_builder  # noqa: F401
        import skeleton_visualizer.marker_lifecycle  # noqa: F401
        import skeleton_visualizer.node  # noqa: F401

    def test_launch_description_constructs(self) -> None:
        module = self._load_launch_module()
        description = module.generate_launch_description()
        self.assertEqual(len(description.entities), 5)

    def test_live_launch_setup_builds_visualizer_and_static_bridge(self) -> None:
        from launch import LaunchContext

        module = self._load_launch_module()
        module.get_package_share_directory = lambda _name: str(PACKAGE_ROOT)
        context = LaunchContext()
        context.launch_configurations.update(
            {
                'graph_config_file': 'config/profiles/body0_dynamic.yaml',
                'runtime_config_file': 'config/runtime/live.yaml',
                'bag_path': '',
                'rviz': 'false',
            }
        )
        actions = module._launch_setup(context)
        self.assertEqual(len(actions), 2)

    def _load_launch_module(self):
        launch_path = PACKAGE_ROOT / 'launch' / 'skeleton_visualizer.launch.py'
        spec = importlib.util.spec_from_file_location(
            'skeleton_visualizer_launch_test', launch_path
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)  # type: ignore[union-attr]
        module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(module)  # type: ignore[union-attr]
        return module


if __name__ == '__main__':
    unittest.main()
