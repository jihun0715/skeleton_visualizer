"""Pure model tests for the single-window IMU dashboard plugin."""

from pathlib import Path
import unittest
from xml.etree import ElementTree

from imu_visualizer.plot_command_builder import build_plot_specs
import imu_visualizer.rqt_plugin as plugin_module
from imu_visualizer.rqt_plugin import (
    ImuVisualizerPlugin,
    build_imu_group_curves,
    build_tab_definitions,
    default_selection,
    topics_for_selection,
)
from imu_visualizer.validation import parse_profile_config


SOURCE = Path('/tmp/imu_visualizer_rqt_plugin_test.yaml')


def make_profile(indices, **plot_overrides):
    """Build a profile without depending on PyYAML or a ROS installation."""
    plots = {
        'orientation': True,
        'angular_velocity': True,
        'linear_acceleration': True,
        'magnetic_field': True,
        'battery_voltage': True,
    }
    plots.update(plot_overrides)
    return parse_profile_config(
        {
            'schema_version': 1,
            'profile_name': 'dashboard_test',
            'imu_indices': list(indices),
            'topic_prefix': '/ebimu/imu_{index}',
            'plots': plots,
        },
        SOURCE,
    )


class DashboardModelTest(unittest.TestCase):
    def test_curves_are_partitioned_by_imu_and_logical_group(self) -> None:
        profile = make_profile(range(9))

        mapping = build_imu_group_curves(profile, build_plot_specs(profile))

        self.assertEqual(tuple(mapping), tuple(range(9)))
        self.assertEqual(
            tuple(mapping[0]),
            (
                'orientation',
                'angular_velocity',
                'linear_acceleration',
                'magnetic_field',
                'battery_voltage',
            ),
        )
        self.assertEqual(
            [len(curves) for curves in mapping[0].values()],
            [4, 3, 3, 3, 1],
        )
        self.assertEqual(
            mapping[0]['orientation'],
            (
                '/ebimu/imu_0/data/orientation/x',
                '/ebimu/imu_0/data/orientation/y',
                '/ebimu/imu_0/data/orientation/z',
                '/ebimu/imu_0/data/orientation/w',
            ),
        )
        self.assertEqual(
            mapping[8]['battery_voltage'],
            ('/ebimu/imu_8/battery/voltage',),
        )

    def test_disabled_groups_are_omitted_without_crossing_imu_boundaries(self) -> None:
        profile = make_profile(
            (8, 3),
            orientation=False,
            magnetic_field=False,
            battery_voltage=False,
        )

        mapping = build_imu_group_curves(profile, build_plot_specs(profile))

        self.assertEqual(tuple(mapping), (8, 3))
        self.assertEqual(
            tuple(mapping[8]),
            ('angular_velocity', 'linear_acceleration'),
        )
        for imu_index, groups in mapping.items():
            expected_prefix = f'/ebimu/imu_{imu_index}/'
            self.assertTrue(
                all(
                    curve.startswith(expected_prefix)
                    for curves in groups.values()
                    for curve in curves
                )
            )

    def test_default_selection_is_only_the_first_configured_imu(self) -> None:
        profile = make_profile((8, 3))

        self.assertEqual(default_selection(profile), (8,))

    def test_tabs_have_independent_selected_imu_curve_sets(self) -> None:
        profile = make_profile((0, 4))

        tabs = build_tab_definitions(profile)

        self.assertEqual(
            [tab.key for tab in tabs],
            [
                'orientation',
                'angular_velocity',
                'linear_acceleration',
                'magnetic_field',
                'battery_voltage',
            ],
        )
        self.assertEqual(
            topics_for_selection(tabs[0], frozenset({4})),
            (
                '/ebimu/imu_4/data/orientation/x',
                '/ebimu/imu_4/data/orientation/y',
                '/ebimu/imu_4/data/orientation/z',
                '/ebimu/imu_4/data/orientation/w',
            ),
        )

    def test_rqt_manifest_registers_exactly_one_dashboard_plugin(self) -> None:
        package_root = Path(__file__).resolve().parents[1]
        plugin_root = ElementTree.parse(package_root / 'plugin.xml').getroot()
        classes = plugin_root.findall('class')

        self.assertEqual(len(classes), 1)
        self.assertEqual(
            classes[0].attrib,
            {
                'name': 'imu_visualizer/ImuVisualizer',
                'type': 'imu_visualizer.rqt_plugin.ImuVisualizerPlugin',
                'base_class_type': 'rqt_gui_py::Plugin',
            },
        )

        package_root_xml = ElementTree.parse(
            package_root / 'package.xml'
        ).getroot()
        registration = package_root_xml.find('./export/rqt_gui')
        self.assertIsNotNone(registration)
        self.assertEqual(registration.attrib['plugin'], '${prefix}/plugin.xml')
        dependencies = {
            element.text for element in package_root_xml.findall('exec_depend')
        }
        self.assertIn('python3-pyqtgraph', dependencies)


class FakeTimer:
    def __init__(self):
        self.stop_calls = 0

    def stop(self):
        self.stop_calls += 1


class FakeLogger:
    def __init__(self):
        self.info_messages = []
        self.warning_messages = []

    def info(self, message):
        self.info_messages.append(message)

    def warning(self, message):
        self.warning_messages.append(message)


class FakeFuture:
    def __init__(self, result=None, error=None):
        self.complete = False
        self.response = result
        self.error = error

    def done(self):
        return self.complete

    def result(self):
        if self.error is not None:
            raise self.error
        return self.response


class FakeResumeClient:
    def __init__(self, futures):
        self.futures = list(futures)
        self.call_count = 0

    def service_is_ready(self):
        return True

    def call_async(self, request):
        del request
        future = self.futures[self.call_count]
        self.call_count += 1
        return future


class FakeNode:
    def __init__(self, logger):
        self.logger = logger

    def get_logger(self):
        return self.logger


class FakePauseButton:
    def __init__(self, paused=False):
        self.paused = paused

    def isChecked(self):
        return self.paused


class FakePlotWidget:
    def __init__(self, *, subscribed=True, paused=False):
        self._redraw_interval = 40
        self._rosdata = {'curve': object()} if subscribed else {}
        self.pause_button = FakePauseButton(paused)
        self.enable_calls = []

    def enable_timer(self, enabled=True):
        self.enable_calls.append(enabled)


class FakeTabs:
    def __init__(self, widgets):
        self.widgets = widgets

    def count(self):
        return len(self.widgets)

    def widget(self, index):
        return self.widgets[index]


class RefreshSchedulingTest(unittest.TestCase):
    def test_current_tab_is_fast_and_hidden_tabs_batch_updates(self):
        widgets = [FakePlotWidget() for _ in range(3)]
        plugin = object.__new__(ImuVisualizerPlugin)
        plugin._profile = make_profile((0,))
        plugin._tabs = FakeTabs(widgets)

        plugin._on_current_tab_changed(1)

        self.assertEqual(
            [widget._redraw_interval for widget in widgets],
            [1000, 100, 1000],
        )
        self.assertEqual(
            [widget.enable_calls for widget in widgets],
            [[True], [True], [True]],
        )

    def test_empty_or_user_paused_tabs_are_not_restarted(self):
        widgets = [
            FakePlotWidget(subscribed=False),
            FakePlotWidget(paused=True),
        ]
        plugin = object.__new__(ImuVisualizerPlugin)
        plugin._profile = make_profile((0,))
        plugin._tabs = FakeTabs(widgets)

        plugin._on_current_tab_changed(0)

        self.assertEqual([widget.enable_calls for widget in widgets], [[], []])

    def test_backend_report_warns_only_for_fallback(self):
        plugin = object.__new__(ImuVisualizerPlugin)
        plugin._profile = make_profile((0,))
        plugin._node = FakeNode(FakeLogger())
        plugin._plot_backend_titles = ['PyQtGraph'] * 5

        plugin._report_plot_backends()

        self.assertEqual(len(plugin._node.logger.info_messages), 1)
        self.assertEqual(plugin._node.logger.warning_messages, [])

        plugin._plot_backend_titles = ['MatPlot'] * 5
        plugin._report_plot_backends()

        self.assertEqual(len(plugin._node.logger.warning_messages), 1)
        self.assertIn('MatPlot', plugin._node.logger.warning_messages[0])


class ManagedBagStartupTest(unittest.TestCase):
    def setUp(self):
        self.original_resume = getattr(plugin_module, 'Resume', None)

        class FakeResume:
            class Request:
                pass

        plugin_module.Resume = FakeResume

    def tearDown(self):
        if self.original_resume is None:
            delattr(plugin_module, 'Resume')
        else:
            plugin_module.Resume = self.original_resume

    def make_plugin(self, futures):
        plugin = object.__new__(ImuVisualizerPlugin)
        plugin._resume_managed_bag = True
        plugin._resume_client = FakeResumeClient(futures)
        plugin._resume_future = None
        plugin._ready_poll_count = 0
        plugin._startup_timer = FakeTimer()
        plugin._ensure_selected_topics = lambda: True
        plugin._selected_publishers_are_visible = lambda: True
        plugin._node = FakeNode(FakeLogger())
        return plugin

    def test_resume_is_called_once_after_five_stable_polls(self):
        future = FakeFuture(result=object())
        plugin = self.make_plugin([future])

        for _ in range(plugin._READY_POLLS_BEFORE_RESUME):
            plugin._complete_startup()

        self.assertEqual(plugin._resume_client.call_count, 1)
        self.assertEqual(plugin._startup_timer.stop_calls, 0)

        future.complete = True
        plugin._complete_startup()

        self.assertEqual(plugin._startup_timer.stop_calls, 1)
        self.assertEqual(len(plugin._node.logger.info_messages), 1)

    def test_failed_resume_response_is_retried(self):
        failed = FakeFuture(error=RuntimeError('service disappeared'))
        succeeded = FakeFuture(result=object())
        plugin = self.make_plugin([failed, succeeded])

        for _ in range(plugin._READY_POLLS_BEFORE_RESUME):
            plugin._complete_startup()
        failed.complete = True
        plugin._complete_startup()

        self.assertIsNone(plugin._resume_future)
        self.assertEqual(plugin._startup_timer.stop_calls, 0)
        self.assertEqual(len(plugin._node.logger.warning_messages), 1)

        for _ in range(plugin._READY_POLLS_BEFORE_RESUME):
            plugin._complete_startup()

        self.assertEqual(plugin._resume_client.call_count, 2)


if __name__ == '__main__':
    unittest.main()
