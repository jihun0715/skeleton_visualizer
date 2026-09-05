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
    enable_pyqtgraph_performance,
    replace_plot_snapshot,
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
    def __init__(self, *, paused=False):
        self.pause_button = FakePauseButton(paused)
        self.enable_calls = []

    def enable_timer(self, enabled=True):
        self.enable_calls.append(enabled)


class FakeTabs:
    def __init__(self, widgets, current_index=0):
        self.widgets = widgets
        self.current_index = current_index

    def count(self):
        return len(self.widgets)

    def widget(self, index):
        return self.widgets[index]

    def currentIndex(self):
        return self.current_index


class FakeCheckBox:
    def __init__(self, checked):
        self.checked = checked

    def isChecked(self):
        return self.checked


class FakeDataPlot:
    def __init__(self):
        self.clear_calls = []
        self.update_calls = []
        self.redraw_calls = 0
        self.add_calls = []
        self.remove_calls = []

    def clear_values(self, curve_id):
        self.clear_calls.append(curve_id)

    def update_values(self, curve_id, xs, ys, sort_data=True):
        self.update_calls.append((curve_id, xs, ys, sort_data))

    def redraw(self):
        self.redraw_calls += 1

    def add_curve(self, curve_id, curve_name, xs, ys):
        self.add_calls.append((curve_id, curve_name, xs, ys))

    def remove_curve(self, curve_id):
        self.remove_calls.append(curve_id)


class FakeBuffer:
    def __init__(self, origin, snapshot):
        self.origin = origin
        self.snapshot = snapshot
        self.requested_curve_ids = None

    def snapshot_with_origin(self, curve_ids):
        self.requested_curve_ids = curve_ids
        return self.origin, {
            curve_id: self.snapshot.get(curve_id, ())
            for curve_id in curve_ids
        }


class FakePlotItem:
    def __init__(self):
        self.downsampling_calls = []
        self.clip_calls = []

    def setDownsampling(self, **kwargs):
        self.downsampling_calls.append(kwargs)

    def setClipToView(self, enabled):
        self.clip_calls.append(enabled)


class FakePyQtGraphDataPlot:
    def __init__(self, title='PyQtGraph'):
        self.title = title
        self.plot_item = FakePlotItem()
        plot_widget = type(
            'PlotWidgetBackend',
            (),
            {'getPlotItem': lambda inner_self: self.plot_item},
        )()
        self._data_plot_widget = type(
            'Backend',
            (),
            {'_plot_widget': plot_widget},
        )()

    def getTitle(self):
        return self.title


class RenderingPipelineTest(unittest.TestCase):
    def test_tab_change_stops_every_stock_timer_and_renders_once(self):
        widgets = [FakePlotWidget() for _ in range(3)]
        plugin = object.__new__(ImuVisualizerPlugin)
        plugin._plot_widgets = {
            str(index): widget for index, widget in enumerate(widgets)
        }
        plugin._tabs = FakeTabs(widgets)
        calls = []
        plugin._sync_active_tab_curves = lambda: calls.append('sync')
        plugin._render_active_tab = lambda: calls.append('render')

        plugin._on_current_tab_changed(1)

        self.assertEqual(
            [widget.enable_calls for widget in widgets],
            [[False], [False], [False]],
        )
        self.assertEqual(calls, ['sync', 'render'])

    def test_snapshot_replacement_uses_relative_time_and_never_sorts(self):
        data_plot = FakeDataPlot()

        replace_plot_snapshot(
            data_plot,
            100.0,
            {
                'x': ((100.0, 1.0), (101.5, 2.0)),
                'empty': (),
            },
        )

        self.assertEqual(data_plot.clear_calls, ['x', 'empty'])
        self.assertEqual(
            data_plot.update_calls,
            [('x', [0.0, 1.5], [1.0, 2.0], False)],
        )
        self.assertEqual(data_plot.redraw_calls, 1)

    def test_only_current_tab_receives_a_snapshot(self):
        profile = make_profile((0, 1))
        definitions = build_tab_definitions(profile)
        active_definition = definitions[1]
        active_curves = dict(active_definition.topics_by_imu)[0]
        plots = {definition.key: FakeDataPlot() for definition in definitions}
        widgets = {
            definition.key: FakePlotWidget() for definition in definitions
        }
        sample = {active_curves[0]: ((10.0, 3.0),)}
        plugin = object.__new__(ImuVisualizerPlugin)
        plugin._profile = profile
        plugin._tab_definitions = definitions
        plugin._tabs = FakeTabs(
            list(widgets.values()),
            current_index=1,
        )
        plugin._plot_widgets = widgets
        plugin._data_plots = plots
        plugin._displayed_curves = {
            definition.key: set() for definition in definitions
        }
        plugin._displayed_curves[active_definition.key].update(active_curves)
        plugin._checkboxes = {
            0: FakeCheckBox(True),
            1: FakeCheckBox(False),
        }
        plugin._buffer = FakeBuffer(10.0, sample)

        rendered = plugin._render_active_tab()

        self.assertTrue(rendered)
        self.assertEqual(plugin._buffer.requested_curve_ids, active_curves)
        self.assertEqual(plots[active_definition.key].redraw_calls, 1)
        for definition in definitions:
            if definition is not active_definition:
                self.assertEqual(plots[definition.key].redraw_calls, 0)

    def test_curve_selection_is_materialized_only_in_the_visible_tab(self):
        profile = make_profile((0, 1))
        definitions = build_tab_definitions(profile)
        plots = {definition.key: FakeDataPlot() for definition in definitions}
        plugin = object.__new__(ImuVisualizerPlugin)
        plugin._profile = profile
        plugin._tab_definitions = definitions
        plugin._tabs = FakeTabs(
            [object() for _definition in definitions],
            current_index=2,
        )
        plugin._data_plots = plots
        plugin._displayed_curves = {
            definition.key: set() for definition in definitions
        }
        plugin._checkboxes = {
            0: FakeCheckBox(True),
            1: FakeCheckBox(False),
        }

        desired = plugin._sync_active_tab_curves()

        active = definitions[2]
        self.assertEqual(desired, dict(active.topics_by_imu)[0])
        self.assertEqual(len(plots[active.key].add_calls), 3)
        for definition in definitions:
            if definition is not active:
                self.assertEqual(plots[definition.key].add_calls, [])

    def test_user_paused_active_tab_is_not_rendered(self):
        profile = make_profile((0,))
        definition = build_tab_definitions(profile)[0]
        plugin = object.__new__(ImuVisualizerPlugin)
        plugin._profile = profile
        plugin._tab_definitions = (definition,)
        plugin._tabs = FakeTabs([object()])
        plugin._plot_widgets = {
            definition.key: FakePlotWidget(paused=True)
        }

        self.assertFalse(plugin._render_active_tab())

    def test_pyqtgraph_peak_downsampling_and_clipping_are_enabled(self):
        data_plot = FakePyQtGraphDataPlot()

        enabled = enable_pyqtgraph_performance(data_plot, 8)

        self.assertTrue(enabled)
        self.assertEqual(
            data_plot.plot_item.downsampling_calls,
            [{'ds': 8, 'auto': False, 'mode': 'peak'}],
        )
        self.assertEqual(data_plot.plot_item.clip_calls, [True])
        self.assertFalse(
            enable_pyqtgraph_performance(
                FakePyQtGraphDataPlot(title='MatPlot'),
                8,
            )
        )

    def test_collector_readiness_does_not_depend_on_visible_selection(self):
        plugin = object.__new__(ImuVisualizerPlugin)
        plugin._profile = make_profile((0,))
        plugin._collector = type(
            'Collector',
            (),
            {'subscription_count': 3},
        )()

        self.assertTrue(plugin._collector_is_ready())

    def test_backend_report_warns_only_for_fallback(self):
        plugin = object.__new__(ImuVisualizerPlugin)
        plugin._profile = make_profile((0,))
        plugin._node = FakeNode(FakeLogger())
        plugin._plot_backend_titles = ['PyQtGraph'] * 5
        plugin._downsampling_states = [True] * 5

        plugin._report_plot_backends()

        self.assertEqual(len(plugin._node.logger.info_messages), 1)
        self.assertEqual(plugin._node.logger.warning_messages, [])

        plugin._plot_backend_titles = ['MatPlot'] * 5
        plugin._downsampling_states = [False] * 5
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
        plugin._collector_is_ready = lambda: True
        plugin._source_publishers_are_visible = lambda: True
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
