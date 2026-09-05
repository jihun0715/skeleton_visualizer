"""Single-window rqt plugin with shared IMU subscriptions."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, FrozenSet, Mapping, Optional, Sequence, Tuple

from .config_loader import load_profile_config
from .models import ImuProfileConfig
from .plot_command_builder import PlotSpec, build_plot_specs, required_topics
from .series_buffer import Sample, TimeSeriesRingBuffer
from .shared_collector import SharedTopicCollector


@dataclass(frozen=True)
class TabDefinition:
    """Pure description of one plot tab and its topics per IMU."""

    key: str
    title: str
    topics_by_imu: Tuple[Tuple[int, Tuple[str, ...]], ...]


_TAB_TITLES = {
    'orientation': 'Orientation',
    'angular_velocity': 'Angular velocity',
    'linear_acceleration': 'Linear acceleration',
    'magnetic_field': 'Magnetic field',
    'battery_voltage': 'Battery voltage',
}


def build_imu_group_curves(
    profile: ImuProfileConfig,
    plot_specs: Sequence[PlotSpec],
) -> dict[int, dict[str, Tuple[str, ...]]]:
    """Partition configured curves by IMU first and logical group second."""
    imu_count = len(profile.imu_indices)
    mapping: dict[int, dict[str, Tuple[str, ...]]] = {
        index: {} for index in profile.imu_indices
    }
    for spec in plot_specs:
        if len(spec.curves) % imu_count != 0:
            raise ValueError(
                f'plot group {spec.key!r} cannot be divided among configured IMUs'
            )
        curves_per_imu = len(spec.curves) // imu_count
        for position, index in enumerate(profile.imu_indices):
            mapping[index][spec.key] = spec.curves[
                position * curves_per_imu:(position + 1) * curves_per_imu
            ]
    return mapping


def default_selection(profile: ImuProfileConfig) -> Tuple[int, ...]:
    """Select only the first configured IMU for an initially readable view."""
    return profile.imu_indices[:1]


def build_tab_definitions(
    profile: ImuProfileConfig,
) -> Tuple[TabDefinition, ...]:
    """Map enabled plot groups to deterministic per-IMU topic bundles."""
    plot_specs = build_plot_specs(profile)
    grouped_curves = build_imu_group_curves(profile, plot_specs)
    definitions = []
    for spec in plot_specs:
        topics_by_imu = tuple(
            (index, grouped_curves[index][spec.key])
            for index in profile.imu_indices
        )
        definitions.append(
            TabDefinition(
                key=spec.key,
                title=_TAB_TITLES[spec.key],
                topics_by_imu=topics_by_imu,
            )
        )
    return tuple(definitions)


def topics_for_selection(
    tab: TabDefinition,
    selected_indices: FrozenSet[int],
) -> Tuple[str, ...]:
    """Return topics for selected IMUs while preserving profile order."""
    return tuple(
        topic
        for index, topics in tab.topics_by_imu
        if index in selected_indices
        for topic in topics
    )


def replace_plot_snapshot(
    data_plot: Any,
    origin_timestamp: Optional[float],
    curves: Mapping[str, Tuple[Sample, ...]],
) -> None:
    """Replace bounded curve data without rqt_plot's full-array argsort."""
    for curve_id, samples in curves.items():
        data_plot.clear_values(curve_id)
        if origin_timestamp is None or not samples:
            continue
        values_x = []
        values_y = []
        for timestamp, value in samples:
            values_x.append(timestamp - origin_timestamp)
            values_y.append(value)
        data_plot.update_values(
            curve_id,
            values_x,
            values_y,
            sort_data=False,
        )
    data_plot.redraw()


def enable_pyqtgraph_performance(
    data_plot: Any,
    downsampling_factor: int,
) -> bool:
    """Enable configured peak downsampling on Humble's PyQtGraph backend."""
    if data_plot.getTitle() != 'PyQtGraph':
        return False
    try:
        backend = data_plot._data_plot_widget
        plot_item = backend._plot_widget.getPlotItem()
        plot_item.setDownsampling(
            ds=downsampling_factor,
            auto=False,
            mode='peak',
        )
        plot_item.setClipToView(True)
    except (AttributeError, RuntimeError, TypeError):
        return False
    return True


# Keep the deterministic helpers above importable on development hosts that do
# not have ROS 2 or Qt installed.
try:
    from python_qt_binding.QtCore import QTimer
    from python_qt_binding.QtWidgets import (
        QCheckBox,
        QHBoxLayout,
        QLabel,
        QTabWidget,
        QVBoxLayout,
        QWidget,
    )
    from rqt_gui_py.plugin import Plugin
    from rqt_plot.data_plot import DataPlot
    from rqt_plot.plot_widget import PlotWidget
    from rclpy.qos import (
        QoSDurabilityPolicy,
        QoSProfile,
        QoSReliabilityPolicy,
    )
    from rosbag2_interfaces.srv import Resume
    from sensor_msgs.msg import BatteryState, Imu, MagneticField
except ImportError as exc:  # pragma: no cover - exercised only off the ROS host.
    _GUI_IMPORT_ERROR = exc
    Plugin = object  # type: ignore[assignment,misc]
else:
    _GUI_IMPORT_ERROR = None


class ImuVisualizerPlugin(Plugin):  # type: ignore[misc]
    """Show configured IMU signals in tabs inside one rqt window."""

    _PROFILE_PARAMETER = 'profile_config_file'
    _RESUME_BAG_PARAMETER = 'resume_managed_bag'
    _RESUME_SERVICE = '/rosbag2_player/resume'
    _STARTUP_POLL_MS = 200
    _READY_POLLS_BEFORE_RESUME = 5
    _PREFERRED_BACKEND_TITLE = 'PyQtGraph'

    def __init__(self, context: Any) -> None:
        if _GUI_IMPORT_ERROR is not None:
            raise RuntimeError(
                'IMU Visualizer requires ROS 2 rqt and python_qt_binding'
            ) from _GUI_IMPORT_ERROR

        super().__init__(context)
        self.setObjectName('ImuVisualizerPlugin')
        self._node = context.node
        self._resume_managed_bag = self._read_resume_managed_bag()
        self._profile = self._load_profile()
        self._tab_definitions = build_tab_definitions(self._profile)
        self._buffer = TimeSeriesRingBuffer(
            history_seconds=self._profile.render.history_seconds
        )
        self._plot_widgets: dict[str, Any] = {}
        self._data_plots: dict[str, Any] = {}
        self._displayed_curves: dict[str, set[str]] = {}
        self._plot_backend_titles = []
        self._downsampling_states = []
        self._checkboxes: dict[int, Any] = {}
        self._collector = None
        self._resume_client = None
        self._resume_future = None
        self._ready_poll_count = 0

        self._widget = QWidget()
        self._widget.setObjectName('ImuVisualizer')
        self._widget.setWindowTitle('IMU Visualizer')
        root_layout = QVBoxLayout(self._widget)

        selector_layout = QHBoxLayout()
        selector_layout.addWidget(QLabel('IMUs:'))
        root_layout.addLayout(selector_layout)

        self._tabs = QTabWidget()
        self._tabs.setObjectName('imuPlotTabs')
        root_layout.addWidget(self._tabs)
        self._create_plot_tabs()
        self._tabs.currentChanged.connect(self._on_current_tab_changed)
        self._create_imu_selector(selector_layout)

        self._collector = SharedTopicCollector(
            node=self._node,
            profile=self._profile,
            buffer=self._buffer,
            message_types_by_type_name={
                'sensor_msgs/msg/Imu': Imu,
                'sensor_msgs/msg/MagneticField': MagneticField,
                'sensor_msgs/msg/BatteryState': BatteryState,
            },
            qos_factory=self._subscription_qos,
            receipt_time=self._receipt_time,
            warn=self._node.get_logger().warning,
        )
        self._on_current_tab_changed(self._tabs.currentIndex())
        self._report_plot_backends()

        context.add_widget(self._widget)
        self._render_timer = QTimer(self._widget)
        self._render_timer.timeout.connect(self._render_active_tab)
        self._render_timer.start(self._profile.render.refresh_interval_ms)
        self._startup_timer = QTimer(self._widget)
        self._startup_timer.timeout.connect(self._complete_startup)
        self._startup_timer.start(self._STARTUP_POLL_MS)

    def _read_resume_managed_bag(self) -> bool:
        if not self._node.has_parameter(self._RESUME_BAG_PARAMETER):
            self._node.declare_parameter(self._RESUME_BAG_PARAMETER, False)
        value = self._node.get_parameter(self._RESUME_BAG_PARAMETER).value
        if type(value) is not bool:
            raise RuntimeError(
                f'ROS parameter {self._RESUME_BAG_PARAMETER!r} must be boolean'
            )
        return value

    def _load_profile(self) -> ImuProfileConfig:
        if not self._node.has_parameter(self._PROFILE_PARAMETER):
            self._node.declare_parameter(self._PROFILE_PARAMETER, '')
        value = self._node.get_parameter(self._PROFILE_PARAMETER).value
        if not isinstance(value, str) or not value.strip():
            raise RuntimeError(
                f'ROS parameter {self._PROFILE_PARAMETER!r} must be set'
            )

        path = Path(value.strip()).expanduser()
        if not path.is_absolute():
            raise RuntimeError(
                f'ROS parameter {self._PROFILE_PARAMETER!r} must be an absolute path'
            )
        return load_profile_config(path)

    def _create_plot_tabs(self) -> None:
        for definition in self._tab_definitions:
            plot_widget = PlotWidget(
                self._node,
                initial_topics=(),
                start_paused=False,
            )
            plot_widget.setObjectName(f'imuPlot_{definition.key}')
            data_plot = DataPlot(plot_widget)
            data_plot.set_autoscale(x=False)
            data_plot.set_autoscale(
                y=DataPlot.SCALE_EXTEND | DataPlot.SCALE_VISIBLE
            )
            data_plot.set_xlim([0.0, self._profile.render.history_seconds])
            plot_widget.switch_data_plot_widget(data_plot)
            plot_widget.enable_timer(False)
            plot_widget.topic_edit.setVisible(False)
            plot_widget.subscribe_topic_button.setVisible(False)
            plot_widget.remove_topic_button.setVisible(False)
            plot_widget.setAcceptDrops(False)
            data_plot.setAcceptDrops(False)
            # PlotWidget's stock clicked slot controls its own per-widget
            # timer. This later connection always stops that unused timer.
            plot_widget.pause_button.clicked.connect(
                lambda _checked, widget=plot_widget: widget.enable_timer(False)
            )
            plot_widget.clear_button.clicked.connect(
                lambda _checked=False, key=definition.key: self._clear_tab(key)
            )
            self._plot_backend_titles.append(data_plot.getTitle())
            self._downsampling_states.append(
                enable_pyqtgraph_performance(
                    data_plot,
                    self._profile.render.downsampling_factor,
                )
            )
            self._plot_widgets[definition.key] = plot_widget
            self._data_plots[definition.key] = data_plot
            self._displayed_curves[definition.key] = set()
            self._tabs.addTab(plot_widget, definition.title)

    def _on_current_tab_changed(self, current_index: int) -> None:
        """Materialize and redraw only the tab that has become visible."""
        del current_index
        for plot_widget in self._plot_widgets.values():
            plot_widget.enable_timer(False)
        self._sync_active_tab_curves()
        self._render_active_tab()

    def _report_plot_backends(self) -> None:
        backend_titles = sorted(set(self._plot_backend_titles))
        rendered_titles = ', '.join(backend_titles)
        self._node.get_logger().info(
            'IMU plot backend: '
            f'{rendered_titles}; shared source subscribers: '
            f'{len(required_topics(self._profile))}; history: '
            f'{self._profile.render.history_seconds:g} s; active refresh: '
            f'{self._profile.render.refresh_interval_ms} ms; '
            f'downsampling factor: '
            f'{self._profile.render.downsampling_factor}; '
            'hidden rendering: disabled'
        )
        if backend_titles != [self._PREFERRED_BACKEND_TITLE]:
            self._node.get_logger().warning(
                'PyQtGraph backend is unavailable; rqt_plot selected '
                f'{rendered_titles}, which may use substantially more CPU'
            )
        elif not all(self._downsampling_states):
            self._node.get_logger().warning(
                'PyQtGraph downsampling could not be enabled for every tab; '
                'the installed rqt_plot or PyQtGraph API may be incompatible'
            )

    def _create_imu_selector(self, selector_layout: Any) -> None:
        for index in self._profile.imu_indices:
            checkbox = QCheckBox(f'IMU {index}')
            checkbox.setObjectName(f'imuSelector_{index}')
            checkbox.toggled.connect(
                lambda checked, imu_index=index: self._set_imu_enabled(
                    imu_index, checked
                )
            )
            self._checkboxes[index] = checkbox
            selector_layout.addWidget(checkbox)
        selector_layout.addStretch(1)

        # Keep the initial view readable; users can opt into comparisons.
        self._checkboxes[default_selection(self._profile)[0]].setChecked(True)

    def _set_imu_enabled(self, index: int, enabled: bool) -> None:
        del index, enabled
        self._sync_active_tab_curves()
        self._render_active_tab()

    def _selected_indices(self) -> FrozenSet[int]:
        return frozenset(
            index
            for index, checkbox in self._checkboxes.items()
            if checkbox.isChecked()
        )

    def _collector_is_ready(self) -> bool:
        """Confirm the shared raw-topic collector is fully constructed."""
        return self._collector is not None and (
            self._collector.subscription_count
            == len(required_topics(self._profile))
        )

    def _source_publishers_are_visible(self) -> bool:
        topics = self._collector.source_topics_for_indices(
            self._profile.imu_indices
        )
        return all(self._node.count_publishers(topic) > 0 for topic in topics)

    def _active_tab_definition(self) -> Optional[TabDefinition]:
        index = self._tabs.currentIndex()
        if index < 0 or index >= len(self._tab_definitions):
            return None
        return self._tab_definitions[index]

    def _sync_active_tab_curves(self) -> Tuple[str, ...]:
        definition = self._active_tab_definition()
        if definition is None:
            return ()

        desired = topics_for_selection(
            definition,
            self._selected_indices(),
        )
        desired_set = set(desired)
        displayed = self._displayed_curves[definition.key]
        data_plot = self._data_plots[definition.key]

        for curve_id in tuple(displayed):
            if curve_id not in desired_set:
                data_plot.remove_curve(curve_id)
                displayed.remove(curve_id)
        for curve_id in desired:
            if curve_id not in displayed:
                data_plot.add_curve(curve_id, curve_id, (), ())
                displayed.add(curve_id)
        return desired

    def _render_active_tab(self) -> bool:
        """Copy one bounded snapshot into the currently visible plot only."""
        definition = self._active_tab_definition()
        if definition is None:
            return False
        plot_widget = self._plot_widgets[definition.key]
        if plot_widget.pause_button.isChecked():
            return False

        curve_ids = tuple(
            curve_id
            for curve_id in topics_for_selection(
                definition,
                self._selected_indices(),
            )
            if curve_id in self._displayed_curves[definition.key]
        )
        origin, snapshot = self._buffer.snapshot_with_origin(curve_ids)
        replace_plot_snapshot(
            self._data_plots[definition.key],
            origin,
            snapshot,
        )
        return True

    def _clear_tab(self, key: str) -> None:
        """Clear retained and displayed samples for one physical quantity."""
        curve_ids = tuple(self._displayed_curves[key])
        self._buffer.clear(curve_ids)
        data_plot = self._data_plots[key]
        for curve_id in curve_ids:
            data_plot.clear_values(curve_id)
        data_plot.redraw()

    def _receipt_time(self) -> float:
        return self._node.get_clock().now().nanoseconds * 1.0e-9

    def _subscription_qos(self, topic_name: str) -> Any:
        """Match the QoS fallback policy used by ROS 2 Humble rqt_plot."""
        qos_profile = QoSProfile(depth=10)
        publishers = self._node.get_publishers_info_by_topic(topic_name)
        if not publishers:
            return qos_profile

        if all(
            info.qos_profile.reliability
            == QoSReliabilityPolicy.RELIABLE
            for info in publishers
        ):
            qos_profile.reliability = QoSReliabilityPolicy.RELIABLE
        else:
            qos_profile.reliability = QoSReliabilityPolicy.BEST_EFFORT

        if all(
            info.qos_profile.durability
            == QoSDurabilityPolicy.TRANSIENT_LOCAL
            for info in publishers
        ):
            qos_profile.durability = QoSDurabilityPolicy.TRANSIENT_LOCAL
        else:
            qos_profile.durability = QoSDurabilityPolicy.VOLATILE
        return qos_profile

    def _complete_startup(self) -> None:
        """Finish initial subscriptions, then safely release managed playback."""
        if self._resume_future is not None:
            if not self._resume_future.done():
                return
            try:
                self._resume_future.result()
            except Exception as exc:  # pragma: no cover - needs live ROS failure.
                self._node.get_logger().warning(
                    'failed to resume managed rosbag playback; retrying: '
                    f'{exc}'
                )
                self._resume_future = None
                self._ready_poll_count = 0
                return

            self._startup_timer.stop()
            self._node.get_logger().info(
                'managed rosbag playback resumed after rqt plots became ready'
            )
            return

        if not self._collector_is_ready():
            self._ready_poll_count = 0
            return
        if not self._resume_managed_bag:
            self._startup_timer.stop()
            return

        if self._resume_client is None:
            self._resume_client = self._node.create_client(
                Resume,
                self._RESUME_SERVICE,
            )
        if (
            not self._resume_client.service_is_ready()
            or not self._source_publishers_are_visible()
        ):
            self._ready_poll_count = 0
            return

        self._ready_poll_count += 1
        if self._ready_poll_count < self._READY_POLLS_BEFORE_RESUME:
            return

        try:
            self._resume_future = self._resume_client.call_async(
                Resume.Request()
            )
        except Exception as exc:  # pragma: no cover - needs live ROS failure.
            self._node.get_logger().warning(
                'could not call managed rosbag resume service; retrying: '
                f'{exc}'
            )
            self._resume_future = None
            self._ready_poll_count = 0

    def shutdown_plugin(self) -> None:
        """Stop both GUI timers and release all shared subscriptions."""
        self._startup_timer.stop()
        self._render_timer.stop()
        if self._collector is not None:
            self._collector.close()
        for plot_widget in self._plot_widgets.values():
            plot_widget.enable_timer(False)
