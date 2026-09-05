"""Single-window rqt plugin composed from stock rqt_plot widgets."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, FrozenSet, Sequence, Tuple

from .config_loader import load_profile_config
from .models import ImuProfileConfig
from .plot_command_builder import PlotSpec, build_plot_specs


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
    from rosbag2_interfaces.srv import Resume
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
        self._plot_widgets: dict[str, Any] = {}
        self._plot_backend_titles = []
        self._checkboxes: dict[int, Any] = {}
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
        self._on_current_tab_changed(self._tabs.currentIndex())
        self._report_plot_backends()
        self._create_imu_selector(selector_layout)

        context.add_widget(self._widget)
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
            plot_widget._redraw_interval = (
                self._profile.render.hidden_refresh_interval_ms
            )
            plot_widget.setObjectName(f'imuPlot_{definition.key}')
            data_plot = DataPlot(plot_widget)
            data_plot.set_autoscale(x=False)
            data_plot.set_autoscale(
                y=DataPlot.SCALE_EXTEND | DataPlot.SCALE_VISIBLE
            )
            data_plot.set_xlim([0.0, 10.0])
            plot_widget.switch_data_plot_widget(data_plot)
            self._plot_backend_titles.append(data_plot.getTitle())
            self._plot_widgets[definition.key] = plot_widget
            self._tabs.addTab(plot_widget, definition.title)

    def _on_current_tab_changed(self, current_index: int) -> None:
        """Render the visible tab frequently and batch updates for hidden tabs."""
        for tab_index in range(self._tabs.count()):
            plot_widget = self._tabs.widget(tab_index)
            if tab_index == current_index:
                interval_ms = self._profile.render.refresh_interval_ms
            else:
                interval_ms = self._profile.render.hidden_refresh_interval_ms
            plot_widget._redraw_interval = interval_ms

            # Restart only running plots. A user-paused tab must stay paused.
            if plot_widget._rosdata and not plot_widget.pause_button.isChecked():
                plot_widget.enable_timer(True)

    def _report_plot_backends(self) -> None:
        backend_titles = sorted(set(self._plot_backend_titles))
        rendered_titles = ', '.join(backend_titles)
        self._node.get_logger().info(
            'IMU plot backend: '
            f'{rendered_titles}; visible refresh '
            f'{self._profile.render.refresh_interval_ms} ms; hidden refresh '
            f'{self._profile.render.hidden_refresh_interval_ms} ms'
        )
        if backend_titles != [self._PREFERRED_BACKEND_TITLE]:
            self._node.get_logger().warning(
                'PyQtGraph backend is unavailable; rqt_plot selected '
                f'{rendered_titles}, which may use substantially more CPU'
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
        for definition in self._tab_definitions:
            plot_widget = self._plot_widgets[definition.key]
            topics = dict(definition.topics_by_imu)[index]
            for topic in topics:
                subscribed = topic in plot_widget._rosdata
                if enabled and not subscribed:
                    plot_widget.add_topic(topic)
                elif not enabled and subscribed:
                    plot_widget.remove_topic(topic)

    def _selected_indices(self) -> FrozenSet[int]:
        return frozenset(
            index
            for index, checkbox in self._checkboxes.items()
            if checkbox.isChecked()
        )

    def _ensure_selected_topics(self) -> bool:
        """Retry rqt topic setup until every currently selected curve exists."""
        selected = self._selected_indices()
        if not selected:
            return False

        all_ready = True
        for definition in self._tab_definitions:
            plot_widget = self._plot_widgets[definition.key]
            for topic in topics_for_selection(definition, selected):
                if topic not in plot_widget._rosdata:
                    plot_widget.add_topic(topic)
                if topic not in plot_widget._rosdata:
                    all_ready = False
        return all_ready

    def _selected_publishers_are_visible(self) -> bool:
        for plot_widget in self._plot_widgets.values():
            for rosdata in plot_widget._rosdata.values():
                if self._node.count_publishers(rosdata.sub.topic_name) < 1:
                    return False
        return True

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

        if not self._ensure_selected_topics():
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
            or not self._selected_publishers_are_visible()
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
        """Release every subscription owned by the embedded plot widgets."""
        self._startup_timer.stop()
        for plot_widget in self._plot_widgets.values():
            plot_widget.clean_up_subscribers()
