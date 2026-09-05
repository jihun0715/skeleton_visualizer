#include "imu_visualizer/main_window.hpp"

#include "imu_visualizer/time_series_plot_widget.hpp"
#include "imu_visualizer/topic_layout.hpp"

#include <QCheckBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QStatusBar>
#include <QTabWidget>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidget>

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>

namespace imu_visualizer
{

MainWindow::MainWindow(
  const ProfileConfig & profile,
  std::shared_ptr<TimeSeriesRingBuffer> buffer,
  std::size_t source_subscription_count,
  QWidget * parent)
: QMainWindow(parent),
  profile_(profile),
  buffer_(std::move(buffer)),
  source_subscription_count_(source_subscription_count)
{
  if (!buffer_) {
    throw std::invalid_argument("buffer must not be null");
  }

  setWindowTitle(QStringLiteral("IMU Visualizer"));
  resize(1400, 820);
  setMinimumSize(760, 480);

  central_widget_ = new QWidget(this);
  auto * root_layout = new QVBoxLayout(central_widget_);
  root_layout->setContentsMargins(8, 8, 8, 6);
  root_layout->setSpacing(6);

  auto * selector_row = new QWidget(central_widget_);
  selector_row->setObjectName(QStringLiteral("imuSelectorRow"));
  auto * selector_layout = new QHBoxLayout(selector_row);
  selector_layout->setContentsMargins(4, 2, 4, 2);
  selector_layout->addWidget(new QLabel(QStringLiteral("IMUs:"), selector_row));
  for (const int index : profile_.imu_indices) {
    auto * checkbox = new QCheckBox(
      QStringLiteral("IMU %1").arg(index), selector_row);
    checkbox->setObjectName(QStringLiteral("imuSelector_%1").arg(index));
    selector_layout->addWidget(checkbox);
    selectors_.push_back(ImuSelector{index, checkbox});
    QObject::connect(
      checkbox, &QCheckBox::toggled, this,
      [this](bool) {renderActiveTab();});
  }
  selector_layout->addStretch(1);
  root_layout->addWidget(selector_row);

  tabs_ = new QTabWidget(central_widget_);
  tabs_->setObjectName(QStringLiteral("imuPlotTabs"));
  root_layout->addWidget(tabs_, 1);
  setCentralWidget(central_widget_);

  createTabs();
  if (!selectors_.empty()) {
    // Retain the readable initial view: users opt into multi-IMU comparison.
    selectors_.front().checkbox->setChecked(true);
  }

  QObject::connect(
    tabs_, &QTabWidget::currentChanged, this,
    [this](int) {renderActiveTab();});

  render_timer_ = new QTimer(this);
  render_timer_->setTimerType(Qt::CoarseTimer);
  QObject::connect(
    render_timer_, &QTimer::timeout, this,
    [this]() {renderActiveTab();});
  render_timer_->start(profile_.render.refresh_interval_ms);

  statusBar()->showMessage(
    QStringLiteral(
      "%1 source subscriptions | %2 s history | downsampling factor %3 | "
      "hidden tab rendering off")
    .arg(static_cast<qulonglong>(source_subscription_count_))
    .arg(profile_.render.history_seconds, 0, 'g', 6)
    .arg(profile_.render.downsampling_factor));
  renderActiveTab();
}

void MainWindow::createTabs()
{
  if (profile_.plots.orientation) {
    addTab("orientation", QStringLiteral("Orientation"), QStringLiteral("quaternion"));
  }
  if (profile_.plots.angular_velocity) {
    addTab(
      "angular_velocity", QStringLiteral("Angular velocity"),
      QStringLiteral("rad/s"));
  }
  if (profile_.plots.linear_acceleration) {
    addTab(
      "linear_acceleration", QStringLiteral("Linear acceleration"),
      QStringLiteral("m/s^2"));
  }
  if (profile_.plots.magnetic_field) {
    addTab(
      "magnetic_field", QStringLiteral("Magnetic field"),
      QStringLiteral("tesla"));
  }
  if (profile_.plots.battery_voltage) {
    addTab(
      "battery_voltage", QStringLiteral("Battery voltage"),
      QStringLiteral("volts"));
  }
}

void MainWindow::addTab(
  const std::string & key,
  const QString & title,
  const QString & y_axis_label)
{
  auto * page = new QWidget(tabs_);
  page->setObjectName(QStringLiteral("imuTab_%1").arg(QString::fromStdString(key)));
  auto * layout = new QVBoxLayout(page);
  layout->setContentsMargins(4, 4, 4, 4);
  layout->setSpacing(4);

  auto * plot = new TimeSeriesPlotWidget(page);
  plot->setObjectName(QStringLiteral("imuPlot_%1").arg(QString::fromStdString(key)));
  plot->setPlotTitle(title);
  plot->setXAxisLabel(QStringLiteral("elapsed time (s)"));
  plot->setYAxisLabel(y_axis_label);
  plot->setHistorySeconds(profile_.render.history_seconds);
  plot->setDownsamplingFactor(profile_.render.downsampling_factor);
  layout->addWidget(plot, 1);

  auto * controls = new QHBoxLayout();
  controls->addStretch(1);
  auto * pause_button = new QPushButton(QStringLiteral("Pause"), page);
  pause_button->setObjectName(
    QStringLiteral("pause_%1").arg(QString::fromStdString(key)));
  pause_button->setCheckable(true);
  auto * clear_button = new QPushButton(QStringLiteral("Clear"), page);
  clear_button->setObjectName(
    QStringLiteral("clear_%1").arg(QString::fromStdString(key)));
  controls->addWidget(pause_button);
  controls->addWidget(clear_button);
  layout->addLayout(controls);

  const std::size_t tab_position = tab_states_.size();
  tab_states_.push_back(TabState{
      key, title, plot, pause_button, clear_button});
  tabs_->addTab(page, title);

  QObject::connect(
    pause_button, &QPushButton::toggled, this,
    [this, tab_position, pause_button](bool paused) {
      pause_button->setText(paused ? QStringLiteral("Resume") : QStringLiteral("Pause"));
      if (!paused && tabs_->currentIndex() == static_cast<int>(tab_position)) {
        renderActiveTab();
      }
    });
  QObject::connect(
    clear_button, &QPushButton::clicked, this,
    [this, tab_position]() {
      if (tabs_->currentIndex() == static_cast<int>(tab_position)) {
        clearActiveTab();
      }
    });
}

std::vector<int> MainWindow::selectedImuIndices() const
{
  std::vector<int> result;
  result.reserve(selectors_.size());
  for (const auto & selector : selectors_) {
    if (selector.checkbox->isChecked()) {
      result.push_back(selector.index);
    }
  }
  return result;
}

MainWindow::TabState * MainWindow::activeTab()
{
  if (tabs_ == nullptr) {
    return nullptr;
  }
  const int index = tabs_->currentIndex();
  if (index < 0 || static_cast<std::size_t>(index) >= tab_states_.size()) {
    return nullptr;
  }
  return &tab_states_[static_cast<std::size_t>(index)];
}

void MainWindow::renderActiveTab()
{
  TabState * tab = activeTab();
  if (tab == nullptr || tab->pause_button->isChecked()) {
    return;
  }

  const auto curve_keys = curveKeysForPlot(
    profile_, tab->key, selectedImuIndices());
  const TimeSeriesSnapshot snapshot = buffer_->snapshot(curve_keys);
  std::vector<RenderCurve> rendered_curves;
  rendered_curves.reserve(snapshot.curves.size());
  for (const auto & curve : snapshot.curves) {
    RenderCurve rendered;
    rendered.name = QString::fromStdString(curve.key);
    rendered.timestamps.reserve(curve.samples.size());
    rendered.values.reserve(curve.samples.size());
    for (const auto & sample : curve.samples) {
      const double timestamp = snapshot.origin_timestamp.has_value() ?
        sample.timestamp - snapshot.origin_timestamp.value() : sample.timestamp;
      rendered.timestamps.push_back(timestamp);
      rendered.values.push_back(sample.value);
    }
    rendered_curves.push_back(std::move(rendered));
  }
  tab->plot->setCurves(std::move(rendered_curves));
}

void MainWindow::clearActiveTab()
{
  TabState * tab = activeTab();
  if (tab == nullptr) {
    return;
  }
  const auto curve_keys = curveKeysForPlot(
    profile_, tab->key, selectedImuIndices());
  buffer_->clear(curve_keys);
  tab->plot->clearCurves();
}

}  // namespace imu_visualizer
