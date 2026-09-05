#ifndef IMU_VISUALIZER__TIME_SERIES_PLOT_WIDGET_HPP_
#define IMU_VISUALIZER__TIME_SERIES_PLOT_WIDGET_HPP_

#include <QColor>
#include <QSize>
#include <QString>
#include <QWidget>

#include <vector>

class QPaintEvent;
class QShowEvent;

namespace imu_visualizer
{

/// A complete, immutable-at-paint-time snapshot of one plotted signal.
struct RenderCurve
{
  QString name;
  std::vector<double> timestamps;
  std::vector<double> values;
  QColor color;
};

/// Lightweight time-series renderer intended for one physical-quantity tab.
///
/// All public methods must be called from the Qt GUI thread. The widget has no
/// ROS dependency and deliberately does not own a timer: its owner decides when
/// the active tab receives a new snapshot. Hidden widgets do not request a
/// repaint, so Qt naturally avoids all paint work for inactive tabs.
class TimeSeriesPlotWidget final : public QWidget
{
public:
  explicit TimeSeriesPlotWidget(QWidget * parent = nullptr);

  void setCurves(std::vector<RenderCurve> curves);
  void clearCurves();

  void setHistorySeconds(double seconds);
  double historySeconds() const noexcept;

  void setDownsamplingFactor(int factor);
  int downsamplingFactor() const noexcept;

  void setPlotTitle(const QString & title);
  void setXAxisLabel(const QString & label);
  void setYAxisLabel(const QString & label);

  QSize minimumSizeHint() const override;
  QSize sizeHint() const override;

protected:
  void paintEvent(QPaintEvent * event) override;
  void showEvent(QShowEvent * event) override;

private:
  void assertGuiThread(const char * function_name) const;
  void requestRepaintIfVisible();

  std::vector<RenderCurve> curves_;
  double history_seconds_{30.0};
  int downsampling_factor_{1};
  QString plot_title_;
  QString x_axis_label_{QStringLiteral("time (s)")};
  QString y_axis_label_;
};

}  // namespace imu_visualizer

#endif  // IMU_VISUALIZER__TIME_SERIES_PLOT_WIDGET_HPP_
