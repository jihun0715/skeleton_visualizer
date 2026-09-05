#ifndef IMU_VISUALIZER__MAIN_WINDOW_HPP_
#define IMU_VISUALIZER__MAIN_WINDOW_HPP_

#include "imu_visualizer/config.hpp"
#include "imu_visualizer/time_series_ring_buffer.hpp"

#include <QMainWindow>
#include <QString>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

class QCheckBox;
class QPushButton;
class QTabWidget;
class QTimer;

namespace imu_visualizer
{

class TimeSeriesPlotWidget;

/// One native Qt window containing independent physical-quantity plot tabs.
class MainWindow final : public QMainWindow
{
public:
  MainWindow(
    const ProfileConfig & profile,
    std::shared_ptr<TimeSeriesRingBuffer> buffer,
    std::size_t source_subscription_count,
    QWidget * parent = nullptr);

  void renderActiveTab();

private:
  struct ImuSelector
  {
    int index;
    QCheckBox * checkbox;
  };

  struct TabState
  {
    std::string key;
    QString title;
    TimeSeriesPlotWidget * plot;
    QPushButton * pause_button;
    QPushButton * clear_button;
  };

  void createTabs();
  void addTab(
    const std::string & key,
    const QString & title,
    const QString & y_axis_label);
  std::vector<int> selectedImuIndices() const;
  TabState * activeTab();
  void clearActiveTab();

  ProfileConfig profile_;
  std::shared_ptr<TimeSeriesRingBuffer> buffer_;
  std::size_t source_subscription_count_;
  QWidget * central_widget_{nullptr};
  QTabWidget * tabs_{nullptr};
  QTimer * render_timer_{nullptr};
  std::vector<ImuSelector> selectors_;
  std::vector<TabState> tab_states_;
};

}  // namespace imu_visualizer

#endif  // IMU_VISUALIZER__MAIN_WINDOW_HPP_
