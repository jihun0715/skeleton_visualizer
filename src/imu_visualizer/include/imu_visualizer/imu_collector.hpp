#ifndef IMU_VISUALIZER__IMU_COLLECTOR_HPP_
#define IMU_VISUALIZER__IMU_COLLECTOR_HPP_

#include "imu_visualizer/config.hpp"
#include "imu_visualizer/time_series_ring_buffer.hpp"
#include "imu_visualizer/topic_layout.hpp"

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/battery_state.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/magnetic_field.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace imu_visualizer
{

/// Own one ROS subscription per required raw source topic and fan each message
/// out to every enabled field in the shared ring buffer.
class ImuCollector
{
public:
  ImuCollector(
    rclcpp::Node::SharedPtr node,
    const ProfileConfig & profile,
    std::shared_ptr<TimeSeriesRingBuffer> buffer);

  std::size_t subscriptionCount() const noexcept;

private:
  double messageTimestamp(const builtin_interfaces::msg::Time & stamp) const;
  void append(
    const std::string & source_topic,
    double timestamp,
    TimeSeriesRingBuffer::CurveValues values);

  rclcpp::Node::SharedPtr node_;
  ProfileConfig profile_;
  std::shared_ptr<TimeSeriesRingBuffer> buffer_;
  std::vector<rclcpp::CallbackGroup::SharedPtr> callback_groups_;
  std::vector<rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr>
  imu_subscriptions_;
  std::vector<rclcpp::Subscription<sensor_msgs::msg::MagneticField>::SharedPtr>
  magnetic_field_subscriptions_;
  std::vector<rclcpp::Subscription<sensor_msgs::msg::BatteryState>::SharedPtr>
  battery_subscriptions_;
};

}  // namespace imu_visualizer

#endif  // IMU_VISUALIZER__IMU_COLLECTOR_HPP_
