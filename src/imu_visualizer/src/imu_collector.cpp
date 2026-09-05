#include "imu_visualizer/imu_collector.hpp"

#include <builtin_interfaces/msg/time.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace imu_visualizer
{
namespace
{

bool dataEnabled(const ProfileConfig & profile)
{
  return profile.plots.orientation || profile.plots.angular_velocity ||
         profile.plots.linear_acceleration;
}

rclcpp::QoS subscriptionQos(
  const rclcpp::Node::SharedPtr & node,
  const std::string & topic)
{
  auto qos = rclcpp::QoS(rclcpp::KeepLast(10));
  const auto publishers = node->get_publishers_info_by_topic(topic);
  if (publishers.empty()) {
    return qos;
  }

  const bool all_reliable = std::all_of(
    publishers.begin(), publishers.end(),
    [](const rclcpp::TopicEndpointInfo & endpoint) {
      return endpoint.qos_profile().reliability() ==
             rclcpp::ReliabilityPolicy::Reliable;
    });
  if (all_reliable) {
    qos.reliable();
  } else {
    qos.best_effort();
  }

  const bool all_transient_local = std::all_of(
    publishers.begin(), publishers.end(),
    [](const rclcpp::TopicEndpointInfo & endpoint) {
      return endpoint.qos_profile().durability() ==
             rclcpp::DurabilityPolicy::TransientLocal;
    });
  if (all_transient_local) {
    qos.transient_local();
  } else {
    qos.durability_volatile();
  }
  return qos;
}

}  // namespace

ImuCollector::ImuCollector(
  rclcpp::Node::SharedPtr node,
  const ProfileConfig & profile,
  std::shared_ptr<TimeSeriesRingBuffer> buffer)
: node_(std::move(node)), profile_(profile), buffer_(std::move(buffer))
{
  if (!node_) {
    throw std::invalid_argument("node must not be null");
  }
  if (!buffer_) {
    throw std::invalid_argument("buffer must not be null");
  }

  for (const int index : profile_.imu_indices) {
    const std::string base = profile_.topicBase(index);

    if (dataEnabled(profile_)) {
      const std::string topic = base + "/data";
      auto callback_group = node_->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive);
      callback_groups_.push_back(callback_group);
      rclcpp::SubscriptionOptions options;
      options.callback_group = callback_group;
      const auto qos = subscriptionQos(node_, topic);
      imu_subscriptions_.push_back(
        node_->create_subscription<sensor_msgs::msg::Imu>(
          topic, qos,
          [this, topic](sensor_msgs::msg::Imu::ConstSharedPtr message) {
            TimeSeriesRingBuffer::CurveValues values;
            values.reserve(10U);
            if (profile_.plots.orientation) {
              values.emplace_back(topic + "/orientation/x", message->orientation.x);
              values.emplace_back(topic + "/orientation/y", message->orientation.y);
              values.emplace_back(topic + "/orientation/z", message->orientation.z);
              values.emplace_back(topic + "/orientation/w", message->orientation.w);
            }
            if (profile_.plots.angular_velocity) {
              values.emplace_back(
                topic + "/angular_velocity/x", message->angular_velocity.x);
              values.emplace_back(
                topic + "/angular_velocity/y", message->angular_velocity.y);
              values.emplace_back(
                topic + "/angular_velocity/z", message->angular_velocity.z);
            }
            if (profile_.plots.linear_acceleration) {
              values.emplace_back(
                topic + "/linear_acceleration/x", message->linear_acceleration.x);
              values.emplace_back(
                topic + "/linear_acceleration/y", message->linear_acceleration.y);
              values.emplace_back(
                topic + "/linear_acceleration/z", message->linear_acceleration.z);
            }
            append(topic, messageTimestamp(message->header.stamp), std::move(values));
          },
          options));
    }

    if (profile_.plots.magnetic_field) {
      const std::string topic = base + "/mag";
      auto callback_group = node_->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive);
      callback_groups_.push_back(callback_group);
      rclcpp::SubscriptionOptions options;
      options.callback_group = callback_group;
      const auto qos = subscriptionQos(node_, topic);
      magnetic_field_subscriptions_.push_back(
        node_->create_subscription<sensor_msgs::msg::MagneticField>(
          topic, qos,
          [this, topic](sensor_msgs::msg::MagneticField::ConstSharedPtr message) {
            TimeSeriesRingBuffer::CurveValues values;
            values.reserve(3U);
            values.emplace_back(
              topic + "/magnetic_field/x", message->magnetic_field.x);
            values.emplace_back(
              topic + "/magnetic_field/y", message->magnetic_field.y);
            values.emplace_back(
              topic + "/magnetic_field/z", message->magnetic_field.z);
            append(topic, messageTimestamp(message->header.stamp), std::move(values));
          },
          options));
    }

    if (profile_.plots.battery_voltage) {
      const std::string topic = base + "/battery";
      auto callback_group = node_->create_callback_group(
        rclcpp::CallbackGroupType::MutuallyExclusive);
      callback_groups_.push_back(callback_group);
      rclcpp::SubscriptionOptions options;
      options.callback_group = callback_group;
      const auto qos = subscriptionQos(node_, topic);
      battery_subscriptions_.push_back(
        node_->create_subscription<sensor_msgs::msg::BatteryState>(
          topic, qos,
          [this, topic](sensor_msgs::msg::BatteryState::ConstSharedPtr message) {
            TimeSeriesRingBuffer::CurveValues values;
            values.emplace_back(topic + "/voltage", message->voltage);
            append(topic, messageTimestamp(message->header.stamp), std::move(values));
          },
          options));
    }
  }
}

std::size_t ImuCollector::subscriptionCount() const noexcept
{
  return imu_subscriptions_.size() + magnetic_field_subscriptions_.size() +
         battery_subscriptions_.size();
}

double ImuCollector::messageTimestamp(
  const builtin_interfaces::msg::Time & stamp) const
{
  if (stamp.sec != 0 || stamp.nanosec != 0U) {
    return static_cast<double>(stamp.sec) +
           static_cast<double>(stamp.nanosec) * 1.0e-9;
  }
  return node_->get_clock()->now().seconds();
}

void ImuCollector::append(
  const std::string & source_topic,
  double timestamp,
  TimeSeriesRingBuffer::CurveValues values)
{
  try {
    const bool rolled_back = buffer_->append(source_topic, timestamp, values);
    if (rolled_back) {
      RCLCPP_INFO(
        node_->get_logger(),
        "timestamp rollback on %s; cleared the previous plotting epoch",
        source_topic.c_str());
    }
  } catch (const std::exception & error) {
    RCLCPP_WARN_THROTTLE(
      node_->get_logger(), *node_->get_clock(), 5000,
      "dropped invalid message on %s: %s", source_topic.c_str(), error.what());
  }
}

}  // namespace imu_visualizer
