#include "imu_visualizer/topic_layout.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace imu_visualizer
{
namespace
{

constexpr const char * kImuType = "sensor_msgs/msg/Imu";
constexpr const char * kMagneticFieldType = "sensor_msgs/msg/MagneticField";
constexpr const char * kBatteryStateType = "sensor_msgs/msg/BatteryState";

bool dataEnabled(const ProfileConfig & profile)
{
  return profile.plots.orientation || profile.plots.angular_velocity ||
         profile.plots.linear_acceleration;
}

bool containsIndex(const std::vector<int> & indices, int value)
{
  return std::find(indices.begin(), indices.end(), value) != indices.end();
}

void appendComponents(
  std::vector<std::string> & result,
  const std::string & base,
  const std::string & field,
  const std::vector<std::string> & components)
{
  for (const auto & component : components) {
    result.push_back(base + "/" + field + "/" + component);
  }
}

}  // namespace

std::vector<RequiredTopic> requiredTopics(const ProfileConfig & profile)
{
  std::vector<RequiredTopic> result;
  result.reserve(profile.imu_indices.size() * 3U);
  for (const int index : profile.imu_indices) {
    const std::string base = profile.topicBase(index);
    if (dataEnabled(profile)) {
      result.push_back(RequiredTopic{index, base + "/data", kImuType});
    }
    if (profile.plots.magnetic_field) {
      result.push_back(
        RequiredTopic{index, base + "/mag", kMagneticFieldType});
    }
    if (profile.plots.battery_voltage) {
      result.push_back(
        RequiredTopic{index, base + "/battery", kBatteryStateType});
    }
  }
  return result;
}

std::vector<std::string> curveKeysForPlot(
  const ProfileConfig & profile,
  const std::string & plot_key,
  const std::vector<int> & selected_imu_indices)
{
  std::vector<std::string> result;
  for (const int index : profile.imu_indices) {
    if (!containsIndex(selected_imu_indices, index)) {
      continue;
    }
    const std::string base = profile.topicBase(index);
    if (plot_key == "orientation") {
      appendComponents(
        result, base + "/data", "orientation", {"x", "y", "z", "w"});
    } else if (plot_key == "angular_velocity") {
      appendComponents(
        result, base + "/data", "angular_velocity", {"x", "y", "z"});
    } else if (plot_key == "linear_acceleration") {
      appendComponents(
        result, base + "/data", "linear_acceleration", {"x", "y", "z"});
    } else if (plot_key == "magnetic_field") {
      appendComponents(
        result, base + "/mag", "magnetic_field", {"x", "y", "z"});
    } else if (plot_key == "battery_voltage") {
      result.push_back(base + "/battery/voltage");
    } else {
      throw std::invalid_argument("unknown plot key: " + plot_key);
    }
  }
  return result;
}

}  // namespace imu_visualizer
