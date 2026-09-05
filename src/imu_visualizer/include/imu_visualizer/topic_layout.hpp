#ifndef IMU_VISUALIZER__TOPIC_LAYOUT_HPP_
#define IMU_VISUALIZER__TOPIC_LAYOUT_HPP_

#include "imu_visualizer/config.hpp"

#include <string>
#include <vector>

namespace imu_visualizer
{

struct RequiredTopic
{
  int imu_index;
  std::string topic;
  std::string type_name;
};

/// Return one entry per required raw source topic, never per plotted field.
std::vector<RequiredTopic> requiredTopics(const ProfileConfig & profile);

/// Return full slash-style curve keys for one plot group and selected IMUs.
std::vector<std::string> curveKeysForPlot(
  const ProfileConfig & profile,
  const std::string & plot_key,
  const std::vector<int> & selected_imu_indices);

}  // namespace imu_visualizer

#endif  // IMU_VISUALIZER__TOPIC_LAYOUT_HPP_
