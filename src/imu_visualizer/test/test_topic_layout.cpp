#include "imu_visualizer/topic_layout.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace imu_visualizer
{
namespace
{

ProfileConfig allImuProfile()
{
  ProfileConfig profile;
  profile.profile_name = "all_imus";
  profile.imu_indices = {0, 1, 2, 3, 4, 5, 6, 7, 8};
  profile.topic_prefix = "/ebimu/imu_{index}";
  profile.plots.orientation = true;
  profile.plots.angular_velocity = true;
  profile.plots.linear_acceleration = true;
  profile.plots.magnetic_field = true;
  profile.plots.battery_voltage = true;
  return profile;
}

TEST(TopicLayoutTest, UsesExactlyTwentySevenRawSourcesForAllImus)
{
  const auto topics = requiredTopics(allImuProfile());

  ASSERT_EQ(topics.size(), 27U);
  EXPECT_EQ(topics[0].topic, "/ebimu/imu_0/data");
  EXPECT_EQ(topics[0].type_name, "sensor_msgs/msg/Imu");
  EXPECT_EQ(topics[1].topic, "/ebimu/imu_0/mag");
  EXPECT_EQ(topics[2].topic, "/ebimu/imu_0/battery");
  EXPECT_EQ(topics[24].topic, "/ebimu/imu_8/data");
  EXPECT_EQ(topics[26].topic, "/ebimu/imu_8/battery");
}

TEST(TopicLayoutTest, KeepsPhysicalQuantitiesOnIndependentCurveLists)
{
  const auto profile = allImuProfile();

  EXPECT_EQ(
    curveKeysForPlot(profile, "orientation", {0, 8}),
    (std::vector<std::string>{
      "/ebimu/imu_0/data/orientation/x",
      "/ebimu/imu_0/data/orientation/y",
      "/ebimu/imu_0/data/orientation/z",
      "/ebimu/imu_0/data/orientation/w",
      "/ebimu/imu_8/data/orientation/x",
      "/ebimu/imu_8/data/orientation/y",
      "/ebimu/imu_8/data/orientation/z",
      "/ebimu/imu_8/data/orientation/w",
    }));
  EXPECT_EQ(curveKeysForPlot(profile, "battery_voltage", {0, 8}).size(), 2U);
  EXPECT_EQ(curveKeysForPlot(profile, "magnetic_field", {0, 8}).size(), 6U);
}

TEST(TopicLayoutTest, DoesNotSubscribeToDisabledSourceKinds)
{
  auto profile = allImuProfile();
  profile.imu_indices = {3};
  profile.plots.orientation = false;
  profile.plots.angular_velocity = false;
  profile.plots.linear_acceleration = false;
  profile.plots.magnetic_field = true;
  profile.plots.battery_voltage = false;

  const auto topics = requiredTopics(profile);
  ASSERT_EQ(topics.size(), 1U);
  EXPECT_EQ(topics.front().topic, "/ebimu/imu_3/mag");
  EXPECT_EQ(topics.front().type_name, "sensor_msgs/msg/MagneticField");
}

}  // namespace
}  // namespace imu_visualizer
