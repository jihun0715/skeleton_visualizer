#include "imu_visualizer/config.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>

namespace imu_visualizer
{
namespace
{

namespace fs = std::filesystem;

class TemporaryConfig
{
public:
  explicit TemporaryConfig(const std::string & contents)
  {
    const auto unique = std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = fs::temp_directory_path() /
      ("imu_visualizer_config_" + std::to_string(unique) + ".yaml");
    std::ofstream stream(path_);
    stream << contents;
  }

  ~TemporaryConfig()
  {
    std::error_code error;
    fs::remove(path_, error);
  }

  const fs::path & path() const noexcept
  {
    return path_;
  }

private:
  fs::path path_;
};

std::string validProfile(const std::string & render = "")
{
  return
    "schema_version: 1\n"
    "profile_name: selected_imus\n"
    "imu_indices: [0, 4, 8]\n"
    "topic_prefix: /ebimu/imu_{index}\n"
    "plots:\n"
    "  orientation: true\n"
    "  angular_velocity: true\n"
    "  linear_acceleration: true\n"
    "  magnetic_field: true\n"
    "  battery_voltage: true\n" + render;
}

TEST(ConfigTest, LoadsProfileWithStableDefaultsAndOrder)
{
  const TemporaryConfig yaml(validProfile());
  const ProfileConfig profile = loadProfileConfig(yaml.path());

  EXPECT_EQ(profile.schema_version, 1);
  EXPECT_EQ(profile.profile_name, "selected_imus");
  EXPECT_EQ(profile.imu_indices, (std::vector<int>{0, 4, 8}));
  EXPECT_EQ(profile.topicBase(4), "/ebimu/imu_4");
  EXPECT_EQ(profile.render.refresh_interval_ms, 100);
  EXPECT_DOUBLE_EQ(profile.render.history_seconds, 30.0);
  EXPECT_EQ(profile.render.downsampling_factor, 4);
}

TEST(ConfigTest, LoadsConfiguredRenderSettings)
{
  const TemporaryConfig yaml(validProfile(
    "render:\n"
    "  refresh_interval_ms: 250\n"
    "  history_seconds: 15.5\n"
    "  downsampling_factor: 8\n"));
  const ProfileConfig profile = loadProfileConfig(yaml.path());

  EXPECT_EQ(profile.render.refresh_interval_ms, 250);
  EXPECT_DOUBLE_EQ(profile.render.history_seconds, 15.5);
  EXPECT_EQ(profile.render.downsampling_factor, 8);
}

TEST(ConfigTest, RejectsDuplicateAndOutOfRangeImuIndices)
{
  const TemporaryConfig duplicate(
    "schema_version: 1\n"
    "profile_name: invalid\n"
    "imu_indices: [0, 0]\n"
    "topic_prefix: /ebimu/imu_{index}\n"
    "plots: {orientation: true, angular_velocity: false, "
    "linear_acceleration: false, magnetic_field: false, battery_voltage: false}\n");
  try {
    (void)loadProfileConfig(duplicate.path());
    FAIL() << "expected ConfigError";
  } catch (const ConfigError & error) {
    EXPECT_EQ(error.key(), "$.imu_indices[1]");
    EXPECT_NE(std::string(error.what()).find(duplicate.path().string()), std::string::npos);
  }

  const TemporaryConfig out_of_range(
    "schema_version: 1\n"
    "profile_name: invalid\n"
    "imu_indices: [9]\n"
    "topic_prefix: /ebimu/imu_{index}\n"
    "plots: {orientation: true, angular_velocity: false, "
    "linear_acceleration: false, magnetic_field: false, battery_voltage: false}\n");
  EXPECT_THROW((void)loadProfileConfig(out_of_range.path()), ConfigError);
}

TEST(ConfigTest, RejectsQuotedNumbersAndBooleans)
{
  const TemporaryConfig quoted_index(
    "schema_version: 1\n"
    "profile_name: invalid\n"
    "imu_indices: [\"0\"]\n"
    "topic_prefix: /ebimu/imu_{index}\n"
    "plots: {orientation: true, angular_velocity: false, "
    "linear_acceleration: false, magnetic_field: false, battery_voltage: false}\n");
  try {
    (void)loadProfileConfig(quoted_index.path());
    FAIL() << "expected ConfigError";
  } catch (const ConfigError & error) {
    EXPECT_EQ(error.key(), "$.imu_indices[0]");
  }

  const TemporaryConfig quoted_boolean(
    "schema_version: 1\n"
    "profile_name: invalid\n"
    "imu_indices: [0]\n"
    "topic_prefix: /ebimu/imu_{index}\n"
    "plots: {orientation: \"true\", angular_velocity: false, "
    "linear_acceleration: false, magnetic_field: false, battery_voltage: false}\n");
  try {
    (void)loadProfileConfig(quoted_boolean.path());
    FAIL() << "expected ConfigError";
  } catch (const ConfigError & error) {
    EXPECT_EQ(error.key(), "$.plots.orientation");
  }
}

TEST(ConfigTest, RejectsDisabledPlotsAndInvalidTopicTemplate)
{
  const TemporaryConfig disabled(
    "schema_version: 1\n"
    "profile_name: invalid\n"
    "imu_indices: [0]\n"
    "topic_prefix: /ebimu/imu_{index}\n"
    "plots: {orientation: false, angular_velocity: false, "
    "linear_acceleration: false, magnetic_field: false, battery_voltage: false}\n");
  try {
    (void)loadProfileConfig(disabled.path());
    FAIL() << "expected ConfigError";
  } catch (const ConfigError & error) {
    EXPECT_EQ(error.key(), "$.plots");
  }

  const TemporaryConfig bad_topic(
    "schema_version: 1\n"
    "profile_name: invalid\n"
    "imu_indices: [0]\n"
    "topic_prefix: ebimu/imu_{index}\n"
    "plots: {orientation: true, angular_velocity: false, "
    "linear_acceleration: false, magnetic_field: false, battery_voltage: false}\n");
  try {
    (void)loadProfileConfig(bad_topic.path());
    FAIL() << "expected ConfigError";
  } catch (const ConfigError & error) {
    EXPECT_EQ(error.key(), "$.topic_prefix");
  }
}

TEST(ConfigTest, RejectsInvalidRenderBoundsAndUnknownKeys)
{
  const TemporaryConfig bad_refresh(validProfile(
    "render:\n  refresh_interval_ms: 15\n"));
  try {
    (void)loadProfileConfig(bad_refresh.path());
    FAIL() << "expected ConfigError";
  } catch (const ConfigError & error) {
    EXPECT_EQ(error.key(), "$.render.refresh_interval_ms");
  }

  const TemporaryConfig unknown(validProfile(
    "render:\n  hidden_refresh_interval_ms: 1000\n"));
  try {
    (void)loadProfileConfig(unknown.path());
    FAIL() << "expected ConfigError";
  } catch (const ConfigError & error) {
    EXPECT_EQ(error.key(), "$.render.hidden_refresh_interval_ms");
  }
}

TEST(ConfigTest, LoadsLiveAndExternalBagRuntime)
{
  const TemporaryConfig live(
    "schema_version: 1\n"
    "mode: live\n"
    "use_sim_time: false\n"
    "topic_wait_timeout_sec: 10.0\n");
  const RuntimeConfig live_config = loadRuntimeConfig(live.path());
  EXPECT_EQ(live_config.mode, RuntimeMode::kLive);
  EXPECT_FALSE(live_config.bag.has_value());

  const TemporaryConfig bag(
    "schema_version: 1\n"
    "mode: bag\n"
    "use_sim_time: true\n"
    "topic_wait_timeout_sec: 15\n"
    "bag:\n"
    "  play_from_launch: false\n");
  const RuntimeConfig bag_config = loadRuntimeConfig(bag.path());
  ASSERT_TRUE(bag_config.bag.has_value());
  EXPECT_DOUBLE_EQ(bag_config.bag->rate, 1.0);
  EXPECT_FALSE(bag_config.bag->loop);
  EXPECT_FALSE(bag_config.bag->start_paused);
  EXPECT_DOUBLE_EQ(bag_config.bag->delay_sec, 5.0);
}

TEST(ConfigTest, ResolvesBagPathRelativeToRuntimeFile)
{
  const TemporaryConfig runtime(
    "schema_version: 1\n"
    "mode: bag\n"
    "use_sim_time: true\n"
    "topic_wait_timeout_sec: 10\n"
    "bag:\n"
    "  play_from_launch: true\n"
    "  path: .\n"
    "  rate: 2.0\n"
    "  loop: true\n"
    "  start_paused: true\n"
    "  delay_sec: 0\n");
  const RuntimeConfig config = loadRuntimeConfig(runtime.path());

  ASSERT_TRUE(config.bag.has_value());
  ASSERT_TRUE(config.bag->path.has_value());
  EXPECT_EQ(
    config.bag->path.value(),
    fs::weakly_canonical(runtime.path().parent_path()));
  EXPECT_DOUBLE_EQ(config.bag->rate, 2.0);
  EXPECT_TRUE(config.bag->loop);
  EXPECT_TRUE(config.bag->start_paused);
  EXPECT_DOUBLE_EQ(config.bag->delay_sec, 0.0);
}

TEST(ConfigTest, BagOverridePrecedesYamlPathValidationAndStartsPlayback)
{
  const TemporaryConfig runtime(
    "schema_version: 1\n"
    "mode: bag\n"
    "use_sim_time: true\n"
    "topic_wait_timeout_sec: 10\n"
    "bag:\n"
    "  play_from_launch: true\n"
    "  path: \"\"\n");

  EXPECT_THROW((void)loadRuntimeConfig(runtime.path()), ConfigError);

  const RuntimeConfig config = loadRuntimeConfig(runtime.path(), fs::path("."));
  ASSERT_TRUE(config.bag.has_value());
  EXPECT_TRUE(config.bag->play_from_launch);
  ASSERT_TRUE(config.bag->path.has_value());
  EXPECT_EQ(config.bag->path.value(), fs::weakly_canonical(fs::current_path()));
}

TEST(ConfigTest, BagOverrideRequiresBagMode)
{
  const TemporaryConfig runtime(
    "schema_version: 1\n"
    "mode: live\n"
    "use_sim_time: false\n"
    "topic_wait_timeout_sec: 10\n");

  try {
    (void)loadRuntimeConfig(runtime.path(), fs::path("."));
    FAIL() << "expected ConfigError";
  } catch (const ConfigError & error) {
    EXPECT_EQ(error.key(), "$.bag.path");
  }
}

TEST(ConfigTest, EnforcesRuntimeClockContract)
{
  const TemporaryConfig invalid_live(
    "schema_version: 1\n"
    "mode: live\n"
    "use_sim_time: true\n"
    "topic_wait_timeout_sec: 10\n");
  try {
    (void)loadRuntimeConfig(invalid_live.path());
    FAIL() << "expected ConfigError";
  } catch (const ConfigError & error) {
    EXPECT_EQ(error.key(), "$.use_sim_time");
  }

  const TemporaryConfig missing_bag(
    "schema_version: 1\n"
    "mode: bag\n"
    "use_sim_time: true\n"
    "topic_wait_timeout_sec: 10\n");
  try {
    (void)loadRuntimeConfig(missing_bag.path());
    FAIL() << "expected ConfigError";
  } catch (const ConfigError & error) {
    EXPECT_EQ(error.key(), "$.bag");
  }
}

}  // namespace
}  // namespace imu_visualizer
