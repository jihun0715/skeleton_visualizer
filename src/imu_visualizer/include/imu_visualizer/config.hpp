#ifndef IMU_VISUALIZER__CONFIG_HPP_
#define IMU_VISUALIZER__CONFIG_HPP_

#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace imu_visualizer
{

inline constexpr int kProfileSchemaVersion = 1;
inline constexpr int kRuntimeSchemaVersion = 1;
inline constexpr int kDefaultRefreshIntervalMs = 100;
inline constexpr double kDefaultHistorySeconds = 30.0;
inline constexpr int kDefaultDownsamplingFactor = 4;

class ConfigError : public std::runtime_error
{
public:
  ConfigError(
    std::filesystem::path source,
    std::string key,
    std::string message);

  const std::filesystem::path & source() const noexcept;
  const std::string & key() const noexcept;
  const std::string & message() const noexcept;

private:
  std::filesystem::path source_;
  std::string key_;
  std::string message_;
};

struct PlotConfig
{
  bool orientation{false};
  bool angular_velocity{false};
  bool linear_acceleration{false};
  bool magnetic_field{false};
  bool battery_voltage{false};

  std::vector<std::string> enabledKeys() const;
};

struct RenderConfig
{
  int refresh_interval_ms{kDefaultRefreshIntervalMs};
  double history_seconds{kDefaultHistorySeconds};
  int downsampling_factor{kDefaultDownsamplingFactor};
};

struct ProfileConfig
{
  int schema_version{kProfileSchemaVersion};
  std::string profile_name;
  std::vector<int> imu_indices;
  std::string topic_prefix;
  PlotConfig plots;
  RenderConfig render;

  std::string topicBase(int index) const;
};

enum class RuntimeMode
{
  kLive,
  kBag,
};

struct BagConfig
{
  bool play_from_launch{false};
  std::optional<std::filesystem::path> path;
  double rate{1.0};
  bool loop{false};
  bool start_paused{false};
  double delay_sec{5.0};
};

struct RuntimeConfig
{
  int schema_version{kRuntimeSchemaVersion};
  RuntimeMode mode{RuntimeMode::kLive};
  bool use_sim_time{false};
  double topic_wait_timeout_sec{10.0};
  std::optional<BagConfig> bag;
};

ProfileConfig loadProfileConfig(const std::filesystem::path & path);
RuntimeConfig loadRuntimeConfig(const std::filesystem::path & path);
RuntimeConfig loadRuntimeConfig(
  const std::filesystem::path & path,
  const std::optional<std::filesystem::path> & bag_override);

}  // namespace imu_visualizer

#endif  // IMU_VISUALIZER__CONFIG_HPP_
