#include "imu_visualizer/config.hpp"
#include "imu_visualizer/imu_collector.hpp"
#include "imu_visualizer/main_window.hpp"
#include "imu_visualizer/time_series_ring_buffer.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <rclcpp/executors/multi_threaded_executor.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rosbag2_interfaces/srv/resume.hpp>

#include <QApplication>
#include <QCoreApplication>
#include <QObject>
#include <QProcess>
#include <QString>
#include <QStringList>
#include <QTimer>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <future>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace imu_visualizer
{
namespace
{

namespace fs = std::filesystem;
using namespace std::chrono_literals;

struct CommandLine
{
  fs::path profile_config{"config/profiles/all_imus.yaml"};
  fs::path runtime_config{"config/runtime/live.yaml"};
  std::optional<fs::path> bag_override;
  bool help{false};
};

std::string usage()
{
  return
    "Usage: imu_visualizer [OPTIONS]\n\n"
    "Options:\n"
    "  --profile-config PATH  Profile YAML (default: config/profiles/all_imus.yaml)\n"
    "  --runtime-config PATH  Runtime YAML (default: config/runtime/live.yaml)\n"
    "  --bag PATH             Override bag.path and enable managed playback\n"
    "  -h, --help             Show this help\n";
}

CommandLine parseCommandLine(int argc, char ** argv)
{
  CommandLine result;
  for (int index = 1; index < argc; ++index) {
    const std::string option(argv[index]);
    if (option == "-h" || option == "--help") {
      result.help = true;
      continue;
    }
    if (
      option != "--profile-config" && option != "--runtime-config" &&
      option != "--bag")
    {
      throw std::invalid_argument(
              "unexpected argument '" + option + "'; use --help for usage");
    }
    if (index + 1 >= argc || std::string(argv[index + 1]).rfind("--", 0) == 0) {
      throw std::invalid_argument(option + " requires a value");
    }
    const fs::path value(argv[++index]);
    if (option == "--profile-config") {
      result.profile_config = value;
    } else if (option == "--runtime-config") {
      result.runtime_config = value;
    } else {
      result.bag_override = value;
    }
  }
  return result;
}

fs::path resolveConfigPath(const fs::path & supplied)
{
  if (supplied.is_absolute()) {
    return supplied;
  }
  const fs::path package_share(
    ament_index_cpp::get_package_share_directory("imu_visualizer"));
  return package_share / supplied;
}

QString pathToQString(const fs::path & path)
{
  const std::string text = path.string();
  return QString::fromUtf8(text.data(), static_cast<int>(text.size()));
}

class ManagedBagPlayer
{
public:
  explicit ManagedBagPlayer(const BagConfig & config)
  {
    if (!config.path.has_value()) {
      throw std::invalid_argument("managed bag playback requires bag.path");
    }

    QStringList arguments;
    arguments << QStringLiteral("bag") << QStringLiteral("play")
              << pathToQString(config.path.value())
              << QStringLiteral("--clock")
              << QStringLiteral("--rate")
              << QString::number(config.rate, 'g', 12);
    if (config.delay_sec > 0.0) {
      arguments << QStringLiteral("--delay")
                << QString::number(config.delay_sec, 'g', 12);
    }
    if (config.loop) {
      arguments << QStringLiteral("--loop");
    }
    // Playback is always gated until all C++ subscriptions exist. It is
    // resumed below unless start_paused was explicitly requested.
    arguments << QStringLiteral("--start-paused");

    process_.setProgram(QStringLiteral("ros2"));
    process_.setArguments(arguments);
    process_.setProcessChannelMode(QProcess::ForwardedChannels);

    std::cout << "[imu_visualizer] starting managed bag: ros2";
    for (const auto & argument : arguments) {
      std::cout << " " << argument.toStdString();
    }
    std::cout << std::endl;

    process_.start();
    if (!process_.waitForStarted(5000)) {
      throw std::runtime_error(
              "failed to start managed rosbag player: " +
              process_.errorString().toStdString());
    }
  }

  ManagedBagPlayer(const ManagedBagPlayer &) = delete;
  ManagedBagPlayer & operator=(const ManagedBagPlayer &) = delete;

  ~ManagedBagPlayer()
  {
    stop();
  }

  bool isRunning()
  {
    if (process_.state() != QProcess::NotRunning) {
      (void)process_.waitForFinished(0);
    }
    return process_.state() != QProcess::NotRunning;
  }

  int exitCode() const
  {
    return process_.exitCode();
  }

  QProcess * process()
  {
    return &process_;
  }

  void stop()
  {
    if (process_.state() == QProcess::NotRunning) {
      return;
    }
    process_.terminate();
    if (!process_.waitForFinished(2000)) {
      process_.kill();
      (void)process_.waitForFinished(2000);
    }
  }

private:
  QProcess process_;
};

struct MissingTopic
{
  RequiredTopic required;
  std::vector<std::string> graph_types;
  std::vector<std::string> publisher_types;
};

std::vector<MissingTopic> findMissingTopics(
  const rclcpp::Node::SharedPtr & node,
  const std::vector<RequiredTopic> & requirements)
{
  const auto graph = node->get_topic_names_and_types();
  std::vector<MissingTopic> missing;
  for (const auto & required : requirements) {
    std::vector<std::string> graph_types;
    const auto graph_entry = graph.find(required.topic);
    if (graph_entry != graph.end()) {
      graph_types = graph_entry->second;
    }

    std::vector<std::string> publisher_types;
    for (const auto & endpoint : node->get_publishers_info_by_topic(required.topic)) {
      publisher_types.push_back(endpoint.topic_type());
    }
    std::sort(publisher_types.begin(), publisher_types.end());
    publisher_types.erase(
      std::unique(publisher_types.begin(), publisher_types.end()),
      publisher_types.end());

    const bool graph_type_ok = std::find(
      graph_types.begin(), graph_types.end(), required.type_name) != graph_types.end();
    const bool publisher_type_ok = std::find(
      publisher_types.begin(), publisher_types.end(), required.type_name) !=
      publisher_types.end();
    if (!graph_type_ok || !publisher_type_ok) {
      missing.push_back(MissingTopic{required, graph_types, publisher_types});
    }
  }
  return missing;
}

std::string renderTypes(const std::vector<std::string> & types, const char * empty)
{
  if (types.empty()) {
    return empty;
  }
  std::ostringstream rendered;
  for (std::size_t index = 0; index < types.size(); ++index) {
    if (index > 0U) {
      rendered << ", ";
    }
    rendered << types[index];
  }
  return rendered.str();
}

void waitForRequiredTopics(
  const rclcpp::Node::SharedPtr & node,
  const std::vector<RequiredTopic> & requirements,
  double timeout_seconds,
  ManagedBagPlayer * managed_player)
{
  const auto deadline = std::chrono::steady_clock::now() +
    std::chrono::duration<double>(timeout_seconds);
  std::vector<MissingTopic> missing;
  do {
    if (!rclcpp::ok()) {
      throw std::runtime_error("ROS shutdown while waiting for IMU topics");
    }
    if (managed_player != nullptr && !managed_player->isRunning()) {
      throw std::runtime_error(
              "managed rosbag player exited before topics became ready (exit code " +
              std::to_string(managed_player->exitCode()) + ")");
    }

    missing = findMissingTopics(node, requirements);
    if (missing.empty()) {
      RCLCPP_INFO(
        node->get_logger(), "all %zu required IMU topics are ready",
        requirements.size());
      return;
    }
    std::this_thread::sleep_for(100ms);
  } while (std::chrono::steady_clock::now() < deadline);

  std::ostringstream message;
  message << "timed out waiting for " << missing.size()
          << " required IMU topic(s):";
  for (const auto & item : missing) {
    message << "\n  - " << item.required.topic << " [" << item.required.type_name
            << "]; graph types: "
            << renderTypes(item.graph_types, "<not in graph>")
            << "; publisher types: "
            << renderTypes(item.publisher_types, "<no publisher>");
  }
  throw std::runtime_error(message.str());
}

void resumeManagedBag(
  const rclcpp::Node::SharedPtr & node,
  ManagedBagPlayer & player,
  double timeout_seconds)
{
  auto client = node->create_client<rosbag2_interfaces::srv::Resume>(
    "/rosbag2_player/resume");
  const auto deadline = std::chrono::steady_clock::now() +
    std::chrono::duration<double>(timeout_seconds);
  while (!client->wait_for_service(200ms)) {
    if (!rclcpp::ok()) {
      throw std::runtime_error("ROS shutdown while waiting for rosbag resume service");
    }
    if (!player.isRunning()) {
      throw std::runtime_error(
              "managed rosbag player exited before the resume service became ready");
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      throw std::runtime_error(
              "timed out waiting for /rosbag2_player/resume");
    }
  }

  const auto future = client->async_send_request(
    std::make_shared<rosbag2_interfaces::srv::Resume::Request>());
  const auto remaining = deadline - std::chrono::steady_clock::now();
  if (remaining <= std::chrono::steady_clock::duration::zero() ||
    future.wait_for(remaining) != std::future_status::ready)
  {
    client->remove_pending_request(future);
    throw std::runtime_error("timed out calling /rosbag2_player/resume");
  }
  (void)future.get();
  RCLCPP_INFO(
    node->get_logger(),
    "managed rosbag playback resumed after C++ plot subscriptions became ready");
}

std::size_t executorThreadCount()
{
  const unsigned int detected = std::thread::hardware_concurrency();
  return static_cast<std::size_t>(
    std::min(4U, std::max(2U, detected == 0U ? 2U : detected)));
}

int runApplication(const CommandLine & command_line, int argc, char ** argv)
{
  int qt_argc = 1;
  char * qt_argv[] = {argv[0], nullptr};
  QApplication application(qt_argc, qt_argv);
  application.setApplicationName(QStringLiteral("imu_visualizer"));
  application.setOrganizationName(QStringLiteral("INHA Soccer"));

  rclcpp::init(argc, argv);
  struct ShutdownGuard
  {
    ~ShutdownGuard()
    {
      if (rclcpp::ok()) {
        rclcpp::shutdown();
      }
    }
  } shutdown_guard;

  const fs::path profile_path = resolveConfigPath(command_line.profile_config);
  const fs::path runtime_path = resolveConfigPath(command_line.runtime_config);
  const ProfileConfig profile = loadProfileConfig(profile_path);
  const RuntimeConfig runtime = command_line.bag_override.has_value() ?
    loadRuntimeConfig(runtime_path, command_line.bag_override) :
    loadRuntimeConfig(runtime_path);

  rclcpp::NodeOptions node_options;
  node_options.parameter_overrides(
    {rclcpp::Parameter("use_sim_time", runtime.use_sim_time)});
  auto node = std::make_shared<rclcpp::Node>("imu_visualizer", node_options);

  std::unique_ptr<ManagedBagPlayer> managed_player;
  const bool managed =
    runtime.mode == RuntimeMode::kBag && runtime.bag.has_value() &&
    runtime.bag->play_from_launch;
  if (managed) {
    managed_player = std::make_unique<ManagedBagPlayer>(runtime.bag.value());
  }

  const auto requirements = requiredTopics(profile);
  waitForRequiredTopics(
    node, requirements, runtime.topic_wait_timeout_sec, managed_player.get());

  auto buffer = std::make_shared<TimeSeriesRingBuffer>(
    profile.render.history_seconds);
  auto collector = std::make_shared<ImuCollector>(node, profile, buffer);
  if (collector->subscriptionCount() != requirements.size()) {
    throw std::runtime_error("internal error: required topic/subscription count mismatch");
  }

  const std::size_t thread_count = executorThreadCount();
  rclcpp::executors::MultiThreadedExecutor executor(
    rclcpp::ExecutorOptions(), thread_count);
  executor.add_node(node);
  std::thread executor_thread([&executor]() {executor.spin();});

  bool executor_joined = false;
  const auto stop_executor = [&]() {
      if (executor_joined) {
        return;
      }
      executor.cancel();
      if (executor_thread.joinable()) {
        executor_thread.join();
      }
      executor_joined = true;
    };

  try {
    // Allow DDS writer-reader matching before releasing a short recording.
    if (managed_player) {
      for (int poll = 0; poll < 5; ++poll) {
        if (!managed_player->isRunning()) {
          throw std::runtime_error(
                  "managed rosbag player exited while plot subscriptions were settling");
        }
        std::this_thread::sleep_for(200ms);
      }
      if (!runtime.bag->start_paused) {
        resumeManagedBag(
          node, *managed_player,
          std::max(5.0, runtime.topic_wait_timeout_sec));
      } else {
        RCLCPP_INFO(
          node->get_logger(),
          "managed rosbag is ready and remains paused because start_paused is true");
      }
    }

    MainWindow window(
      profile, buffer, collector->subscriptionCount());
    RCLCPP_INFO(
      node->get_logger(),
      "native C++/Qt IMU dashboard: %zu subscribers, %.3g s history, "
      "%d ms active refresh, downsampling factor %d, %zu executor threads",
      collector->subscriptionCount(), profile.render.history_seconds,
      profile.render.refresh_interval_ms, profile.render.downsampling_factor,
      thread_count);

    if (managed_player) {
      QObject::connect(
        managed_player->process(),
        static_cast<void (QProcess::*)(int, QProcess::ExitStatus)>(&QProcess::finished),
        &application,
        [&application, node](int exit_code, QProcess::ExitStatus exit_status) {
          RCLCPP_INFO(
            node->get_logger(), "managed rosbag playback exited with code %d",
            exit_code);
          application.exit(
            exit_status == QProcess::NormalExit && exit_code == 0 ? 0 : 2);
        });
      if (!managed_player->isRunning()) {
        const int bag_exit_code = managed_player->exitCode();
        stop_executor();
        managed_player.reset();
        return bag_exit_code == 0 ? 0 : 2;
      }
    }

    QTimer ros_shutdown_poll;
    QObject::connect(
      &ros_shutdown_poll, &QTimer::timeout, &application,
      [&application]() {
        if (!rclcpp::ok()) {
          application.quit();
        }
      });
    ros_shutdown_poll.start(100);

    window.show();
    const int result = application.exec();
    stop_executor();
    managed_player.reset();
    return result;
  } catch (...) {
    stop_executor();
    managed_player.reset();
    throw;
  }
}

}  // namespace
}  // namespace imu_visualizer

int main(int argc, char ** argv)
{
  try {
    const auto command_line = imu_visualizer::parseCommandLine(argc, argv);
    if (command_line.help) {
      std::cout << imu_visualizer::usage();
      return 0;
    }
    return imu_visualizer::runApplication(command_line, argc, argv);
  } catch (const std::exception & error) {
    std::cerr << "imu_visualizer: " << error.what() << std::endl;
    return 2;
  }
}
