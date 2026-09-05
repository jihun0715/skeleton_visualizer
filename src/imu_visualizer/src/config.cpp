#include "imu_visualizer/config.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace imu_visualizer
{
namespace
{

namespace fs = std::filesystem;

constexpr double kMaximumTopicWaitSeconds = 3600.0;
constexpr double kMaximumBagRate = 100.0;
constexpr double kMaximumBagDelaySeconds = 3600.0;

const std::vector<std::string> kPlotKeys = {
  "orientation",
  "angular_velocity",
  "linear_acceleration",
  "magnetic_field",
  "battery_voltage",
};

std::string buildErrorText(
  const fs::path & source,
  const std::string & key,
  const std::string & message)
{
  return source.string() + ":" + key + ": " + message;
}

std::string joinKey(const std::string & parent, const std::string & child)
{
  return parent == "$" ? "$." + child : parent + "." + child;
}

std::string trim(std::string value)
{
  const auto is_space = [](unsigned char character) {
      return std::isspace(character) != 0;
    };
  const auto first = std::find_if_not(value.begin(), value.end(), is_space);
  const auto last = std::find_if_not(value.rbegin(), value.rend(), is_space).base();
  if (first >= last) {
    return {};
  }
  return std::string(first, last);
}

std::string lowercase(std::string value)
{
  std::transform(
    value.begin(), value.end(), value.begin(),
    [](unsigned char character) {
      return static_cast<char>(std::tolower(character));
    });
  return value;
}

bool isStringTagged(const YAML::Node & node)
{
  // yaml-cpp uses the non-specific "!" tag for quoted scalars. Rejecting it
  // for numbers and booleans retains the typed PyYAML schema contract.
  return node.Tag() == "!" || node.Tag() == "tag:yaml.org,2002:str";
}

bool isTaggedAs(const YAML::Node & node, const std::string & type)
{
  return node.Tag() == "tag:yaml.org,2002:" + type;
}

bool hasImplicitTag(const YAML::Node & node)
{
  return node.Tag().empty() || node.Tag() == "?";
}

bool looksLikeResolvedNonString(const std::string & value)
{
  const std::string lower = lowercase(value);
  static const std::set<std::string> reserved = {
    "true", "false", "yes", "no", "on", "off", "null", "~",
    ".nan", ".inf", "+.inf", "-.inf"};
  if (reserved.count(lower) != 0U) {
    return true;
  }
  static const std::regex integer_pattern(R"(^[+-]?[0-9]+$)");
  static const std::regex decimal_pattern(
    R"(^[+-]?([0-9][0-9_]*)?\.[0-9_]+$)");
  static const std::regex exponent_pattern(
    R"(^[+-]?([0-9][0-9_]*|([0-9][0-9_]*)?\.[0-9_]+)[eE][+-]?[0-9]+$)");
  return std::regex_match(value, integer_pattern) ||
         std::regex_match(value, decimal_pattern) ||
         std::regex_match(value, exponent_pattern);
}

fs::path expandCurrentUser(const fs::path & input)
{
  const std::string text = input.string();
  if (text != "~" && text.rfind("~/", 0) != 0) {
    return input;
  }
  const char * home = std::getenv("HOME");
  if (home == nullptr || std::string(home).empty()) {
    return input;
  }
  if (text == "~") {
    return fs::path(home);
  }
  return fs::path(home) / text.substr(2);
}

fs::path absoluteNormalized(const fs::path & input)
{
  std::error_code error;
  fs::path result = fs::absolute(input, error);
  if (error) {
    return input.lexically_normal();
  }
  const fs::path canonical = fs::weakly_canonical(result, error);
  if (!error) {
    return canonical;
  }
  return result.lexically_normal();
}

class Reader
{
public:
  explicit Reader(fs::path source)
  : source_(std::move(source)) {}

  [[noreturn]] void fail(const std::string & key, const std::string & message) const
  {
    throw ConfigError(source_, key, message);
  }

  void requireMapping(const YAML::Node & node, const std::string & key) const
  {
    if (!node.IsMap()) {
      fail(key, "must be a mapping");
    }
    for (const auto & entry : node) {
      if (!entry.first.IsScalar()) {
        fail(key, "all keys must be strings");
      }
    }
  }

  void requireSequence(const YAML::Node & node, const std::string & key) const
  {
    if (!node.IsSequence()) {
      fail(key, "must be a sequence");
    }
  }

  void keys(
    const YAML::Node & node,
    const std::string & key,
    const std::set<std::string> & allowed,
    const std::set<std::string> & required) const
  {
    requireMapping(node, key);
    std::set<std::string> present;
    for (const auto & entry : node) {
      present.insert(entry.first.Scalar());
    }

    std::vector<std::string> missing;
    std::set_difference(
      required.begin(), required.end(), present.begin(), present.end(),
      std::back_inserter(missing));
    if (!missing.empty()) {
      fail(joinKey(key, missing.front()), "required key is missing");
    }

    std::vector<std::string> unknown;
    std::set_difference(
      present.begin(), present.end(), allowed.begin(), allowed.end(),
      std::back_inserter(unknown));
    if (!unknown.empty()) {
      fail(joinKey(key, unknown.front()), "unknown key");
    }
  }

  std::string string(
    const YAML::Node & node,
    const std::string & key,
    bool allow_empty = false) const
  {
    if (!node.IsScalar()) {
      fail(key, "must be a string");
    }
    const std::string converted = trim(node.Scalar());
    if (
      (!isStringTagged(node) && !hasImplicitTag(node)) ||
      (hasImplicitTag(node) && looksLikeResolvedNonString(converted)))
    {
      fail(key, "must be a string");
    }
    if (!allow_empty && converted.empty()) {
      fail(key, "must not be empty");
    }
    return converted;
  }

  bool boolean(const YAML::Node & node, const std::string & key) const
  {
    if (
      !node.IsScalar() ||
      (!hasImplicitTag(node) && !isTaggedAs(node, "bool")))
    {
      fail(key, "must be a boolean");
    }
    const std::string value = lowercase(trim(node.Scalar()));
    if (value == "true" || value == "yes" || value == "on") {
      return true;
    }
    if (value == "false" || value == "no" || value == "off") {
      return false;
    }
    fail(key, "must be a boolean");
  }

  int integer(
    const YAML::Node & node,
    const std::string & key,
    int minimum = 0,
    std::optional<int> maximum = std::nullopt) const
  {
    if (
      !node.IsScalar() ||
      (!hasImplicitTag(node) && !isTaggedAs(node, "int")))
    {
      fail(key, "must be an integer");
    }
    const std::string value = trim(node.Scalar());
    static const std::regex integer_pattern(R"(^[+-]?[0-9]+$)");
    if (!std::regex_match(value, integer_pattern)) {
      fail(key, "must be an integer");
    }

    long long converted = 0;
    try {
      std::size_t consumed = 0;
      converted = std::stoll(value, &consumed, 10);
      if (consumed != value.size()) {
        fail(key, "must be an integer");
      }
    } catch (const std::exception &) {
      fail(key, "must be an integer");
    }
    if (converted < minimum) {
      fail(key, "must be at least " + std::to_string(minimum));
    }
    if (maximum.has_value() && converted > maximum.value()) {
      fail(key, "must be at most " + std::to_string(maximum.value()));
    }
    if (converted > std::numeric_limits<int>::max()) {
      fail(key, "must be an integer");
    }
    return static_cast<int>(converted);
  }

  double number(
    const YAML::Node & node,
    const std::string & key,
    std::optional<double> minimum = std::nullopt,
    std::optional<double> maximum = std::nullopt,
    bool strictly_positive = false) const
  {
    if (
      !node.IsScalar() ||
      (!hasImplicitTag(node) && !isTaggedAs(node, "int") &&
      !isTaggedAs(node, "float")))
    {
      fail(key, "must be a finite number");
    }
    const std::string value = trim(node.Scalar());
    if (value.empty()) {
      fail(key, "must be a finite number");
    }
    errno = 0;
    char * end = nullptr;
    const double converted = std::strtod(value.c_str(), &end);
    if (
      end != value.c_str() + value.size() || errno == ERANGE ||
      !std::isfinite(converted))
    {
      fail(key, "must be a finite number");
    }
    if (strictly_positive && converted <= 0.0) {
      fail(key, "must be greater than zero");
    }
    if (minimum.has_value() && converted < minimum.value()) {
      std::ostringstream message;
      message << "must be at least " << minimum.value();
      fail(key, message.str());
    }
    if (maximum.has_value() && converted > maximum.value()) {
      std::ostringstream message;
      message << "must be at most " << maximum.value();
      fail(key, message.str());
    }
    return converted;
  }

  const fs::path & source() const noexcept
  {
    return source_;
  }

private:
  fs::path source_;
};

YAML::Node loadDocument(const fs::path & source)
{
  try {
    YAML::Node document = YAML::LoadFile(source.string());
    if (!document || document.IsNull()) {
      throw ConfigError(source, "$", "configuration document is empty");
    }
    if (!document.IsMap()) {
      throw ConfigError(source, "$", "configuration root must be a mapping");
    }
    return document;
  } catch (const ConfigError &) {
    throw;
  } catch (const YAML::BadFile &) {
    throw ConfigError(source, "$", "configuration file does not exist or cannot be read");
  } catch (const YAML::ParserException & error) {
    std::ostringstream message;
    message << "invalid YAML";
    if (error.mark.line >= 0 && error.mark.column >= 0) {
      message << " at line " << (error.mark.line + 1)
              << ", column " << (error.mark.column + 1);
    }
    message << ": " << error.msg;
    throw ConfigError(source, "$", message.str());
  } catch (const YAML::Exception & error) {
    throw ConfigError(source, "$", "invalid YAML: " + error.msg);
  }
}

RenderConfig parseRender(const Reader & reader, const YAML::Node & node)
{
  const std::string key = "$.render";
  const std::set<std::string> allowed = {
    "refresh_interval_ms", "history_seconds", "downsampling_factor"};
  reader.keys(node, key, allowed, {});

  RenderConfig config;
  if (node["refresh_interval_ms"]) {
    config.refresh_interval_ms = reader.integer(
      node["refresh_interval_ms"], key + ".refresh_interval_ms", 16, 10000);
  }
  if (node["history_seconds"]) {
    config.history_seconds = reader.number(
      node["history_seconds"], key + ".history_seconds",
      std::nullopt, std::nullopt, true);
  }
  if (node["downsampling_factor"]) {
    config.downsampling_factor = reader.integer(
      node["downsampling_factor"], key + ".downsampling_factor", 1, 10000);
  }
  return config;
}

PlotConfig parsePlots(const Reader & reader, const YAML::Node & node)
{
  const std::string key = "$.plots";
  const std::set<std::string> plot_keys(kPlotKeys.begin(), kPlotKeys.end());
  reader.keys(node, key, plot_keys, plot_keys);

  PlotConfig config;
  config.orientation = reader.boolean(node["orientation"], key + ".orientation");
  config.angular_velocity = reader.boolean(
    node["angular_velocity"], key + ".angular_velocity");
  config.linear_acceleration = reader.boolean(
    node["linear_acceleration"], key + ".linear_acceleration");
  config.magnetic_field = reader.boolean(
    node["magnetic_field"], key + ".magnetic_field");
  config.battery_voltage = reader.boolean(
    node["battery_voltage"], key + ".battery_voltage");
  if (config.enabledKeys().empty()) {
    reader.fail(key, "at least one plot must be enabled");
  }
  return config;
}

std::vector<int> parseImuIndices(const Reader & reader, const YAML::Node & node)
{
  const std::string key = "$.imu_indices";
  reader.requireSequence(node, key);
  if (node.size() == 0U) {
    reader.fail(key, "must contain at least one IMU index");
  }

  std::vector<int> indices;
  std::set<int> seen;
  indices.reserve(node.size());
  for (std::size_t position = 0; position < node.size(); ++position) {
    const std::string item_key = key + "[" + std::to_string(position) + "]";
    const int index = reader.integer(node[position], item_key, 0, 8);
    if (!seen.insert(index).second) {
      reader.fail(item_key, "duplicate IMU index " + std::to_string(index));
    }
    indices.push_back(index);
  }
  return indices;
}

std::string parseTopicPrefix(const Reader & reader, const YAML::Node & node)
{
  const std::string key = "$.topic_prefix";
  const std::string prefix = reader.string(node, key);
  const std::string placeholder = "{index}";
  const std::size_t first = prefix.find(placeholder);
  if (first == std::string::npos || prefix.find(placeholder, first + placeholder.size()) !=
    std::string::npos)
  {
    reader.fail(key, "must contain exactly one literal {index} placeholder");
  }

  std::string expanded = prefix;
  expanded.replace(first, placeholder.size(), "0");
  static const std::regex topic_pattern(
    R"(^/([A-Za-z_][A-Za-z0-9_]*/)*[A-Za-z_][A-Za-z0-9_]*$)");
  if (!std::regex_match(expanded, topic_pattern)) {
    reader.fail(key, "must be an absolute ROS topic prefix with valid name tokens");
  }
  return prefix;
}

BagConfig parseBag(
  const Reader & reader,
  const YAML::Node & node,
  const std::optional<fs::path> & bag_override)
{
  const std::string key = "$.bag";
  const std::set<std::string> allowed = {
    "play_from_launch", "path", "rate", "loop", "start_paused", "delay_sec"};
  reader.keys(node, key, allowed, {"play_from_launch"});

  BagConfig config;
  config.play_from_launch = reader.boolean(
    node["play_from_launch"], key + ".play_from_launch");

  if (bag_override.has_value()) {
    if (bag_override->empty()) {
      reader.fail(key + ".path", "bag path override must not be empty");
    }
    config.path = absoluteNormalized(expandCurrentUser(bag_override.value()));
    config.play_from_launch = true;
  } else if (node["path"]) {
    const std::string path_text = reader.string(node["path"], key + ".path", true);
    if (!path_text.empty()) {
      fs::path path = expandCurrentUser(fs::path(path_text));
      if (!path.is_absolute()) {
        path = reader.source().parent_path() / path;
      }
      config.path = absoluteNormalized(path);
    }
  }

  if (config.play_from_launch) {
    if (!config.path.has_value()) {
      reader.fail(key + ".path", "is required when play_from_launch is true");
    }
    std::error_code error;
    const bool exists = fs::exists(config.path.value(), error);
    if (error || !exists) {
      reader.fail(
        key + ".path", "does not exist: " + config.path.value().string());
    }
  }

  if (node["rate"]) {
    config.rate = reader.number(
      node["rate"], key + ".rate", std::nullopt, kMaximumBagRate, true);
  }
  if (node["loop"]) {
    config.loop = reader.boolean(node["loop"], key + ".loop");
  }
  if (node["start_paused"]) {
    config.start_paused = reader.boolean(
      node["start_paused"], key + ".start_paused");
  }
  if (node["delay_sec"]) {
    config.delay_sec = reader.number(
      node["delay_sec"], key + ".delay_sec", 0.0, kMaximumBagDelaySeconds);
  }
  return config;
}

}  // namespace

ConfigError::ConfigError(fs::path source, std::string key, std::string message)
: std::runtime_error(buildErrorText(source, key, message)),
  source_(std::move(source)),
  key_(std::move(key)),
  message_(std::move(message))
{
}

const fs::path & ConfigError::source() const noexcept
{
  return source_;
}

const std::string & ConfigError::key() const noexcept
{
  return key_;
}

const std::string & ConfigError::message() const noexcept
{
  return message_;
}

std::vector<std::string> PlotConfig::enabledKeys() const
{
  std::vector<std::string> result;
  if (orientation) {
    result.emplace_back("orientation");
  }
  if (angular_velocity) {
    result.emplace_back("angular_velocity");
  }
  if (linear_acceleration) {
    result.emplace_back("linear_acceleration");
  }
  if (magnetic_field) {
    result.emplace_back("magnetic_field");
  }
  if (battery_voltage) {
    result.emplace_back("battery_voltage");
  }
  return result;
}

std::string ProfileConfig::topicBase(int index) const
{
  std::string result = topic_prefix;
  const std::string placeholder = "{index}";
  const std::size_t position = result.find(placeholder);
  if (position != std::string::npos) {
    result.replace(position, placeholder.size(), std::to_string(index));
  }
  return result;
}

ProfileConfig loadProfileConfig(const fs::path & input_path)
{
  const fs::path source = absoluteNormalized(expandCurrentUser(input_path));
  const YAML::Node root = loadDocument(source);
  const Reader reader(source);
  const std::set<std::string> required = {
    "schema_version", "profile_name", "imu_indices", "topic_prefix", "plots"};
  std::set<std::string> allowed = required;
  allowed.insert("render");
  reader.keys(root, "$", allowed, required);

  ProfileConfig config;
  config.schema_version = reader.integer(root["schema_version"], "$.schema_version");
  if (config.schema_version != kProfileSchemaVersion) {
    reader.fail("$.schema_version", "only schema version 1 is supported");
  }
  config.profile_name = reader.string(root["profile_name"], "$.profile_name");
  config.imu_indices = parseImuIndices(reader, root["imu_indices"]);
  config.topic_prefix = parseTopicPrefix(reader, root["topic_prefix"]);
  config.plots = parsePlots(reader, root["plots"]);
  if (root["render"]) {
    config.render = parseRender(reader, root["render"]);
  }
  return config;
}

RuntimeConfig loadRuntimeConfig(const fs::path & input_path)
{
  return loadRuntimeConfig(input_path, std::nullopt);
}

RuntimeConfig loadRuntimeConfig(
  const fs::path & input_path,
  const std::optional<fs::path> & bag_override)
{
  const fs::path source = absoluteNormalized(expandCurrentUser(input_path));
  const YAML::Node root = loadDocument(source);
  const Reader reader(source);
  const std::set<std::string> allowed = {
    "schema_version", "mode", "use_sim_time", "topic_wait_timeout_sec", "bag"};
  const std::set<std::string> required = {
    "schema_version", "mode", "use_sim_time", "topic_wait_timeout_sec"};
  reader.keys(root, "$", allowed, required);

  RuntimeConfig config;
  config.schema_version = reader.integer(root["schema_version"], "$.schema_version");
  if (config.schema_version != kRuntimeSchemaVersion) {
    reader.fail("$.schema_version", "only schema version 1 is supported");
  }

  const std::string mode = reader.string(root["mode"], "$.mode");
  if (mode == "live") {
    config.mode = RuntimeMode::kLive;
  } else if (mode == "bag") {
    config.mode = RuntimeMode::kBag;
  } else {
    reader.fail("$.mode", "must be one of: live, bag");
  }

  config.use_sim_time = reader.boolean(root["use_sim_time"], "$.use_sim_time");
  if (config.mode == RuntimeMode::kLive && config.use_sim_time) {
    reader.fail("$.use_sim_time", "live mode requires false");
  }
  if (config.mode == RuntimeMode::kBag && !config.use_sim_time) {
    reader.fail("$.use_sim_time", "bag mode requires true");
  }

  config.topic_wait_timeout_sec = reader.number(
    root["topic_wait_timeout_sec"], "$.topic_wait_timeout_sec",
    std::nullopt, kMaximumTopicWaitSeconds, true);
  if (config.mode == RuntimeMode::kLive) {
    if (bag_override.has_value()) {
      reader.fail("$.bag.path", "bag path override requires bag mode");
    }
    if (root["bag"]) {
      reader.fail("$.bag", "must be omitted in live mode");
    }
  } else {
    if (!root["bag"]) {
      reader.fail("$.bag", "required key is missing in bag mode");
    }
    config.bag = parseBag(reader, root["bag"], bag_override);
  }
  return config;
}

}  // namespace imu_visualizer
