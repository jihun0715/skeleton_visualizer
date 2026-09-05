#pragma once

#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace imu_visualizer
{

struct TimeSeriesSample
{
  double timestamp;
  double value;

  bool operator==(const TimeSeriesSample & other) const noexcept
  {
    return timestamp == other.timestamp && value == other.value;
  }
};

struct CurveSnapshot
{
  std::string key;
  std::vector<TimeSeriesSample> samples;
};

struct TimeSeriesSnapshot
{
  // All curves in this snapshot use the same epoch origin. It is unset until
  // the first message of an epoch has been appended.
  std::optional<double> origin_timestamp;
  std::vector<CurveSnapshot> curves;
};

class TimeSeriesRingBuffer
{
public:
  using CurveValues = std::vector<std::pair<std::string, double>>;

  // The sample cap is only a safety net for a publisher whose timestamp never
  // advances. Normal retention is governed solely by history_seconds.
  explicit TimeSeriesRingBuffer(
    double history_seconds = 30.0,
    std::size_t max_samples_per_curve = 100000U);

  double historySeconds() const noexcept;
  std::size_t maxSamplesPerCurve() const noexcept;

  // Appends every field extracted from one source message as one atomic
  // operation. Returns true when this source moved backwards in time and a new
  // epoch was started by clearing all prior data.
  bool append(
    const std::string & source_topic,
    double timestamp,
    const CurveValues & values);

  // Copies every existing curve in curve-creation order. Samples retain their
  // insertion order; no timestamp sorting is performed.
  TimeSeriesSnapshot snapshot();

  // Copies curves in exactly the requested order. Missing keys are represented
  // by an empty CurveSnapshot so callers can keep a stable plot layout.
  TimeSeriesSnapshot snapshot(const std::vector<std::string> & curve_keys);

  // Resets samples, source watermarks and the shared epoch origin.
  void clear();

  // Removes only the selected curves. The current epoch and source watermarks
  // remain intact, matching a per-plot clear operation.
  void clear(const std::vector<std::string> & curve_keys);

private:
  using SampleDeque = std::deque<TimeSeriesSample>;

  void trimCurveUnlocked(const std::string & curve_key);
  void clearAllUnlocked();
  TimeSeriesSnapshot snapshotUnlocked(const std::vector<std::string> & curve_keys);

  double history_seconds_;
  std::size_t max_samples_per_curve_;
  std::unordered_map<std::string, SampleDeque> curves_;
  std::vector<std::string> curve_order_;
  std::unordered_map<std::string, double> last_timestamp_by_source_;
  std::optional<double> latest_timestamp_;
  std::optional<double> origin_timestamp_;
  std::mutex mutex_;
};

}  // namespace imu_visualizer
