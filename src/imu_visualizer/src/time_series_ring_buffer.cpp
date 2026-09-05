#include "imu_visualizer/time_series_ring_buffer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace imu_visualizer
{

namespace
{

void validateAppendArguments(
  const std::string & source_topic,
  double timestamp,
  const TimeSeriesRingBuffer::CurveValues & values)
{
  if (source_topic.empty()) {
    throw std::invalid_argument("source_topic must be a non-empty string");
  }
  if (!std::isfinite(timestamp)) {
    throw std::invalid_argument("timestamp must be finite");
  }

  std::unordered_set<std::string> keys;
  keys.reserve(values.size());
  for (const auto & [curve_key, value] : values) {
    if (curve_key.empty()) {
      throw std::invalid_argument("curve keys must be non-empty strings");
    }
    if (!std::isfinite(value)) {
      throw std::invalid_argument("curve values must be finite");
    }
    if (!keys.insert(curve_key).second) {
      throw std::invalid_argument("curve keys must be unique within one message");
    }
  }
}

}  // namespace

TimeSeriesRingBuffer::TimeSeriesRingBuffer(
  double history_seconds,
  std::size_t max_samples_per_curve)
: history_seconds_(history_seconds),
  max_samples_per_curve_(max_samples_per_curve)
{
  if (!std::isfinite(history_seconds_) || history_seconds_ <= 0.0) {
    throw std::invalid_argument("history_seconds must be a finite positive number");
  }
  if (max_samples_per_curve_ == 0U) {
    throw std::invalid_argument("max_samples_per_curve must be positive");
  }
}

double TimeSeriesRingBuffer::historySeconds() const noexcept
{
  return history_seconds_;
}

std::size_t TimeSeriesRingBuffer::maxSamplesPerCurve() const noexcept
{
  return max_samples_per_curve_;
}

bool TimeSeriesRingBuffer::append(
  const std::string & source_topic,
  double timestamp,
  const CurveValues & values)
{
  // Validate before taking the mutex so an invalid message cannot partially
  // mutate the shared epoch.
  validateAppendArguments(source_topic, timestamp, values);

  std::lock_guard<std::mutex> lock(mutex_);
  const auto previous = last_timestamp_by_source_.find(source_topic);
  const bool rolled_back =
    previous != last_timestamp_by_source_.end() && timestamp < previous->second;
  if (rolled_back) {
    clearAllUnlocked();
  }

  last_timestamp_by_source_[source_topic] = timestamp;
  if (!origin_timestamp_.has_value()) {
    origin_timestamp_ = timestamp;
  }
  if (!latest_timestamp_.has_value() || timestamp > *latest_timestamp_) {
    latest_timestamp_ = timestamp;
  }

  for (const auto & [curve_key, value] : values) {
    auto [curve, inserted] = curves_.try_emplace(curve_key);
    if (inserted) {
      try {
        curve_order_.push_back(curve_key);
      } catch (...) {
        curves_.erase(curve);
        throw;
      }
    }
    curve->second.push_back(TimeSeriesSample{timestamp, value});
    trimCurveUnlocked(curve_key);
  }
  return rolled_back;
}

TimeSeriesSnapshot TimeSeriesRingBuffer::snapshot()
{
  std::lock_guard<std::mutex> lock(mutex_);
  // snapshotUnlocked may trim an empty curve and update curve_order_, so keep
  // the iteration keys independent from that mutable storage.
  const auto curve_keys = curve_order_;
  return snapshotUnlocked(curve_keys);
}

TimeSeriesSnapshot TimeSeriesRingBuffer::snapshot(
  const std::vector<std::string> & curve_keys)
{
  std::lock_guard<std::mutex> lock(mutex_);
  return snapshotUnlocked(curve_keys);
}

void TimeSeriesRingBuffer::clear()
{
  std::lock_guard<std::mutex> lock(mutex_);
  clearAllUnlocked();
}

void TimeSeriesRingBuffer::clear(const std::vector<std::string> & curve_keys)
{
  std::lock_guard<std::mutex> lock(mutex_);
  const std::unordered_set<std::string> selected(curve_keys.begin(), curve_keys.end());
  for (const auto & curve_key : selected) {
    curves_.erase(curve_key);
  }
  curve_order_.erase(
    std::remove_if(
      curve_order_.begin(), curve_order_.end(),
      [&selected](const std::string & key) {return selected.count(key) != 0U;}),
    curve_order_.end());
}

void TimeSeriesRingBuffer::trimCurveUnlocked(const std::string & curve_key)
{
  const auto found = curves_.find(curve_key);
  if (found == curves_.end()) {
    return;
  }

  auto & samples = found->second;
  if (latest_timestamp_.has_value()) {
    const double cutoff = *latest_timestamp_ - history_seconds_;
    while (!samples.empty() && samples.front().timestamp < cutoff) {
      samples.pop_front();
    }
  }

  // A constant timestamp never crosses the time cutoff. Bound that malformed
  // stream without changing ordinary time-based retention.
  while (samples.size() > max_samples_per_curve_) {
    samples.pop_front();
  }

  if (samples.empty()) {
    curves_.erase(found);
    curve_order_.erase(
      std::remove(curve_order_.begin(), curve_order_.end(), curve_key),
      curve_order_.end());
  }
}

void TimeSeriesRingBuffer::clearAllUnlocked()
{
  curves_.clear();
  curve_order_.clear();
  last_timestamp_by_source_.clear();
  latest_timestamp_.reset();
  origin_timestamp_.reset();
}

TimeSeriesSnapshot TimeSeriesRingBuffer::snapshotUnlocked(
  const std::vector<std::string> & curve_keys)
{
  TimeSeriesSnapshot result;
  result.origin_timestamp = origin_timestamp_;
  result.curves.reserve(curve_keys.size());

  // Trimming can erase an empty curve, but result order remains the caller's
  // requested order because it is built from curve_keys, not curve_order_.
  for (const auto & curve_key : curve_keys) {
    trimCurveUnlocked(curve_key);
    CurveSnapshot curve_snapshot;
    curve_snapshot.key = curve_key;
    const auto found = curves_.find(curve_key);
    if (found != curves_.end()) {
      curve_snapshot.samples.assign(found->second.begin(), found->second.end());
    }
    result.curves.push_back(std::move(curve_snapshot));
  }
  return result;
}

}  // namespace imu_visualizer
