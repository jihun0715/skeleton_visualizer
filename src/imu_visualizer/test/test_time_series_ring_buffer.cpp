#include "imu_visualizer/time_series_ring_buffer.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace imu_visualizer
{
namespace
{

TEST(TimeSeriesRingBufferTest, UsesThirtySecondDefaultWindow)
{
  const TimeSeriesRingBuffer buffer;
  EXPECT_DOUBLE_EQ(buffer.historySeconds(), 30.0);
}

TEST(TimeSeriesRingBufferTest, AppendsWholeMessageWithoutSorting)
{
  TimeSeriesRingBuffer buffer(100.0);
  EXPECT_FALSE(buffer.append("/data", 5.0, {{"x", 1.0}, {"y", 2.0}}));
  EXPECT_FALSE(buffer.append("/other", 3.0, {{"x", 3.0}}));

  const auto snapshot = buffer.snapshot({"x", "missing", "y"});
  ASSERT_TRUE(snapshot.origin_timestamp.has_value());
  EXPECT_DOUBLE_EQ(*snapshot.origin_timestamp, 5.0);
  ASSERT_EQ(snapshot.curves.size(), 3U);
  EXPECT_EQ(snapshot.curves[0].key, "x");
  EXPECT_EQ(
    snapshot.curves[0].samples,
    (std::vector<TimeSeriesSample>{{5.0, 1.0}, {3.0, 3.0}}));
  EXPECT_EQ(snapshot.curves[1].key, "missing");
  EXPECT_TRUE(snapshot.curves[1].samples.empty());
  EXPECT_EQ(snapshot.curves[2].samples, (std::vector<TimeSeriesSample>{{5.0, 2.0}}));
}

TEST(TimeSeriesRingBufferTest, TrimsAgainstGlobalLatestTimestamp)
{
  TimeSeriesRingBuffer buffer(30.0);
  buffer.append("/data", 1.0, {{"x", 1.0}, {"y", 10.0}});
  buffer.append("/mag", 10.0, {{"m", 100.0}});
  buffer.append("/data", 31.0, {{"x", 2.0}});
  buffer.append("/mag", 31.01, {{"m", 101.0}});

  const auto snapshot = buffer.snapshot({"x", "y", "m"});
  EXPECT_EQ(snapshot.curves[0].samples, (std::vector<TimeSeriesSample>{{31.0, 2.0}}));
  EXPECT_TRUE(snapshot.curves[1].samples.empty());
  EXPECT_EQ(
    snapshot.curves[2].samples,
    (std::vector<TimeSeriesSample>{{10.0, 100.0}, {31.01, 101.0}}));
}

TEST(TimeSeriesRingBufferTest, SourceRollbackAtomicallyStartsNewEpoch)
{
  TimeSeriesRingBuffer buffer(100.0);
  buffer.append("/data", 100.0, {{"old_data", 1.0}});
  buffer.append("/mag", 99.0, {{"old_mag", 2.0}});

  EXPECT_TRUE(buffer.append("/data", 10.0, {{"new_data", 3.0}}));
  const auto snapshot = buffer.snapshot({"old_data", "old_mag", "new_data"});
  ASSERT_TRUE(snapshot.origin_timestamp.has_value());
  EXPECT_DOUBLE_EQ(*snapshot.origin_timestamp, 10.0);
  EXPECT_TRUE(snapshot.curves[0].samples.empty());
  EXPECT_TRUE(snapshot.curves[1].samples.empty());
  EXPECT_EQ(
    snapshot.curves[2].samples,
    (std::vector<TimeSeriesSample>{{10.0, 3.0}}));

  // Other source watermarks were cleared with the epoch, so its first new
  // sample is not misclassified as another rollback.
  EXPECT_FALSE(buffer.append("/mag", 9.0, {{"new_mag", 4.0}}));
}

TEST(TimeSeriesRingBufferTest, EqualTimestampsUseBoundedSafetyCap)
{
  TimeSeriesRingBuffer buffer(30.0, 3U);
  buffer.append("/data", 1.0, {{"x", 1.0}});
  buffer.append("/data", 1.0, {{"x", 2.0}});
  buffer.append("/data", 1.0, {{"x", 3.0}});
  EXPECT_FALSE(buffer.append("/data", 1.0, {{"x", 4.0}}));

  const auto snapshot = buffer.snapshot({"x"});
  EXPECT_EQ(
    snapshot.curves[0].samples,
    (std::vector<TimeSeriesSample>{{1.0, 2.0}, {1.0, 3.0}, {1.0, 4.0}}));
}

TEST(TimeSeriesRingBufferTest, SupportsSelectedAndFullClear)
{
  TimeSeriesRingBuffer buffer;
  buffer.append("/data", 10.0, {{"x", 1.0}, {"y", 2.0}});
  buffer.clear({"x", "missing"});

  auto snapshot = buffer.snapshot({"x", "y"});
  EXPECT_TRUE(snapshot.curves[0].samples.empty());
  EXPECT_EQ(snapshot.curves[1].samples, (std::vector<TimeSeriesSample>{{10.0, 2.0}}));

  buffer.clear();
  snapshot = buffer.snapshot();
  EXPECT_FALSE(snapshot.origin_timestamp.has_value());
  EXPECT_TRUE(snapshot.curves.empty());
  EXPECT_FALSE(buffer.append("/data", 1.0, {{"x", 3.0}}));
}

TEST(TimeSeriesRingBufferTest, RejectsInvalidInputBeforeMutation)
{
  EXPECT_THROW(TimeSeriesRingBuffer(0.0), std::invalid_argument);
  EXPECT_THROW(TimeSeriesRingBuffer(30.0, 0U), std::invalid_argument);

  TimeSeriesRingBuffer buffer;
  EXPECT_THROW(buffer.append("", 1.0, {{"x", 1.0}}), std::invalid_argument);
  EXPECT_THROW(
    buffer.append("/data", std::numeric_limits<double>::infinity(), {{"x", 1.0}}),
    std::invalid_argument);
  EXPECT_THROW(buffer.append("/data", 1.0, {{"", 1.0}}), std::invalid_argument);
  EXPECT_THROW(
    buffer.append("/data", 1.0, {{"x", std::numeric_limits<double>::quiet_NaN()}}),
    std::invalid_argument);
  EXPECT_THROW(buffer.append("/data", 1.0, {{"x", 1.0}, {"x", 2.0}}), std::invalid_argument);
  EXPECT_TRUE(buffer.snapshot().curves.empty());
}

TEST(TimeSeriesRingBufferTest, ConcurrentAppendSnapshotAndClearAreSafe)
{
  TimeSeriesRingBuffer buffer(10000.0);
  std::atomic<bool> start{false};
  std::vector<std::thread> writers;
  for (int source = 0; source < 4; ++source) {
    writers.emplace_back([source, &buffer, &start]() {
      while (!start.load()) {
        std::this_thread::yield();
      }
      const std::string topic = "/source_" + std::to_string(source);
      const std::string curve = "curve_" + std::to_string(source);
      for (int timestamp = 0; timestamp < 1000; ++timestamp) {
        buffer.append(topic, static_cast<double>(timestamp), {{curve, timestamp}});
      }
    });
  }

  start.store(true);
  for (int iteration = 0; iteration < 100; ++iteration) {
    const auto snapshot = buffer.snapshot({"curve_0", "curve_1", "curve_2", "curve_3"});
    EXPECT_EQ(snapshot.curves.size(), 4U);
    buffer.clear({"not_a_curve"});
  }
  for (auto & writer : writers) {
    writer.join();
  }

  const auto snapshot = buffer.snapshot({"curve_0", "curve_1", "curve_2", "curve_3"});
  for (const auto & curve : snapshot.curves) {
    ASSERT_EQ(curve.samples.size(), 1000U);
    EXPECT_DOUBLE_EQ(curve.samples.front().timestamp, 0.0);
    EXPECT_DOUBLE_EQ(curve.samples.back().timestamp, 999.0);
  }
}

}  // namespace
}  // namespace imu_visualizer
