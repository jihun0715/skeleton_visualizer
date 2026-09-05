#include "imu_visualizer/time_series_plot_widget.hpp"

#include <QFontMetrics>
#include <QHash>
#include <QPaintEvent>
#include <QPainter>
#include <QPen>
#include <QPolygonF>
#include <QShowEvent>
#include <QThread>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace imu_visualizer
{
namespace
{

constexpr int kLeftMargin = 72;
constexpr int kTopMarginWithTitle = 38;
constexpr int kTopMarginWithoutTitle = 20;
constexpr int kBottomMargin = 52;
constexpr int kOuterRightMargin = 16;
constexpr int kLegendGap = 14;
constexpr int kHorizontalGridDivisions = 6;
constexpr int kVerticalGridDivisions = 5;

struct SamplePoint
{
  double timestamp;
  double value;
};

struct PlotBounds
{
  bool has_data{false};
  double x_min{0.0};
  double x_max{1.0};
  double y_min{-1.0};
  double y_max{1.0};
};

QColor defaultCurveColor(const QString & name)
{
  static const std::array<const char *, 12> palette{{
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf", "#3366cc", "#dc3912"
  }};
  return QColor(QString::fromLatin1(palette[qHash(name) % palette.size()]));
}

QColor curveColor(const RenderCurve & curve)
{
  return curve.color.isValid() ? curve.color : defaultCurveColor(curve.name);
}

std::size_t pairedSize(const RenderCurve & curve)
{
  return std::min(curve.timestamps.size(), curve.values.size());
}

bool finiteSample(double timestamp, double value)
{
  return std::isfinite(timestamp) && std::isfinite(value);
}

std::vector<SamplePoint> samplesInWindow(
  const RenderCurve & curve,
  double x_min,
  double x_max)
{
  std::vector<SamplePoint> samples;
  const auto count = pairedSize(curve);
  samples.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    const double timestamp = curve.timestamps[index];
    const double value = curve.values[index];
    if (finiteSample(timestamp, value) && timestamp >= x_min && timestamp <= x_max) {
      samples.push_back(SamplePoint{timestamp, value});
    }
  }
  return samples;
}

std::vector<SamplePoint> peakDownsample(
  const std::vector<SamplePoint> & samples,
  int factor)
{
  if (factor <= 1 || samples.size() <= 2U) {
    return samples;
  }

  const auto bucket_size = static_cast<std::size_t>(factor);
  std::vector<SamplePoint> reduced;
  reduced.reserve(((samples.size() + bucket_size - 1U) / bucket_size) * 2U);

  for (std::size_t begin = 0; begin < samples.size(); begin += bucket_size) {
    const std::size_t end = std::min(begin + bucket_size, samples.size());
    std::size_t minimum_index = begin;
    std::size_t maximum_index = begin;

    for (std::size_t index = begin + 1U; index < end; ++index) {
      if (samples[index].value < samples[minimum_index].value) {
        minimum_index = index;
      }
      if (samples[index].value > samples[maximum_index].value) {
        maximum_index = index;
      }
    }

    if (minimum_index == maximum_index) {
      // Keep both time boundaries for a flat bucket so its line still reaches
      // the next bucket without visually shortening the available history.
      reduced.push_back(samples[begin]);
      if (end - begin > 1U) {
        reduced.push_back(samples[end - 1U]);
      }
    } else if (minimum_index < maximum_index) {
      reduced.push_back(samples[minimum_index]);
      reduced.push_back(samples[maximum_index]);
    } else {
      reduced.push_back(samples[maximum_index]);
      reduced.push_back(samples[minimum_index]);
    }
  }
  return reduced;
}

bool findLatestAndEarliest(
  const std::vector<RenderCurve> & curves,
  double & earliest,
  double & latest)
{
  bool found = false;
  earliest = std::numeric_limits<double>::infinity();
  latest = -std::numeric_limits<double>::infinity();
  for (const auto & curve : curves) {
    const auto count = pairedSize(curve);
    for (std::size_t index = 0; index < count; ++index) {
      const double timestamp = curve.timestamps[index];
      const double value = curve.values[index];
      if (!finiteSample(timestamp, value)) {
        continue;
      }
      found = true;
      earliest = std::min(earliest, timestamp);
      latest = std::max(latest, timestamp);
    }
  }
  return found;
}

PlotBounds calculateBounds(
  const std::vector<RenderCurve> & curves,
  double history_seconds)
{
  PlotBounds bounds;
  bounds.x_max = history_seconds;
  double earliest = 0.0;
  double latest = 0.0;
  if (!findLatestAndEarliest(curves, earliest, latest)) {
    return bounds;
  }

  bounds.x_max = latest;
  bounds.x_min = std::max(earliest, latest - history_seconds);
  if (bounds.x_max - bounds.x_min < 1.0e-9) {
    bounds.x_min = bounds.x_max - std::min(1.0, history_seconds);
  }

  double minimum_value = std::numeric_limits<double>::infinity();
  double maximum_value = -std::numeric_limits<double>::infinity();
  for (const auto & curve : curves) {
    const auto count = pairedSize(curve);
    for (std::size_t index = 0; index < count; ++index) {
      const double timestamp = curve.timestamps[index];
      const double value = curve.values[index];
      if (!finiteSample(timestamp, value) ||
        timestamp < bounds.x_min || timestamp > bounds.x_max)
      {
        continue;
      }
      minimum_value = std::min(minimum_value, value);
      maximum_value = std::max(maximum_value, value);
      bounds.has_data = true;
    }
  }

  if (!bounds.has_data) {
    return bounds;
  }

  if (maximum_value - minimum_value < 1.0e-12) {
    const double padding = std::max(1.0e-3, std::abs(maximum_value) * 0.05);
    bounds.y_min = minimum_value - padding;
    bounds.y_max = maximum_value + padding;
  } else {
    const double padding = (maximum_value - minimum_value) * 0.05;
    bounds.y_min = minimum_value - padding;
    bounds.y_max = maximum_value + padding;
  }
  return bounds;
}

QString formatAxisNumber(double value, double span)
{
  const double absolute_value = std::abs(value);
  if ((absolute_value >= 10000.0) ||
    (absolute_value > 0.0 && absolute_value < 0.001))
  {
    return QString::number(value, 'g', 4);
  }
  if (span < 0.1) {
    return QString::number(value, 'f', 3);
  }
  if (span < 10.0) {
    return QString::number(value, 'f', 2);
  }
  return QString::number(value, 'f', 1);
}

void drawGridAndAxes(
  QPainter & painter,
  const QRectF & plot_rect,
  const PlotBounds & bounds)
{
  painter.save();
  painter.setRenderHint(QPainter::Antialiasing, false);
  painter.setFont(QFont(painter.font().family(), 8));

  const QPen grid_pen(QColor(QStringLiteral("#e4e7eb")), 1.0);
  const QPen axis_pen(QColor(QStringLiteral("#5f6368")), 1.0);
  const double x_span = bounds.x_max - bounds.x_min;
  const double y_span = bounds.y_max - bounds.y_min;

  painter.setPen(grid_pen);
  for (int tick = 0; tick <= kHorizontalGridDivisions; ++tick) {
    const double ratio = static_cast<double>(tick) / kHorizontalGridDivisions;
    const double x = plot_rect.left() + ratio * plot_rect.width();
    painter.drawLine(QPointF(x, plot_rect.top()), QPointF(x, plot_rect.bottom()));

    const double value = bounds.x_min + ratio * x_span;
    const QRectF label_rect(x - 44.0, plot_rect.bottom() + 5.0, 88.0, 18.0);
    painter.setPen(axis_pen);
    painter.drawText(
      label_rect, Qt::AlignHCenter | Qt::AlignTop,
      formatAxisNumber(value, x_span));
    painter.setPen(grid_pen);
  }

  for (int tick = 0; tick <= kVerticalGridDivisions; ++tick) {
    const double ratio = static_cast<double>(tick) / kVerticalGridDivisions;
    const double y = plot_rect.bottom() - ratio * plot_rect.height();
    painter.drawLine(QPointF(plot_rect.left(), y), QPointF(plot_rect.right(), y));

    const double value = bounds.y_min + ratio * y_span;
    const QRectF label_rect(4.0, y - 9.0, plot_rect.left() - 10.0, 18.0);
    painter.setPen(axis_pen);
    painter.drawText(
      label_rect, Qt::AlignRight | Qt::AlignVCenter,
      formatAxisNumber(value, y_span));
    painter.setPen(grid_pen);
  }

  painter.setPen(axis_pen);
  painter.setBrush(Qt::NoBrush);
  painter.drawRect(plot_rect);
  painter.restore();
}

void drawAxisLabels(
  QPainter & painter,
  const QRectF & plot_rect,
  const QString & x_axis_label,
  const QString & y_axis_label)
{
  painter.save();
  painter.setPen(QColor(QStringLiteral("#303134")));
  painter.setFont(QFont(painter.font().family(), 9));
  painter.drawText(
    QRectF(plot_rect.left(), plot_rect.bottom() + 26.0, plot_rect.width(), 20.0),
    Qt::AlignHCenter | Qt::AlignTop,
    x_axis_label);

  if (!y_axis_label.isEmpty()) {
    painter.translate(13.0, plot_rect.center().y());
    painter.rotate(-90.0);
    painter.drawText(
      QRectF(-plot_rect.height() / 2.0, -10.0, plot_rect.height(), 20.0),
      Qt::AlignCenter,
      y_axis_label);
  }
  painter.restore();
}

void drawLegend(
  QPainter & painter,
  const QRectF & legend_rect,
  const std::vector<RenderCurve> & curves)
{
  if (curves.empty() || legend_rect.width() <= 0.0 || legend_rect.height() <= 0.0) {
    return;
  }

  painter.save();
  painter.setRenderHint(QPainter::Antialiasing, false);
  painter.setPen(QColor(QStringLiteral("#c8ccd0")));
  painter.setBrush(QColor(255, 255, 255, 235));
  painter.drawRoundedRect(legend_rect, 3.0, 3.0);

  QFont legend_font(painter.font().family(), 8);
  painter.setFont(legend_font);
  const QFontMetrics metrics(legend_font);
  constexpr int entry_height = 16;
  const int available_entries = std::max(
    0, static_cast<int>((legend_rect.height() - 12.0) / entry_height));
  const bool needs_summary = static_cast<int>(curves.size()) > available_entries;
  const int drawn_entries = needs_summary ?
    std::max(0, available_entries - 1) :
    std::min(static_cast<int>(curves.size()), available_entries);

  for (int index = 0; index < drawn_entries; ++index) {
    const double y = legend_rect.top() + 8.0 + index * entry_height;
    painter.setPen(QPen(curveColor(curves[static_cast<std::size_t>(index)]), 2.0));
    painter.drawLine(
      QPointF(legend_rect.left() + 8.0, y + 6.0),
      QPointF(legend_rect.left() + 25.0, y + 6.0));
    painter.setPen(QColor(QStringLiteral("#303134")));
    const QString label = metrics.elidedText(
      curves[static_cast<std::size_t>(index)].name,
      Qt::ElideMiddle,
      std::max(10, static_cast<int>(legend_rect.width()) - 40));
    painter.drawText(
      QRectF(legend_rect.left() + 31.0, y, legend_rect.width() - 37.0, entry_height),
      Qt::AlignLeft | Qt::AlignVCenter,
      label);
  }

  if (needs_summary && available_entries > 0) {
    const int hidden_count = static_cast<int>(curves.size()) - drawn_entries;
    const double y = legend_rect.top() + 8.0 + drawn_entries * entry_height;
    painter.setPen(QColor(QStringLiteral("#5f6368")));
    painter.drawText(
      QRectF(legend_rect.left() + 8.0, y, legend_rect.width() - 16.0, entry_height),
      Qt::AlignLeft | Qt::AlignVCenter,
      QStringLiteral("+%1 more curves").arg(hidden_count));
  }
  painter.restore();
}

}  // namespace

TimeSeriesPlotWidget::TimeSeriesPlotWidget(QWidget * parent)
: QWidget(parent)
{
  setAutoFillBackground(false);
  setAttribute(Qt::WA_OpaquePaintEvent, true);
}

void TimeSeriesPlotWidget::setCurves(std::vector<RenderCurve> curves)
{
  assertGuiThread("TimeSeriesPlotWidget::setCurves");
  curves_ = std::move(curves);
  requestRepaintIfVisible();
}

void TimeSeriesPlotWidget::clearCurves()
{
  assertGuiThread("TimeSeriesPlotWidget::clearCurves");
  curves_.clear();
  requestRepaintIfVisible();
}

void TimeSeriesPlotWidget::setHistorySeconds(double seconds)
{
  assertGuiThread("TimeSeriesPlotWidget::setHistorySeconds");
  history_seconds_ = std::isfinite(seconds) && seconds > 0.0 ? seconds : 30.0;
  requestRepaintIfVisible();
}

double TimeSeriesPlotWidget::historySeconds() const noexcept
{
  return history_seconds_;
}

void TimeSeriesPlotWidget::setDownsamplingFactor(int factor)
{
  assertGuiThread("TimeSeriesPlotWidget::setDownsamplingFactor");
  downsampling_factor_ = std::max(1, factor);
  requestRepaintIfVisible();
}

int TimeSeriesPlotWidget::downsamplingFactor() const noexcept
{
  return downsampling_factor_;
}

void TimeSeriesPlotWidget::setPlotTitle(const QString & title)
{
  assertGuiThread("TimeSeriesPlotWidget::setPlotTitle");
  plot_title_ = title;
  requestRepaintIfVisible();
}

void TimeSeriesPlotWidget::setXAxisLabel(const QString & label)
{
  assertGuiThread("TimeSeriesPlotWidget::setXAxisLabel");
  x_axis_label_ = label;
  requestRepaintIfVisible();
}

void TimeSeriesPlotWidget::setYAxisLabel(const QString & label)
{
  assertGuiThread("TimeSeriesPlotWidget::setYAxisLabel");
  y_axis_label_ = label;
  requestRepaintIfVisible();
}

QSize TimeSeriesPlotWidget::minimumSizeHint() const
{
  return QSize(520, 320);
}

QSize TimeSeriesPlotWidget::sizeHint() const
{
  return QSize(1000, 620);
}

void TimeSeriesPlotWidget::paintEvent(QPaintEvent * event)
{
  Q_UNUSED(event);
  QPainter painter(this);
  painter.fillRect(rect(), Qt::white);

  const int top_margin = plot_title_.isEmpty() ?
    kTopMarginWithoutTitle : kTopMarginWithTitle;
  const int legend_width = curves_.empty() ? 0 :
    std::min(230, std::max(120, width() / 4));
  const int plot_right = width() - kOuterRightMargin -
    (legend_width > 0 ? legend_width + kLegendGap : 0);
  const QRectF plot_rect(
    kLeftMargin,
    top_margin,
    std::max(10, plot_right - kLeftMargin),
    std::max(10, height() - top_margin - kBottomMargin));
  const QRectF legend_rect(
    plot_rect.right() + kLegendGap,
    plot_rect.top(),
    legend_width,
    plot_rect.height());

  if (!plot_title_.isEmpty()) {
    painter.save();
    QFont title_font(painter.font());
    title_font.setBold(true);
    title_font.setPointSize(10);
    painter.setFont(title_font);
    painter.setPen(QColor(QStringLiteral("#202124")));
    painter.drawText(
      QRectF(plot_rect.left(), 5.0, plot_rect.width(), 26.0),
      Qt::AlignCenter,
      plot_title_);
    painter.restore();
  }

  const PlotBounds bounds = calculateBounds(curves_, history_seconds_);
  drawGridAndAxes(painter, plot_rect, bounds);
  drawAxisLabels(painter, plot_rect, x_axis_label_, y_axis_label_);

  if (bounds.has_data) {
    const double x_span = bounds.x_max - bounds.x_min;
    const double y_span = bounds.y_max - bounds.y_min;
    painter.save();
    painter.setClipRect(plot_rect.adjusted(1.0, 1.0, -1.0, -1.0));
    painter.setRenderHint(QPainter::Antialiasing, true);

    for (const auto & curve : curves_) {
      const auto visible_samples = samplesInWindow(curve, bounds.x_min, bounds.x_max);
      const auto samples = peakDownsample(visible_samples, downsampling_factor_);
      if (samples.empty()) {
        continue;
      }

      QPolygonF polyline;
      polyline.reserve(static_cast<int>(samples.size()));
      for (const auto & sample : samples) {
        const double x = plot_rect.left() +
          ((sample.timestamp - bounds.x_min) / x_span) * plot_rect.width();
        const double y = plot_rect.bottom() -
          ((sample.value - bounds.y_min) / y_span) * plot_rect.height();
        polyline.append(QPointF(x, y));
      }

      painter.setPen(QPen(curveColor(curve), 1.25));
      painter.setBrush(Qt::NoBrush);
      if (polyline.size() == 1) {
        painter.setBrush(curveColor(curve));
        painter.drawEllipse(polyline.front(), 2.0, 2.0);
      } else {
        painter.drawPolyline(polyline);
      }
    }
    painter.restore();
  } else {
    painter.save();
    painter.setPen(QColor(QStringLiteral("#80868b")));
    painter.drawText(plot_rect, Qt::AlignCenter, QStringLiteral("Waiting for data"));
    painter.restore();
  }

  drawLegend(painter, legend_rect, curves_);
}

void TimeSeriesPlotWidget::showEvent(QShowEvent * event)
{
  QWidget::showEvent(event);
  update();
}

void TimeSeriesPlotWidget::assertGuiThread(const char * function_name) const
{
  Q_UNUSED(function_name);
  Q_ASSERT_X(
    QThread::currentThread() == thread(),
    function_name,
    "TimeSeriesPlotWidget must only be accessed from its Qt GUI thread");
}

void TimeSeriesPlotWidget::requestRepaintIfVisible()
{
  if (isVisible()) {
    update();
  }
}

}  // namespace imu_visualizer
