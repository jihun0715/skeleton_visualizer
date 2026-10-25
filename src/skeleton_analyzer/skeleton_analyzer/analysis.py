"""Deterministic continuity metrics based on integer recorded nanoseconds."""

from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np

from .model import BagData, TopicSamples


NS_PER_SECOND = 1_000_000_000
MIN_INTERVALS = 5
GAP_FACTOR = 1.5
MIN_RATE_SUPPORT = 0.15
MAP_CELL_METERS = 0.25


@dataclass(frozen=True)
class Gap:
    start_ns: int
    end_ns: int
    kind: str

    @property
    def duration_ns(self) -> int:
        return self.end_ns - self.start_ns


@dataclass
class TopicResult:
    name: str
    group: str
    message_count: int
    unique_count: int
    out_of_order_count: int
    period_ns: int | None
    rate_support: float | None
    normal_percent: float | None
    status: str
    gaps: list[Gap]
    first_ns: int | None = None
    last_ns: int | None = None

    @property
    def duration_ns(self) -> int:
        if self.first_ns is None or self.last_ns is None:
            return 0
        return self.last_ns - self.first_ns

    @property
    def normal_hz(self) -> float | None:
        return NS_PER_SECOND / self.period_ns if self.period_ns else None


def estimate_period(times: np.ndarray) -> tuple[int | None, float | None]:
    """Median of the densest interval cluster, not the gap-biased mean rate.

    Adjacent logarithmic bins avoid a fixed Hz assumption. A cluster must have
    at least five intervals and >=15% support. Perfectly regular packet loss
    cannot be distinguished from a slower source rate by timestamps alone.
    """
    differences = np.diff(times)  # Subtract int64 epochs BEFORE floating point.
    if differences.size < MIN_INTERVALS:
        return None, None
    bins = np.floor(np.log(differences.astype(float)) / math.log(1.10)).astype(int)
    low = int(bins.min())
    counts = np.bincount(bins - low)
    # Explicit padding retains histogram length even when there is only one bin.
    weights = np.convolve(np.pad(counts, (1, 1)), np.ones(3, dtype=int), mode='valid')
    center = int(np.argmax(weights)) + low
    cluster = differences[np.abs(bins - center) <= 1]
    period = int(round(float(np.median(cluster))))
    inliers = differences[np.abs(differences - period) <= 0.20 * period]
    support = inliers.size / differences.size
    if inliers.size < MIN_INTERVALS or support < MIN_RATE_SUPPORT:
        return None, float(support)
    return int(round(float(np.median(inliers)))), float(support)


def analyze_topic(samples: TopicSamples, start_ns: int, end_ns: int) -> TopicResult:
    raw = np.asarray(samples.times, dtype=np.int64)
    out_of_order = int(np.count_nonzero(np.diff(raw) < 0))
    times = raw if np.all(np.diff(raw) > 0) else np.unique(raw)
    result = TopicResult(
        samples.key.name, samples.key.group, len(raw), len(times), out_of_order,
        None, None, None, 'insufficient_samples', [],
    )
    if len(times):
        result.first_ns, result.last_ns = int(times[0]), int(times[-1])
    if end_ns <= start_ns:
        result.status = 'zero_duration'
        return result
    if not len(times):
        result.status = 'no_messages'
        return result
    period, support = estimate_period(times)
    result.period_ns, result.rate_support = period, support
    if period is None:
        if len(times) > MIN_INTERVALS:
            result.status = 'unstable_rate'
        return result
    result.status = 'ok' if support >= 0.5 else 'low_rate_support'
    threshold = period * GAP_FACTOR
    gap_indices = np.flatnonzero(np.diff(times) > threshold)
    for index in gap_indices:
        # The first normal period after a received message is not missing time.
        result.gaps.append(Gap(int(times[index]) + period, int(times[index + 1]), 'internal'))
    missing_ns = sum(gap.duration_ns for gap in result.gaps)
    result.normal_percent = max(0.0, min(100.0, 100.0 * (1 - missing_ns / result.duration_ns)))
    return result


def merge_gaps(results: list[TopicResult]) -> list[dict]:
    intervals = sorted(
        (gap.start_ns, gap.end_ns, result.name)
        for result in results for gap in result.gaps
    )
    merged = []
    for start, end, topic in intervals:
        if not merged or start > merged[-1]['end_ns']:
            merged.append({'start_ns': start, 'end_ns': end, 'topics': {topic}})
        else:
            merged[-1]['end_ns'] = max(merged[-1]['end_ns'], end)
            merged[-1]['topics'].add(topic)
    return merged


def topic_row(result: TopicResult, data: BagData) -> dict:
    missing = sum(gap.duration_ns for gap in result.gaps)
    known = result.normal_percent is not None
    return {
        'body_group': result.group, 'topic': result.name, 'status': result.status,
        'messages': result.message_count, 'unique_timestamps': result.unique_count,
        'duplicate_timestamps': result.message_count - result.unique_count,
        'out_of_order_messages': result.out_of_order_count,
        'normal_hz': result.normal_hz, 'rate_support': result.rate_support,
        'normal_percent': result.normal_percent,
        'first_ns': result.first_ns, 'last_ns': result.last_ns,
        'analysis_start_s': (result.first_ns - data.start_ns) / NS_PER_SECOND
        if result.first_ns is not None else None,
        'analysis_end_s': (result.last_ns - data.start_ns) / NS_PER_SECOND
        if result.last_ns is not None else None,
        'analysis_duration_s': result.duration_ns / NS_PER_SECOND,
        'normal_seconds': (result.duration_ns - missing) / NS_PER_SECOND if known else None,
        'missing_seconds': missing / NS_PER_SECOND if known else None,
        'gap_count': len(result.gaps) if known else None,
        'max_gap_seconds': max((g.duration_ns for g in result.gaps), default=0) / NS_PER_SECOND
        if known else None,
    }


def common_window(results: list[TopicResult]) -> tuple[int, int] | None:
    scored = [result for result in results if result.period_ns is not None]
    if not scored:
        return None
    start = max(result.first_ns for result in scored)
    end = min(result.last_ns for result in scored)
    return (start, end) if end > start else None


def gap_time_before(times: np.ndarray, gaps: list[dict]) -> np.ndarray:
    """Cumulative union-gap duration at each timestamp, without epoch float loss."""
    if not gaps:
        return np.zeros(len(times), dtype=np.int64)
    starts = np.array([gap['start_ns'] for gap in gaps], dtype=np.int64)
    ends = np.array([gap['end_ns'] for gap in gaps], dtype=np.int64)
    durations = ends - starts
    prefix = np.concatenate((np.array([0], dtype=np.int64), np.cumsum(durations)))
    indices = np.searchsorted(starts, times, side='right') - 1
    valid = indices >= 0
    answer = np.zeros(len(times), dtype=np.int64)
    current = indices[valid]
    answer[valid] = prefix[current] + np.minimum(times[valid] - starts[current], durations[current])
    return answer


def spatial_exposure(data: BagData, results: list[TopicResult], scale: float) -> dict:
    """Time-weighted normal/dropout exposure in fixed metric cells.

    Only recently observed Trunk coordinates are used. Long Trunk gaps are
    unlocated, never assigned repeatedly to the last position. Weighting by
    seconds instead of message counts also handles bags with different rates.
    """
    window = common_window(results)
    exposure = {'cell_size_m': MAP_CELL_METERS, 'cells': [], 'status': 'no_common_window',
                'normal_s': 0.0, 'dropout_s': 0.0, 'unlocated_s': 0.0, 'window_s': 0.0}
    if window is None:
        return exposure
    start, end = window
    exposure['window_s'] = exposure['unlocated_s'] = (end - start) / NS_PER_SECOND
    trunks = [result for result in results if data.topics[result.name].key.is_trunk]
    exposure['status'] = 'no_usable_trunk'
    if len(trunks) != 1 or trunks[0].period_ns is None:
        return exposure
    track = data.topics[trunks[0].name].trunk
    if track is None or not len(track.times) or len(track.frames) > 1:
        return exposure
    times = np.asarray(track.times, dtype=np.int64)
    order = np.argsort(times, kind='stable')
    times = times[order]
    # Keep the last valid coordinate when duplicate timestamps are present.
    unique = np.r_[np.diff(times) > 0, True]
    times, order = times[unique], order[unique]
    x = np.asarray(track.x)[order] * scale
    y = np.asarray(track.y)[order] * scale
    period = trunks[0].period_ns
    following = np.r_[times[1:], times[-1] + period]
    ends = np.where(following - times > GAP_FACTOR * period, times + period, following)
    starts, ends = np.maximum(times, start), np.minimum(ends, end)
    valid = (ends > starts) & np.isfinite(x) & np.isfinite(y)
    starts, ends, x, y = starts[valid], ends[valid], x[valid], y[valid]
    if not len(starts):
        return exposure
    gaps = merge_gaps([result for result in results if result.period_ns is not None])
    missing = (gap_time_before(ends, gaps) - gap_time_before(starts, gaps)) / NS_PER_SECOND
    durations = (ends - starts) / NS_PER_SECOND
    normal = np.maximum(0.0, durations - missing)
    coordinates = np.column_stack((np.floor(x / MAP_CELL_METERS), np.floor(y / MAP_CELL_METERS)))
    cells, inverse = np.unique(coordinates, axis=0, return_inverse=True)
    good = np.bincount(inverse, weights=normal)
    bad = np.bincount(inverse, weights=missing)
    good_x = np.bincount(inverse, weights=normal * x)
    good_y = np.bincount(inverse, weights=normal * y)
    for index, (ix, iy) in enumerate(cells):
        exposure['cells'].append({
            'ix': int(ix), 'iy': int(iy), 'normal_s': float(good[index]),
            'dropout_s': float(bad[index]),
            'normal_x_m': float(good_x[index] / good[index]) if good[index] > 0 else None,
            'normal_y_m': float(good_y[index] / good[index]) if good[index] > 0 else None,
        })
    exposure.update(status='ok', normal_s=float(normal.sum()), dropout_s=float(missing.sum()),
                    unlocated_s=max(0.0, exposure['window_s'] - float(durations.sum())))
    return exposure


def locate_episodes(
    data: BagData, results: list[TopicResult], scale: float,
) -> list[dict]:
    # Entirely absent/unmeasurable topics do not have a measurable dropout onset.
    episodes = merge_gaps([r for r in results if r.period_ns is not None])
    if not episodes:
        return []
    trunks = [r for r in results if data.topics[r.name].key.is_trunk]
    track = None
    period = None
    reason = 'no_trunk'
    if len(trunks) > 1:
        reason = 'ambiguous_trunk'
    elif trunks:
        track = data.topics[trunks[0].name].trunk
        period = trunks[0].period_ns
        reason = 'trunk_rate_unknown' if period is None else 'no_recent_trunk'
        if track is not None and len(track.frames) > 1:
            reason = 'trunk_frame_changed'
            track = None
    track_times = np.asarray(track.times if track else [], dtype=np.int64)
    order = np.argsort(track_times, kind='stable')
    track_times = track_times[order]
    events = []
    for episode in episodes:
        onset = episode['start_ns']
        event = {
            'body_group': results[0].group,
            'start_s': (onset - data.start_ns) / NS_PER_SECOND,
            'end_s': (episode['end_ns'] - data.start_ns) / NS_PER_SECOND,
            'duration_s': (episode['end_ns'] - onset) / NS_PER_SECOND,
            'affected_topics': sorted(episode['topics']),
            'x_m': None, 'y_m': None, 'position_method': reason,
            'trunk_sample_age_s': None, 'frame_id': None,
        }
        index = int(np.searchsorted(track_times, onset, side='right')) - 1
        if index >= 0 and period is not None:
            age = onset - int(track_times[index])
            if age <= GAP_FACTOR * period:
                source = int(order[index])
                x, y = track.x[source] * scale, track.y[source] * scale
                if math.isfinite(x) and math.isfinite(y):
                    trunk_missing = any(g.start_ns <= onset < g.end_ns for g in trunks[0].gaps)
                    event.update(
                        x_m=x, y_m=y, trunk_sample_age_s=age / NS_PER_SECOND,
                        position_method='last_before_trunk_gap' if trunk_missing else 'trunk_near_onset',
                        frame_id=next(iter(track.frames), ''),
                    )
        events.append(event)
    return events


def analyze_bag(data: BagData, scale_to_meters: float) -> dict:
    duration_ns = data.end_ns - data.start_ns
    if duration_ns < 0:
        raise ValueError('bag end precedes bag start')
    candidates = defaultdict(int)
    for samples in data.topics.values():
        candidates[samples.key.group] += len(samples.times)
    active = sorted((group for group, count in candidates.items() if count),
                    key=lambda group: (-candidates[group], group))
    selected = active[0] if active else None
    warnings = list(data.warnings)
    if len(active) > 1:
        warnings.append(f'여러 활성 그룹 중 메시지가 가장 많은 {selected}만 분석합니다. '
                        f'다른 활성 그룹 {len(active) - 1}개는 제외합니다.')
    results = []
    topic_rows, gap_rows, body_rows, events = [], [], [], []
    for name in sorted(data.topics):
        if data.topics[name].key.group != selected:
            continue
        result = analyze_topic(data.topics[name], data.start_ns, data.end_ns)
        results.append(result)
        topic_rows.append(topic_row(result, data))
        for gap in result.gaps:
            gap_rows.append({
                'body_group': result.group, 'topic': name, 'kind': gap.kind,
                'start_s': (gap.start_ns - data.start_ns) / NS_PER_SECOND,
                'end_s': (gap.end_ns - data.start_ns) / NS_PER_SECOND,
                'duration_s': gap.duration_ns / NS_PER_SECOND,
            })
    known = []
    if results:
        known = [r.normal_percent for r in results if r.normal_percent is not None]
        strict = None
        window = common_window(results)
        if window is not None:
            edges = np.array(window, dtype=np.int64)
            gap_times = gap_time_before(edges, merge_gaps(results))
            strict = max(0.0, 100.0 * (1 - int(gap_times[1] - gap_times[0]) / (window[1] - window[0])))
        events = locate_episodes(data, results, scale_to_meters)
        body_rows.append({
            'body_group': selected, 'active': True, 'topics': len(results),
            'scored_topics': len(known), 'unscored_topics': len(results) - len(known),
            'never_received_topics': sum(r.message_count == 0 for r in results),
            'mean_normal_percent': sum(known) / len(known) if known else None,
            'all_scored_topics_normal_percent': strict,
            'dropout_episodes': len(events),
            'located_episodes': sum(e['x_m'] is not None for e in events),
        })
    if any(r['unscored_topics'] for r in body_rows):
        warnings.append('주기 판정 불가 토픽이 있습니다. 평균은 scored_topics만 대상으로 합니다.')
    if any(row['status'] == 'low_rate_support' for row in topic_rows):
        warnings.append('정상 간격 군집의 비중이 50% 미만인 토픽이 있습니다. rate_support를 확인하세요.')
    return {
        'bag': str(data.path),
        'status': 'ok' if selected else ('no_active_skeleton' if data.topics else 'no_skeleton_topics'),
        'selected_group': selected,
        'selection': {'rule': 'most_recorded_messages_then_lexical_group_name',
                      'active_candidates': [{'body_group': group, 'messages': candidates[group]}
                                            for group in active],
                      'inactive_group_count': sum(count == 0 for count in candidates.values())},
        'start_ns': data.start_ns, 'end_ns': data.end_ns,
        'duration_s': duration_ns / NS_PER_SECOND,
        'active_body_groups': int(selected is not None),
        'active_topics': len(results), 'scored_active_topics': len(known),
        'mean_normal_percent': sum(known) / len(known) if known else None,
        'topics': topic_rows, 'bodies': body_rows, 'gaps': gap_rows, 'events': events,
        'spatial_exposure': spatial_exposure(data, results, scale_to_meters),
        'warnings': warnings,
    }
