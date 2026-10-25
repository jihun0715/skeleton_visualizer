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
    duration = end_ns - start_ns
    if duration <= 0:
        result.status = 'zero_duration'
        return result
    if not len(times):
        result.status = 'no_messages'
        result.normal_percent = 0.0
        result.gaps = [Gap(start_ns, end_ns, 'no_messages')]
        return result
    period, support = estimate_period(times)
    result.period_ns, result.rate_support = period, support
    if period is None:
        if len(times) > MIN_INTERVALS:
            result.status = 'unstable_rate'
        return result
    result.status = 'ok' if support >= 0.5 else 'low_rate_support'
    threshold = period * GAP_FACTOR
    if int(times[0]) - start_ns > threshold:
        result.gaps.append(Gap(start_ns, int(times[0]), 'leading'))
    gap_indices = np.flatnonzero(np.diff(times) > threshold)
    for index in gap_indices:
        # The first normal period after a received message is not missing time.
        result.gaps.append(Gap(int(times[index]) + period, int(times[index + 1]), 'internal'))
    if end_ns - int(times[-1]) > threshold:
        result.gaps.append(Gap(int(times[-1]) + period, end_ns, 'trailing'))
    missing_ns = sum(gap.duration_ns for gap in result.gaps)
    result.normal_percent = max(0.0, min(100.0, 100.0 * (1 - missing_ns / duration)))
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


def topic_row(result: TopicResult, duration_ns: int) -> dict:
    missing = sum(gap.duration_ns for gap in result.gaps)
    known = result.normal_percent is not None
    return {
        'body_group': result.group, 'topic': result.name, 'status': result.status,
        'messages': result.message_count, 'unique_timestamps': result.unique_count,
        'duplicate_timestamps': result.message_count - result.unique_count,
        'out_of_order_messages': result.out_of_order_count,
        'normal_hz': result.normal_hz, 'rate_support': result.rate_support,
        'normal_percent': result.normal_percent,
        'bag_duration_s': duration_ns / NS_PER_SECOND,
        'normal_seconds': (duration_ns - missing) / NS_PER_SECOND if known else None,
        'missing_seconds': missing / NS_PER_SECOND if known else None,
        'gap_count': len(result.gaps) if known else None,
        'max_gap_seconds': max((g.duration_ns for g in result.gaps), default=0) / NS_PER_SECOND
        if known else None,
    }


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
    groups = defaultdict(list)
    topic_rows, gap_rows, body_rows, events = [], [], [], []
    for name in sorted(data.topics):
        result = analyze_topic(data.topics[name], data.start_ns, data.end_ns)
        groups[result.group].append(result)
        topic_rows.append(topic_row(result, duration_ns))
        for gap in result.gaps:
            gap_rows.append({
                'body_group': result.group, 'topic': name, 'kind': gap.kind,
                'start_s': (gap.start_ns - data.start_ns) / NS_PER_SECOND,
                'end_s': (gap.end_ns - data.start_ns) / NS_PER_SECOND,
                'duration_s': gap.duration_ns / NS_PER_SECOND,
            })
    active_values = []
    active_topics = 0
    for group, results in sorted(groups.items()):
        active = any(r.message_count for r in results)
        known = [r.normal_percent for r in results if r.normal_percent is not None]
        strict = None
        if len(known) == len(results) and duration_ns > 0:
            missing = sum(item['end_ns'] - item['start_ns'] for item in merge_gaps(results))
            strict = max(0.0, 100.0 * (1 - missing / duration_ns))
        body_events = locate_episodes(data, results, scale_to_meters) if active else []
        events.extend(body_events)
        body_rows.append({
            'body_group': group, 'active': active, 'topics': len(results),
            'scored_topics': len(known), 'unscored_topics': len(results) - len(known),
            'never_received_topics': sum(r.message_count == 0 for r in results),
            'mean_normal_percent': sum(known) / len(known) if known else None,
            'all_topics_normal_percent': strict,
            'dropout_episodes': len(body_events),
            'located_episodes': sum(e['x_m'] is not None for e in body_events),
        })
        if active:
            active_values.extend(known)
            active_topics += len(results)
    warnings = list(data.warnings)
    if any(r['unscored_topics'] for r in body_rows):
        warnings.append('주기 판정 불가 토픽이 있습니다. 평균은 scored_topics만 대상으로 합니다.')
    if any(row['status'] == 'low_rate_support' for row in topic_rows):
        warnings.append('정상 간격 군집의 비중이 50% 미만인 토픽이 있습니다. rate_support를 확인하세요.')
    return {
        'bag': str(data.path),
        'status': 'ok' if data.topics else 'no_skeleton_topics',
        'start_ns': data.start_ns, 'end_ns': data.end_ns,
        'duration_s': duration_ns / NS_PER_SECOND,
        'active_body_groups': sum(row['active'] for row in body_rows),
        'active_topics': active_topics, 'scored_active_topics': len(active_values),
        'mean_normal_percent': sum(active_values) / len(active_values) if active_values else None,
        'topics': topic_rows, 'bodies': body_rows, 'gaps': gap_rows, 'events': events,
        'warnings': warnings,
    }
