"""Resample original recorded nanoseconds without bridging missing packets."""

import numpy as np

from .schema import MISSING, OBSERVED, ALIGNED, trunk_targets

MODEL_MAX_GAP_NS = 100_000_000


def packet_period(times):
    """Estimate a normal period from the dominant cluster of positive intervals."""
    dt = np.diff(times)
    if len(dt) < 5:
        return None, None
    bins = np.floor(np.log(dt.astype(float)) / np.log(1.1)).astype(int)
    first = bins.min()
    counts = np.bincount(bins - first)
    center = first + np.argmax(np.convolve(np.pad(counts, 1), [1, 1, 1], mode='valid'))
    cluster = dt[np.abs(bins - center) <= 1]
    typical = np.median(cluster)
    normal = dt[np.abs(dt - typical) <= 0.20 * typical]
    support = len(normal) / len(dt)
    if len(normal) < 5 or support < 0.15:
        return None, support
    return int(round(np.median(normal))), support


def valid_rows(values, quaternion=False):
    good = np.isfinite(values).all(axis=1)
    if quaternion:
        magnitude = np.linalg.norm(values, axis=1)
        good &= np.isfinite(magnitude) & (magnitude > 1e-8)
    return good


def motion_flags(times, values, period, quaternion=False):
    """Flag long exact holds and atypically fast intervals, without invalidating observations."""
    flags = np.zeros(len(times), dtype=np.uint8)
    if period is None or len(times) < 2:
        return flags
    good = valid_rows(values, quaternion)
    dt = np.diff(times)
    adjacent = (dt <= 1.5 * period) & good[:-1] & good[1:]
    change = np.full(len(dt), np.nan)
    a, b = values[:-1][adjacent], values[1:][adjacent]
    if quaternion:
        a = a / np.linalg.norm(a, axis=1, keepdims=True)
        b = b / np.linalg.norm(b, axis=1, keepdims=True)
        b *= np.where(np.sum(a * b, axis=1, keepdims=True) < 0, -1., 1.)
        change[adjacent] = 4 * np.arcsin(np.clip(np.linalg.norm(a-b, axis=1) / 2, 0, 1))
    else:
        change[adjacent] = np.linalg.norm(a-b, axis=1)
    identical = change <= 1e-10
    edges = np.flatnonzero(np.diff(np.r_[False, identical, False]))
    for start, stop in edges.reshape(-1, 2):
        if times[stop] - times[start] >= 500_000_000:
            flags[start:stop+1] |= 1
    if adjacent.sum() >= 20:
        speeds = change / (dt * 1e-9)
        low, high = np.percentile(speeds[adjacent], [25, 75])
        # A noise-free stationary segment has zero IQR. Flag only changes above a physical floor.
        floor = np.deg2rad(45.) if quaternion else 0.25
        jumps = speeds > max(floor, high + 6 * (high-low))
        flags[np.flatnonzero(jumps) + 1] |= 2
    return flags


def align_stream(times, values, grid, period=None, quaternion=False, *, max_gap_ns=None):
    """Vectorized exact matches and adjacent-packet interpolation. No extrapolation."""
    result = np.full((len(grid), values.shape[1]), np.nan)
    source = np.full(len(grid), MISSING, dtype=np.uint8)
    if not len(times):
        return result, source
    right = np.minimum(np.searchsorted(times, grid), len(times) - 1)
    left = np.maximum(right - 1, 0)
    good = valid_rows(values, quaternion)
    if quaternion:
        values = values.copy()
        values[good] /= np.linalg.norm(values[good], axis=1, keepdims=True)
    exact = (times[right] == grid) & good[right]
    source[exact] = OBSERVED
    result[exact] = values[right[exact]]
    if max_gap_ns is None:
        if period is None:
            return result, source
        max_gap_ns = 1.5 * period
    span = times[right] - times[left]
    between = ((times[left] < grid) & (grid < times[right]) & (span <= max_gap_ns)
               & good[left] & good[right])
    if not between.any():
        return result, source
    a, b = values[left[between]], values[right[between]]
    u = ((grid[between] - times[left[between]]) / span[between])[:, None]
    if quaternion:
        dots = np.sum(a * b, axis=1, keepdims=True)
        b = np.where(dots < 0, -b, b)
        angles = np.arccos(np.clip(np.abs(dots), 0.0, 1.0))
        # sinc form of SLERP stays defined for identical quaternion endpoints.
        a_weight = (1 - u) * np.sinc((1 - u) * angles / np.pi)
        b_weight = u * np.sinc(u * angles / np.pi)
        blended = a_weight * a + b_weight * b
        result[between] = blended / np.linalg.norm(blended, axis=1, keepdims=True)
    else:
        result[between] = a + u * (b - a)
    source[between] = ALIGNED
    return result, source


def aligned_mocap(data, *, max_gap_ns=None):
    """Build a fresh mocap grid from raw packets without changing the source trial."""
    grid = data['time_ns']
    result = {'time_ns': grid, 'segment_names': data['segment_names']}
    count = len(result['segment_names'])
    for output, raw, flag, width in [('mocap_pos', 'raw_pos', 'pos_source', 3),
                                     ('mocap_quat', 'raw_quat', 'rot_source', 4)]:
        values = np.full((len(grid), count, width), np.nan, np.float32)
        sources = np.full(values.shape[:2], MISSING, dtype=np.uint8)
        for j in range(count):
            times = data[f'raw_time_{j}']
            period = packet_period(times)[0] if max_gap_ns is None else None
            values[:, j], sources[:, j] = align_stream(
                times, data[f'{raw}_{j}'], grid, period, quaternion=width == 4, max_gap_ns=max_gap_ns)
        result[output], result[flag] = values, sources
    result['trunk_motion'], result['trunk_motion_valid'] = trunk_targets(result)
    return result


def regrid_mocap(data):
    """Refresh the observation masks used to detect and repair gaps."""
    data.update(aligned_mocap(data))
