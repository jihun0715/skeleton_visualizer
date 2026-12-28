"""Repair a continuous trial using independent raw-packet boundaries per component."""

import numpy as np

from .alignment import align_stream, packet_period, valid_rows
from .repair_geometry import inverse, mat_to_quat, multiply, sample, slerp, unit, world_predictions
from .schema import FILLED, MISSING, OBSERVED, SEGMENTS


def _prediction_coverage(data, predictions):
    # Use the same 100 ms alignment and selected channels as model input. The
    # conversion-time masks in existing trials use a stricter cadence threshold.
    if 'imu_valid' in predictions:
        covered = np.asarray(predictions['imu_valid'], dtype=bool)
        if covered.shape != data['time_ns'].shape:
            raise ValueError('prediction imu_valid mask must have shape [T]')
    else:
        # External predictions may only have the trial's original IMU masks.
        covered = data['acc_valid'].all(1) & data['gyro_valid'].all(1)
    if 'valid' in predictions:
        valid = np.asarray(predictions['valid'], dtype=bool)
        if valid.shape != covered.shape:
            raise ValueError('prediction valid mask must have shape [T]')
        # Shared evaluation arrays are read-only. A valid frame still needs a window.
        covered = covered & valid
    return covered


def validate_policy(policy, segment_names=None):
    """Validate ordered rules. Missing selectors mean all; (min_seconds, max_seconds]."""
    if policy is None:
        return None
    if not isinstance(policy, list):
        raise ValueError('policy must be a list of repair rules')
    allowed = {'segments', 'components', 'min_seconds', 'max_seconds', 'method'}
    segments = set(SEGMENTS if segment_names is None else segment_names)
    normalized = []
    for index, rule in enumerate(policy):
        if not isinstance(rule, dict) or set(rule) - allowed:
            raise ValueError(f'policy rule {index}: must be an object with recognized fields')
        method = rule.get('method')
        if not isinstance(method, str) or method.upper() not in ('A', 'B', 'C', 'D'):
            raise ValueError(f'policy rule {index}: expected method A, B, C or D')
        lower, upper = rule.get('min_seconds', 0), rule.get('max_seconds')
        if any(isinstance(n, bool) or not isinstance(n, (int, float)) or not np.isfinite(n)
               for n in (lower, upper)) or lower < 0 or lower >= upper:
            raise ValueError(f'policy rule {index}: expected finite 0 <= min_seconds < max_seconds')
        clean = {'method': method.upper(), 'min_seconds': float(lower), 'max_seconds': float(upper)}
        for key, domain in [('segments', segments), ('components', {'position', 'rotation'})]:
            if key in rule:
                names = rule[key]
                if (not isinstance(names, list) or not names
                        or any(not isinstance(name, str) or name not in domain for name in names)):
                    raise ValueError(f'policy rule {index}: invalid {key}')
                clean[key] = list(names)
        normalized.append(clean)
    return normalized


def needs_predictions(method='D', policy=None):
    """An A-only (or empty) policy may run without a checkpoint."""
    return (method.upper() != 'A' if policy is None
            else any(rule['method'] != 'A' for rule in validate_policy(policy)))


def _select_method(policy, default, segment, component, duration_ns):
    if policy is None:
        return default
    for rule in policy:
        if 'segments' in rule and segment not in rule['segments']:
            continue
        if 'components' in rule and component not in rule['components']:
            continue
        if round(rule['min_seconds'] * 1e9) < duration_ns <= round(rule['max_seconds'] * 1e9):
            return rule['method']
    return None


def _residual(a, b, rotation):
    if not np.isfinite(b).all():
        return None
    if rotation:
        dot = abs(float(unit(a) @ unit(b)))
        return float(np.rad2deg(2*np.arccos(np.clip(dot, 0., 1.))))
    return float(np.linalg.norm(a-b))


def _endpoint_slope(raw_times, raw_values, index, direction, period, grid, model):
    """Fit the velocity of the *residual*, using only adjacent exterior observations."""
    rows = [index]
    for step in range(1, 4):
        i = index + direction*step
        if i < 0 or i >= len(raw_times) or not np.isfinite(raw_values[i]).all():
            break
        if abs(int(raw_times[i]-raw_times[rows[-1]])) > 1.5*period:
            break
        rows.append(i)
    if len(rows) < 2:
        return None
    t = raw_times[rows]
    residual = raw_values[rows] - sample(grid, model, t)
    ok = np.isfinite(residual).all(-1)
    if not ok[0] or ok.sum() < 2:
        return None
    seconds = (t[ok] - t[0])*1e-9
    centered = seconds - seconds.mean()
    return centered @ residual[ok] / (centered @ centered)


def _interior_curve(method, is_rot, at, bounds, anchors, grid, model_times, model, modeled_bounds,
                    slopes=None):
    left, right = bounds
    u = (at-left) / (right-left)
    if method == 'A':
        return sample(bounds, anchors, at, is_rot)
    if method == 'B':
        interior = grid[(grid > left) & (grid < right)]
        # Pick nearest output frames; for a sub-frame raw gap sample the model at thirds.
        fractions = left + np.rint(np.array([1/3, 2/3])*(right-left)).astype(np.int64)
        knots = (interior[np.argmin(np.abs(interior[:,None]-fractions), axis=0)]
                 if len(interior) else fractions)
        knots = np.unique(knots[(knots > left) & (knots < right)])
        if not len(knots):
            return np.full((len(at), anchors.shape[1]), np.nan)
        values = sample(model_times, model, knots, is_rot)
        return sample(np.r_[left,knots,right], np.vstack((anchors[0],values,anchors[1])), at, is_rot)
    values = sample(model_times, model, at, is_rot)
    if method == 'C':
        return values
    if is_rot:
        residual = multiply(unit(anchors), inverse(unit(modeled_bounds)))
        return unit(multiply(slerp(residual[0], residual[1], u), values))
    e0, e1 = anchors - modeled_bounds
    u = u[:, None]
    if slopes is None:
        return values + (1-u)*e0 + u*e1
    duration = (right-left)*1e-9
    return (values + (2*u**3-3*u**2+1)*e0 + (-2*u**3+3*u**2)*e1
            + duration*((u**3-2*u**2+u)*slopes[0] + (u**3-u**2)*slopes[1]))


def _gap_targets(grid, grid_source, raw_times, raw_valid):
    """Group grid targets and invalid raw packets by their true, surviving anchors."""
    gi = np.flatnonzero(grid_source == MISSING)
    ri = np.flatnonzero(~raw_valid)
    targets = np.r_[grid[gi], raw_times[ri]]
    anchors = np.flatnonzero(raw_valid)
    bins = np.searchsorted(raw_times[anchors], targets)
    order = np.argsort(bins, kind='stable')
    for rows in np.split(order, np.flatnonzero(np.diff(bins[order]))+1):
        if not len(rows):
            continue
        b = bins[rows[0]]
        left = int(anchors[b-1]) if b else None
        right = int(anchors[b]) if b < len(anchors) else None
        yield left, right, gi[rows[rows < len(gi)]], ri[rows[rows >= len(gi)]-len(gi)]


def _world_at_anchors(data, predictions, covered, max_seconds, max_deg, use_trunk):
    """Lift to world at actual anchor timestamps, including off-grid full-body boundaries.

    The model still runs only on the native IMU grid. At an off-grid anchor its
    canonical prediction is interpolated, and the observed reference is evaluated
    at that same instant using only valid raw packets. This also prevents a true
    one-second gap from becoming a 1.02-second root bridge on a 50 Hz grid.
    """
    grid = data['time_ns']
    boundary_times = set()
    segments = len(data['segment_names'])
    for j in range(segments):
        times = data[f'raw_time_{j}']
        for field, kind in (('pos', 'pos'), ('quat', 'rot')):
            good = valid_rows(data[f'raw_{field}_{j}'], quaternion=(kind == 'rot'))
            for left, right, _, _ in _gap_targets(grid, data[f'{kind}_source'][:, j], times, good):
                if left is not None and right is not None:
                    boundary_times.update((times[left], times[right]))
    additions = np.setdiff1d(np.asarray(sorted(boundary_times), dtype=np.int64), grid, assume_unique=True)
    additions = additions[(additions > grid[0]) & (additions < grid[-1])]
    if not len(additions):
        return grid, *world_predictions(data, predictions, covered, max_seconds, max_deg, use_trunk)
    times = np.union1d(grid, additions)
    original_rows = np.searchsorted(times, grid)
    extra_rows = np.searchsorted(times, additions)

    def extend(values, extras):
        output = np.empty((len(times),) + values.shape[1:], dtype=values.dtype)
        output[original_rows] = values
        output[extra_rows] = extras
        return output

    augmented = {'time_ns': times, 'segment_names': data['segment_names']}
    for key, kind, width, rot in [('pos','pos',3,False), ('quat','rot',4,True)]:
        extra_values = np.full((len(additions), segments, width), np.nan)
        extra_sources = np.zeros((len(additions), segments), np.uint8)
        for j in range(segments):
            raw_t = data[f'raw_time_{j}']
            period, _ = packet_period(raw_t)
            extra_values[:, j], extra_sources[:, j] = align_stream(
                raw_t, data[f'raw_{key}_{j}'], additions, period, quaternion=rot)
        augmented[f'mocap_{key}'] = extend(data[f'mocap_{key}'], extra_values)
        augmented[f'{kind}_source'] = extend(data[f'{kind}_source'], extra_sources)

    relative = predictions['pose']
    interp = sample(grid, relative.reshape(len(grid), -1), additions)
    quaternions = mat_to_quat(predictions['rotation'])
    q_extra = np.stack([sample(grid, quaternions[:, j], additions, rotation=True)
                        for j in range(segments)], axis=1)
    heads = {'pose': extend(relative, interp.reshape(-1, segments, 3)),
             'quaternions': extend(quaternions, q_extra),
             'trunk': extend(predictions['trunk'], sample(grid, predictions['trunk'], additions))}
    hi = np.searchsorted(grid, additions)
    allowed = extend(covered, covered[hi-1] & covered[hi])
    return times, *world_predictions(augmented, heads, allowed, max_seconds, max_deg, use_trunk)


def _repair_component(result, j, is_rot, model_times, model, covered, config, events):
    kind = 'rot' if is_rot else 'pos'
    field = 'quat' if is_rot else 'pos'
    grid = result['time_ns']
    src = result[f'{kind}_source'][:, j]
    raw_times = np.asarray(result[f'raw_time_{j}'], dtype=np.int64)
    raw = np.asarray(result[f'raw_{field}_{j}'])
    good = valid_rows(raw, quaternion=is_rot)
    if len(raw) != len(raw_times) or np.any(np.diff(raw_times) <= 0):
        raise ValueError('raw times must be unique, sorted and match the component length')
    period, _ = packet_period(raw_times)
    raw_out = raw.copy()
    raw_sources = np.where(good, OBSERVED, MISSING).astype(np.uint8)
    raw_ids = np.zeros(len(raw), dtype=np.int32)
    result[f'raw_filled_{field}_{j}'] = raw_out
    result[f'raw_filled_{kind}_source_{j}'] = raw_sources
    result[f'raw_{kind}_gap_id_{j}'] = raw_ids
    filled = result[f'filled_{field}'][:,j]
    sources = result[f'filled_{kind}_source'][:,j]
    ids = result[f'{kind}_gap_id'][:,j]
    default_method = config['method'] if config['policy'] is None else None
    for left, right, gi, ri in _gap_targets(grid, src, raw_times, good):
        gid = len(events)+1
        ids[gi], raw_ids[ri] = gid, gid
        at = np.r_[grid[gi],raw_times[ri]]
        left_ns = None if left is None else int(raw_times[left])
        right_ns = None if right is None else int(raw_times[right])
        event = dict(gap_id=gid, segment=str(result['segment_names'][j]),
                     component='rotation' if is_rot else 'position', method=default_method,
                     left_ns=left_ns, right_ns=right_ns, start_ns=int(at.min()), end_ns=int(at.max()),
                     gap_seconds=None, grid_samples=len(gi), raw_samples=len(ri), status='deferred',
                     reason=None, left_residual=None, right_residual=None,
                     residual_unit='deg' if is_rot else 'm')
        events.append(event)
        if left is None or right is None:
            event['reason'] = 'missing_boundary'
            continue
        bounds = np.array([left_ns, right_ns], dtype=np.int64)
        duration_ns = right_ns - left_ns
        event['gap_seconds'] = duration_ns / 1e9
        method = _select_method(config['policy'], default_method, event['segment'],
                                event['component'], duration_ns)
        event['method'] = method
        if method is None:
            event['reason'] = 'outside_policy'
            continue
        if duration_ns > round(config['max_gap_seconds'] * 1e9):
            event['reason'] = 'gap_too_long'
            continue
        if period is None and not len(ri):
            # Without a normal measured cadence an inter-packet interval alone is ambiguous.
            event['reason'] = 'unknown_packet_period'
            continue
        anchors = raw[[left,right]]
        modeled = None
        slopes = None
        if method != 'A':
            lo = max(0, np.searchsorted(grid, left_ns, side='right')-1)
            hi = min(len(grid), np.searchsorted(grid, right_ns)+1)
            if left_ns < grid[0] or right_ns > grid[-1] or not covered[lo:hi].all():
                event['reason'] = 'imu_or_model_coverage'
                continue
            modeled = sample(model_times, model, bounds, is_rot)
            residuals = [_residual(a, b, is_rot) for a, b in zip(anchors, modeled)]
            event['left_residual'], event['right_residual'] = residuals
            limit = config['max_rotation_residual_deg' if is_rot else 'max_position_residual_m']
            if (method == 'D' or limit is not None) and None in residuals:
                event['reason'] = 'world_reference_unavailable'
                continue
            if limit is not None and max(residuals) > limit:
                event['reason'] = 'boundary_residual_exceeds_limit'
                continue
            if method == 'D' and not is_rot and config['hermite']:
                if period is not None:
                    slopes = [_endpoint_slope(raw_times, raw, i, direction, period, model_times, model)
                              for i, direction in ((left,-1),(right,1))]
                    if any(slope is None for slope in slopes):
                        slopes = None
                event['position_correction'] = 'hermite' if slopes is not None else 'linear'
        values = _interior_curve(method, is_rot, at, bounds, anchors, grid, model_times, model, modeled, slopes)
        if not np.isfinite(values).all():
            event['reason'] = 'world_reference_unavailable'
            continue
        filled[gi] = values[:len(gi)]
        raw_out[ri] = values[len(gi):]
        sources[gi], raw_sources[ri] = FILLED, FILLED
        event['status'] = 'filled'


def repair_trial(data, predictions=None, *, method='D', max_gap_seconds=3., hermite=False,
                 max_heading_change_deg=120., max_position_residual_m=None,
                 max_rotation_residual_deg=None, use_trunk=True, policy=None):
    """Return (trial with filled arrays, JSON-serializable per-component gap events).

    Original arrays remain unchanged. Model predictions must already be aggregated on
    time_ns. Method A uses only mocap. Methods B–D additionally require continuous
    IMU and model coverage. Relative model outputs survive even if the world frame
    cannot be recovered. Filled-source codes match the continuous trial schema.
    """
    method = method.upper()
    if method not in ('A','B','C','D'):
        raise ValueError('method must be A, B, C or D')
    if not np.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
        raise ValueError('max_gap_seconds must be finite and positive')
    if not np.isfinite(max_heading_change_deg) or not 0 < max_heading_change_deg <= 180:
        raise ValueError('max_heading_change_deg must be in (0, 180]')
    for limit in (max_position_residual_m, max_rotation_residual_deg):
        if limit is not None and (not np.isfinite(limit) or limit < 0):
            raise ValueError('residual limits must be finite and nonnegative')
    policy = validate_policy(policy, data['segment_names'])
    config = dict(method=method, policy=policy, max_gap_seconds=max_gap_seconds, hermite=hermite,
                  max_position_residual_m=max_position_residual_m,
                  max_rotation_residual_deg=max_rotation_residual_deg)
    result = dict(data)
    result.update(filled_pos=data['mocap_pos'].copy(), filled_quat=data['mocap_quat'].copy(),
                  filled_pos_source=data['pos_source'].copy(), filled_rot_source=data['rot_source'].copy(),
                  pos_gap_id=np.zeros_like(data['pos_source'], dtype=np.int32),
                  rot_gap_id=np.zeros_like(data['rot_source'], dtype=np.int32))
    world_pos = world_rot = model_times = covered = None
    if needs_predictions(method, policy):
        if predictions is None:
            raise ValueError('selected repair methods require IMU predictions')
        covered = _prediction_coverage(data, predictions)
        model_times, world_pos, world_rot = _world_at_anchors(
            data, predictions, covered, max_gap_seconds, max_heading_change_deg, use_trunk)
        result['relative_pose'] = np.where(covered[:,None,None], predictions['pose'], np.nan)
        result['relative_rotation'] = np.where(covered[:,None,None,None], predictions['rotation'], np.nan)
    events = []
    for j in range(len(data['segment_names'])):
        _repair_component(result, j, False, model_times, None if world_pos is None else world_pos[:,j],
                          covered, config, events)
        _repair_component(result, j, True, model_times, None if world_rot is None else world_rot[:,j],
                          covered, config, events)
    return result, events
