"""World-frame assembly and interpolation for offline IMU predictions (xyzw, Z-up)."""

import numpy as np
from scipy.spatial.transform import Rotation

from .schema import ALIGNED, OBSERVED, heading_matrix


def unit(q):
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.divide(q, norm, out=np.full_like(q, np.nan), where=np.isfinite(norm) & (norm > 1e-8))


def multiply(a, b):
    x, w = a[..., :3], a[..., 3:]
    y, v = b[..., :3], b[..., 3:]
    return np.concatenate((v*x + w*y + np.cross(x, y), w*v - (x*y).sum(axis=-1, keepdims=True)), -1)


def inverse(q):
    return q * np.array([-1., -1., -1., 1.])


def slerp(a, b, fraction):
    a, b = unit(a), unit(b)
    dot = (a*b).sum(axis=-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    angle = np.arccos(np.clip(np.abs(dot), 0, 1))
    u = np.asarray(fraction)[..., None]
    # sinc gives finite coefficients even for identical endpoint rotations.
    scale = np.sinc(angle / np.pi)
    return unit(((1-u)*np.sinc((1-u)*angle/np.pi)*a + u*np.sinc(u*angle/np.pi)*b) / scale)


def mat_to_quat(m):
    """Preserve missing rotations when converting an entire model trajectory."""
    valid = np.isfinite(m).all(axis=(-2, -1))
    out = np.full(m.shape[:-2] + (4,), np.nan)
    if valid.any():
        out[valid] = Rotation.from_matrix(m[valid]).as_quat()
    return out


def rotate(q, v):
    x = q[..., :3]
    cross = 2*np.cross(x, v)
    return v + q[..., 3:]*cross + np.cross(x, cross)


def sample(times, values, at, rotation=False):
    """Interpolate one vector or quaternion time series. Keep NaN barriers and exact endpoints."""
    at = np.asarray(at, dtype=np.int64)
    result = np.full((len(at), values.shape[-1]), np.nan)
    if not len(times):
        return result
    hi = np.searchsorted(times, at)
    safe = np.minimum(hi, len(times)-1)
    exact = times[safe] == at
    result[exact] = values[safe[exact]]
    between = (~exact) & (hi > 0) & (hi < len(times))
    h = hi[between]
    l = h-1
    u = (at[between] - times[l]) / (times[h] - times[l])
    if rotation:
        result[between] = slerp(values[l], values[h], u)
    else:
        result[between] = (1-u[:, None])*values[l] + u[:, None]*values[h]
    return result


def _holes(valid):
    edges = np.flatnonzero(np.diff(np.r_[True, valid, True]))
    return zip(edges[::2]-1, edges[1::2])


def _bridgeable(left, right, times, permitted, max_seconds):
    return (left >= 0 and right < len(times) and
            (times[right]-times[left]) <= round(max_seconds * 1e9) and permitted[left:right+1].all())


def _world_heading(times, observed, relative, orientation_pair, permitted, max_seconds, max_deg, names):
    left, right = names.index('LThigh'), names.index('RThigh')
    basis = heading_matrix(observed[:, left], observed[:, right])
    yaw = np.arctan2(basis[:, 1, 0], basis[:, 0, 0])
    known = np.isfinite(yaw)
    # When thighs are unavailable fit a horizontal rigid transform to remaining origins.
    support = np.isfinite(relative[:, :, :2]).all(-1) & np.isfinite(observed[:, :, :2]).all(-1)
    count = support.sum(1)
    def centered(points):
        points = np.where(support[:, :, None], points[:, :, :2], 0.)
        centroid = points.sum(axis=1) / np.maximum(1, count[:, None])
        return np.where(support[:, :, None], points - centroid[:, None], 0.)
    p, q = centered(relative), centered(observed)
    dot = (p*q).sum((1, 2))
    cross = (p[:, :, 0]*q[:, :, 1] - p[:, :, 1]*q[:, :, 0]).sum(1)
    p2, q2 = (p*p).sum((1, 2)), (q*q).sum((1, 2))
    # Reject collapsed or inconsistent constellations. The fit must explain the visible yaw.
    fit = ((count >= 2) & (np.minimum(p2,q2) > count * .025**2) &
           (np.hypot(dot, cross) > .85*np.sqrt(p2*q2)))
    yaw = np.where(~known & fit, np.arctan2(cross,dot), yaw)
    # A surviving torso/pelvis rotation can still resolve yaw when all positions disappear.
    # The relative-to-world rotation must be close to pure yaw, with agreeing body references.
    measured, modeled = orientation_pair
    torso = [names.index('Trunk'), names.index('Pelvis')]
    frames = multiply(measured[:, torso], inverse(modeled[:, torso]))
    qx, qy, qz, qw = np.moveaxis(frames, -1, 0)
    usable = np.isfinite(frames).all(-1) & (1 - 2*(qx*qx + qy*qy) > np.cos(np.deg2rad(20.)))
    a = np.arctan2(2*qz*qw, qw*qw - qz*qz)
    unit_complex = np.where(usable, np.exp(1j*a), 0).sum(axis=1)
    agree = np.abs(unit_complex) > np.maximum(usable.sum(axis=1), 1)*np.cos(np.deg2rad(15.))
    yaw = np.where(~np.isfinite(yaw) & agree, np.angle(unit_complex), yaw)
    for lo, hi in _holes(np.isfinite(yaw)):
        if not _bridgeable(lo, hi, times, permitted, max_seconds):
            continue
        delta = np.arctan2(np.sin(yaw[hi]-yaw[lo]), np.cos(yaw[hi]-yaw[lo]))
        if abs(delta) >= np.deg2rad(max_deg):
            continue
        u = (times[lo+1:hi]-times[lo]) / (times[hi]-times[lo])
        yaw[lo+1:hi] = yaw[lo] + u*delta
    return yaw


def world_predictions(data, predictions, permitted, max_seconds, max_deg, use_trunk=True):
    """Build world trajectories from surviving observations and normalized model heads.

    Return position/quaternion arrays for all model times, including model estimates
    at observation boundaries. Unsupported translations or headings remain NaN.
    """
    times = np.asarray(data['time_ns'])
    names = list(map(str, data['segment_names']))
    relative = np.asarray(predictions['pose'], float)
    quaternion = predictions.get('quaternions')
    if quaternion is None:
        quaternion = mat_to_quat(np.asarray(predictions['rotation'], float))
    trunk = np.asarray(predictions['trunk'], float)
    expected = (len(times), len(names))
    if relative.shape != expected+(3,) or quaternion.shape != expected+(4,) or trunk.shape != (len(times),4):
        raise ValueError('prediction shapes must be [T,J,3], [T,J,3,3], [T,4]')
    pos_mask = np.isin(data['pos_source'], (OBSERVED, ALIGNED))
    rot_mask = np.isin(data['rot_source'], (OBSERVED, ALIGNED))
    observed = np.where(pos_mask[:,:,None], data['mocap_pos'], np.nan)
    measured_q = unit(np.where(rot_mask[:, :, None], data['mocap_quat'], np.nan))
    yaw = _world_heading(times, observed, relative, (measured_q, quaternion), permitted,
                         max_seconds, max_deg, names)
    qyaw = np.stack((np.zeros_like(yaw), np.zeros_like(yaw), np.sin(.5*yaw), np.cos(.5*yaw)), -1)
    displacement = rotate(qyaw[:, None], relative)
    world_q = unit(multiply(qyaw[:, None], quaternion))
    pelvis, body = names.index('Pelvis'), names.index('Trunk')
    root = observed[:, pelvis].copy()
    trunk_obs = observed[:, body]
    # Use remaining known origins for translation, prioritizing the observed trunk.
    need_root = ~np.isfinite(root).all(-1)
    have_trunk = np.isfinite(trunk_obs).all(-1)
    root[need_root & have_trunk] = (trunk_obs-displacement[:, body])[need_root & have_trunk]
    offsets = observed - displacement
    fit = need_root & ~have_trunk & np.isfinite(offsets).all(-1).any(axis=1)
    if fit.any():
        root[fit] = np.nanmedian(offsets[fit], axis=1)
    body_path = np.where(have_trunk[:, None], trunk_obs, root+displacement[:, body])
    use_q = np.isfinite(measured_q[:, body]).all(-1)
    body_q = np.where(use_q[:, None], measured_q[:, body], world_q[:, body])
    velocity = rotate(body_q, trunk[:, 1:])
    trajectory = body_path if use_trunk else root
    for lo, hi in _holes(np.isfinite(trajectory).all(-1)):
        if not _bridgeable(lo, hi, times, permitted, max_seconds):
            continue
        span = slice(lo, hi+1)
        u = ((times[span]-times[lo]) / (times[hi]-times[lo]))[:,None]
        if not use_trunk:
            root[lo+1:hi] = (1-u[1:-1])*root[lo] + u[1:-1]*root[hi]
            continue
        if not (np.isfinite(velocity[span,:2]).all() and np.isfinite(trunk[span,0]).all()):
            continue
        dt = np.diff(times[span]) * 1e-9
        step = .5*(velocity[lo:hi,:2]+velocity[lo+1:hi+1,:2])*dt[:,None]
        path = np.empty((len(dt)+1,3))
        path[:, :2] = body_path[lo,:2] + np.vstack((np.zeros(2), np.cumsum(step, axis=0)))
        path[:, 2] = trunk[span,0]
        path += (1-u)*(body_path[lo]-path[0]) + u*(body_path[hi]-path[-1])
        root[lo+1:hi] = path[1:-1] - displacement[lo+1:hi,body]
    world_pos = displacement + root[:,None]
    world_pos[~permitted] = np.nan
    world_q[~permitted] = np.nan
    return world_pos, world_q
