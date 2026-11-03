"""Segment-to-reference rotations and masked angular metrics (NumPy only)."""

import numpy as np


def quaternion_matrices(quaternions, valid):
    """Convert xyzw quaternions; invalid targets become masked identity matrices."""
    q = np.asarray(quaternions, dtype=np.float64)
    valid = np.asarray(valid)
    if q.shape[-1] != 4 or valid.shape != q.shape[:-1] or valid.dtype != np.bool_:
        raise ValueError("Quaternion targets need [...,4] xyzw and a matching boolean validity mask")
    norms = np.linalg.norm(q, axis=-1)
    usable = np.isfinite(q).all(axis=-1) & np.isfinite(norms) & (norms > 1e-8)
    if np.any(valid & ~usable):
        raise ValueError("mocap_quat has invalid values marked valid; regenerate this window")
    q = np.where(valid[..., None], q, np.array([0., 0., 0., 1.]))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack((
        1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w),
        2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w),
        2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y),
    ), axis=-1).reshape(*q.shape[:-1], 3, 3).astype(np.float32)


def project_to_so3(matrices):
    """Closest proper rotations, also used for averaging overlapping predictions."""
    u, _, vh = np.linalg.svd(np.asarray(matrices, dtype=np.float64))
    sign = np.linalg.det(u @ vh)
    u[..., :, -1] *= np.where(sign < 0, -1, 1)[..., None]
    return u @ vh


def angular_error_degrees(prediction, target):
    relative = np.einsum('...ji,...jk->...ik', target, prediction)
    skew = np.stack((relative[..., 2, 1] - relative[..., 1, 2],
                     relative[..., 0, 2] - relative[..., 2, 0],
                     relative[..., 1, 0] - relative[..., 0, 1]), axis=-1)
    sine = np.linalg.norm(skew, axis=-1) / 2
    cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    return np.rad2deg(np.arctan2(sine, cosine))


class OrientationMetrics:
    def __init__(self, segment_names):
        self.names = list(segment_names)
        self.sums = np.zeros(len(self.names), dtype=np.float64)
        self.counts = np.zeros(len(self.names), dtype=np.int64)

    def update(self, prediction, target, valid):
        error = angular_error_degrees(prediction, target)
        if error.shape != valid.shape or valid.dtype != np.bool_:
            raise ValueError("Orientation metrics require a boolean mask for each rotation")
        if not np.isfinite(error[valid]).all():
            raise ValueError("Non-finite orientation error")
        self.sums += np.where(valid, error, 0).reshape(-1, len(self.names)).sum(axis=0)
        self.counts += valid.reshape(-1, len(self.names)).sum(axis=0)

    def compute(self):
        lower = [i for i, name in enumerate(self.names)
                 if name in ("LThigh", "RThigh", "LShank", "RShank", "LFoot", "RFoot")]
        def mean(indices):
            count = self.counts[indices].sum()
            return float(self.sums[indices].sum() / count) if count else None
        return {
            "orientation_error_deg": mean(list(range(len(self.names)))),
            "lower_body_orientation_error_deg": mean(lower),
            "orientation_valid_count": int(self.counts.sum()),
            "per_segment_orientation_deg": {name: mean([i]) for i, name in enumerate(self.names)},
            "per_segment_orientation_count": dict(zip(self.names, self.counts.tolist())),
            "orientation_aggregation": "valid window-frame-segment weighted; includes pelvis; geodesic degrees",
        }
