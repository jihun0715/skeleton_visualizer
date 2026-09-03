"""Resolve cached mocap poses into one meter-based target frame."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Optional, Tuple

from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros import Buffer, TransformException

from .models import GraphConfig, SourceConfig
from .pose_cache import CachedPose


QuaternionTuple = Tuple[float, float, float, float]
VectorTuple = Tuple[float, float, float]
WarningCallback = Callable[[str, str], None]


@dataclass(frozen=True)
class ResolvedPose:
    """A source pose expressed in meters in the configured target frame."""

    source_id: str
    position_m: VectorTuple
    orientation_xyzw: Optional[QuaternionTuple]
    effective_stamp_ns: int


def _normalize_quaternion(values: QuaternionTuple) -> Optional[QuaternionTuple]:
    """Return a unit quaternion, or None when the input is unusable."""
    if not all(math.isfinite(value) for value in values):
        return None
    norm = math.sqrt(sum(value * value for value in values))
    if norm < 1.0e-9:
        return None
    return tuple(value / norm for value in values)  # type: ignore[return-value]


def _multiply_quaternions(left: QuaternionTuple, right: QuaternionTuple) -> QuaternionTuple:
    """Compose two XYZW quaternions."""
    lx, ly, lz, lw = left
    rx, ry, rz, rw = right
    return (
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
        lw * rw - lx * rx - ly * ry - lz * rz,
    )


def _rotate_vector(rotation: QuaternionTuple, vector: VectorTuple) -> VectorTuple:
    """Rotate a 3-D vector by a normalized XYZW quaternion."""
    qx, qy, qz, qw = rotation
    vx, vy, vz = vector
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


class FrameTransformer:
    """Apply unit conversion and an exact-stamp tf2 transform to one pose."""

    def __init__(
        self,
        graph: GraphConfig,
        tf_buffer: Buffer,
        warn: Optional[WarningCallback] = None,
    ) -> None:
        """Store the validated graph and tf2 lookup dependency."""
        self._graph = graph
        self._tf_buffer = tf_buffer
        self._warn = warn or (lambda _key, _message: None)

    def resolve(self, source: SourceConfig, sample: CachedPose) -> Optional[ResolvedPose]:
        """Resolve a cached sample, returning None when it is unsafe to display."""
        message = sample.message
        raw_position = message.pose.position
        position = (float(raw_position.x), float(raw_position.y), float(raw_position.z))
        if not all(math.isfinite(value) for value in position):
            self._warn(f'{source.id}:position', f'{source.id}: non-finite position ignored')
            return None

        position_m = tuple(
            value * self._graph.position_scale for value in position
        )
        # A configured override is authoritative.  Mocap bridges sometimes stamp
        # globally expressed poses with the tracked rigid body's link name (for
        # example ``imu_n_link``).  Treating that metadata as a TF source frame
        # makes every pose disappear when the link tree is not connected to the
        # visualization frame.  The graph profile knows the coordinate system of
        # its configured topics, so prefer it over inconsistent upstream labels.
        source_frame = (
            self._graph.frames.input_frame_override
            or str(message.header.frame_id).strip()
        )
        if not source_frame:
            self._warn(f'{source.id}:frame', f'{source.id}: empty frame_id ignored')
            return None

        stamp_ns = (
            int(message.header.stamp.sec) * 1_000_000_000
            + int(message.header.stamp.nanosec)
        )
        if stamp_ns < 0:
            self._warn(
                f'{source.id}:stamp',
                f'{source.id}: negative timestamp ignored',
            )
            return None
        if stamp_ns == 0:
            if self._graph.render.zero_stamp_policy == 'drop':
                self._warn(f'{source.id}:stamp', f'{source.id}: zero timestamp ignored')
                return None
            # Bag message callbacks can run before the first /clock callback.
            # A visualizer must not discard an otherwise valid pose because of
            # callback ordering, so steady receive time is a safe final fallback.
            stamp_ns = sample.receive_ros_ns or sample.receive_steady_ns
            self._warn(
                f'{source.id}:stamp_fallback',
                f'{source.id}: using receive time for a zero timestamp',
            )

        orientation = None
        if self._graph.render.show_axes:
            raw_orientation = message.pose.orientation
            orientation = _normalize_quaternion(
                (
                    float(raw_orientation.x),
                    float(raw_orientation.y),
                    float(raw_orientation.z),
                    float(raw_orientation.w),
                )
            )
            if orientation is None:
                self._warn(
                    f'{source.id}:orientation',
                    f'{source.id}: invalid quaternion; axes are hidden',
                )

        target_frame = self._graph.frames.target_frame
        if source_frame == target_frame:
            return ResolvedPose(source.id, position_m, orientation, stamp_ns)
        if not self._graph.frames.use_tf_transform:
            self._warn(
                f'{source.id}:tf_disabled',
                f'{source.id}: frame {source_frame!r} differs from target '
                f'{target_frame!r} while TF is disabled',
            )
            return None

        try:
            transform = self._tf_buffer.lookup_transform(
                target_frame,
                source_frame,
                Time(nanoseconds=stamp_ns),
                timeout=Duration(seconds=self._graph.frames.transform_timeout_sec),
            )
        except TransformException as error:
            self._warn(
                f'{source.id}:tf',
                f'{source.id}: exact-stamp TF {source_frame} -> {target_frame} unavailable: '
                f'{error}',
            )
            return None

        transform_rotation = _normalize_quaternion(
            (
                float(transform.transform.rotation.x),
                float(transform.transform.rotation.y),
                float(transform.transform.rotation.z),
                float(transform.transform.rotation.w),
            )
        )
        if transform_rotation is None:
            self._warn(f'{source.id}:tf_rotation', f'{source.id}: invalid TF rotation')
            return None

        rotated_position = _rotate_vector(transform_rotation, position_m)
        translation = transform.transform.translation
        translation_m = (
            float(translation.x),
            float(translation.y),
            float(translation.z),
        )
        if not all(math.isfinite(value) for value in translation_m):
            self._warn(
                f'{source.id}:tf_translation',
                f'{source.id}: non-finite TF translation ignored',
            )
            return None
        resolved_position = (
            rotated_position[0] + translation_m[0],
            rotated_position[1] + translation_m[1],
            rotated_position[2] + translation_m[2],
        )
        if not all(math.isfinite(value) for value in resolved_position):
            self._warn(
                f'{source.id}:resolved_position',
                f'{source.id}: non-finite transformed position ignored',
            )
            return None
        resolved_orientation = None
        if orientation is not None:
            resolved_orientation = _normalize_quaternion(
                _multiply_quaternions(transform_rotation, orientation)
            )
        return ResolvedPose(
            source.id,
            resolved_position,
            resolved_orientation,
            stamp_ns,
        )


__all__ = [
    'FrameTransformer',
    'ResolvedPose',
    '_multiply_quaternions',
    '_normalize_quaternion',
    '_rotate_vector',
]
