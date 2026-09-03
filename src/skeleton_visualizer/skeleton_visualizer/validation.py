"""Strict conversion of YAML data into validated configuration models."""

import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Set, Tuple, Type, TypeVar

from .models import (
    BagConfig,
    Durability,
    FrameConfig,
    GraphConfig,
    History,
    InputPositionUnit,
    QosConfig,
    Reliability,
    RenderConfig,
    RuntimeConfig,
    RuntimeMode,
    SourceConfig,
    SourceRole,
    StaticTransformConfig,
    StaticTransformProvider,
    ZeroStampPolicy,
)


EnumType = TypeVar('EnumType')
_SOURCE_ID_PATTERN = re.compile(r'^[a-z][a-z0-9_]*$')
_TOPIC_PATTERN = re.compile(
    r'^/(?:[A-Za-z_][A-Za-z0-9_]*/)*[A-Za-z_][A-Za-z0-9_]*$'
)
_FRAME_PATTERN = re.compile(
    r'^[A-Za-z_][A-Za-z0-9_]*(?:/[A-Za-z_][A-Za-z0-9_]*)*$'
)


class ConfigError(ValueError):
    """A configuration error with a stable source and dotted key path."""

    def __init__(self, source: Path, key: str, message: str) -> None:
        """Build a path-aware error suitable for command-line diagnostics."""
        self.source = Path(source)
        self.key = key
        self.message = message
        super().__init__(f'{self.source}:{self.key}: {message}')


class _Reader:
    """Typed, path-aware access to one configuration document."""

    def __init__(self, source: Path) -> None:
        """Remember the configuration file used in validation errors."""
        self.source = Path(source)

    def error(self, key: str, message: str) -> ConfigError:
        return ConfigError(self.source, key, message)

    def mapping(self, value: Any, key: str) -> Mapping[str, Any]:
        if not isinstance(value, Mapping):
            raise self.error(key, 'must be a mapping')
        for raw_key in value:
            if not isinstance(raw_key, str):
                raise self.error(key, 'all keys must be strings')
        return value

    def sequence(self, value: Any, key: str) -> Sequence[Any]:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise self.error(key, 'must be a sequence')
        return value

    def keys(
        self,
        value: Mapping[str, Any],
        key: str,
        allowed: Iterable[str],
        required: Iterable[str],
    ) -> None:
        allowed_set = set(allowed)
        missing = sorted(set(required) - set(value))
        if missing:
            raise self.error(_join(key, missing[0]), 'required key is missing')
        unknown = sorted(set(value) - allowed_set)
        if unknown:
            raise self.error(_join(key, unknown[0]), 'unknown key')

    def string(self, value: Any, key: str, *, allow_empty: bool = False) -> str:
        if not isinstance(value, str):
            raise self.error(key, 'must be a string')
        if not allow_empty and not value.strip():
            raise self.error(key, 'must not be empty')
        return value.strip()

    def boolean(self, value: Any, key: str) -> bool:
        if type(value) is not bool:
            raise self.error(key, 'must be a boolean')
        return value

    def integer(
        self,
        value: Any,
        key: str,
        *,
        minimum: int = 0,
        maximum: Optional[int] = None,
    ) -> int:
        if type(value) is not int:
            raise self.error(key, 'must be an integer')
        if value < minimum:
            raise self.error(key, f'must be at least {minimum}')
        if maximum is not None and value > maximum:
            raise self.error(key, f'must be at most {maximum}')
        return value

    def number(
        self,
        value: Any,
        key: str,
        *,
        minimum: Optional[float] = None,
        maximum: Optional[float] = None,
        strictly_positive: bool = False,
    ) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise self.error(key, 'must be a finite number')
        converted = float(value)
        if not math.isfinite(converted):
            raise self.error(key, 'must be a finite number')
        if strictly_positive and converted <= 0.0:
            raise self.error(key, 'must be greater than zero')
        if minimum is not None and converted < minimum:
            raise self.error(key, f'must be at least {minimum}')
        if maximum is not None and converted > maximum:
            raise self.error(key, f'must be at most {maximum}')
        return converted

    def enum(self, value: Any, key: str, enum_type: Type[EnumType]) -> EnumType:
        raw = self.string(value, key)
        try:
            return enum_type(raw)  # type: ignore[call-arg]
        except ValueError as exc:
            choices = ', '.join(member.value for member in enum_type)  # type: ignore[attr-defined]
            raise self.error(key, f'must be one of: {choices}') from exc

    def frame(self, value: Any, key: str) -> str:
        frame = self.string(value, key)
        if not _FRAME_PATTERN.fullmatch(frame):
            raise self.error(
                key,
                'must be a relative TF frame name without whitespace or a leading slash',
            )
        return frame


def _join(prefix: str, child: str) -> str:
    return f'{prefix}.{child}' if prefix != '$' else f'$.{child}'


def _optional_string(
    reader: _Reader,
    mapping: Mapping[str, Any],
    key: str,
    field: str,
) -> Optional[str]:
    if field not in mapping:
        return None
    raw = reader.string(mapping[field], _join(key, field), allow_empty=True)
    return raw or None


def _vector3(
    reader: _Reader,
    value: Any,
    key: str,
) -> Tuple[float, float, float]:
    sequence = reader.sequence(value, key)
    if len(sequence) != 3:
        raise reader.error(key, 'must contain exactly three numbers')
    return (
        reader.number(sequence[0], f'{key}[0]'),
        reader.number(sequence[1], f'{key}[1]'),
        reader.number(sequence[2], f'{key}[2]'),
    )


def parse_graph_config(data: Any, source: Path) -> GraphConfig:
    """Validate decoded YAML data as a graph profile."""
    reader = _Reader(source)
    root = reader.mapping(data, '$')
    root_keys = {
        'schema_version',
        'profile_name',
        'input_position_unit',
        'frames',
        'render',
        'qos',
        'sources',
        'edges',
    }
    reader.keys(root, '$', root_keys, root_keys)

    schema_version = reader.integer(root['schema_version'], '$.schema_version')
    if schema_version != 1:
        raise reader.error('$.schema_version', 'only schema version 1 is supported')
    profile_name = reader.string(root['profile_name'], '$.profile_name')
    if not _SOURCE_ID_PATTERN.fullmatch(profile_name):
        raise reader.error(
            '$.profile_name', 'must match ^[a-z][a-z0-9_]*$'
        )
    position_unit = reader.enum(
        root['input_position_unit'],
        '$.input_position_unit',
        InputPositionUnit,
    )

    frames = _parse_frames(reader, root['frames'])
    render = _parse_render(reader, root['render'])
    qos = _parse_qos(reader, root['qos'])
    sources = _parse_sources(reader, root['sources'])
    edges = _parse_edges(reader, root['edges'], sources)

    return GraphConfig(
        schema_version=schema_version,
        profile_name=profile_name,
        input_position_unit=position_unit,
        frames=frames,
        render=render,
        qos=qos,
        sources=sources,
        edges=edges,
    )


def _parse_frames(reader: _Reader, value: Any) -> FrameConfig:
    key = '$.frames'
    mapping = reader.mapping(value, key)
    fields = {
        'target_frame',
        'input_frame_override',
        'use_tf_transform',
        'transform_timeout_sec',
    }
    reader.keys(mapping, key, fields, fields)
    override = reader.string(
        mapping['input_frame_override'],
        f'{key}.input_frame_override',
        allow_empty=True,
    )
    if override and not _FRAME_PATTERN.fullmatch(override):
        raise reader.error(
            f'{key}.input_frame_override',
            'must be a relative TF frame name without whitespace or a leading slash',
        )
    transform_timeout = reader.number(
        mapping['transform_timeout_sec'],
        f'{key}.transform_timeout_sec',
        minimum=0.0,
    )
    if transform_timeout != 0.0:
        raise reader.error(
            f'{key}.transform_timeout_sec',
            'must be 0.0 for non-blocking lookup in the single-threaded node',
        )
    return FrameConfig(
        target_frame=reader.frame(mapping['target_frame'], f'{key}.target_frame'),
        input_frame_override=override or None,
        use_tf_transform=reader.boolean(
            mapping['use_tf_transform'], f'{key}.use_tf_transform'
        ),
        transform_timeout_sec=transform_timeout,
    )


def _parse_render(reader: _Reader, value: Any) -> RenderConfig:
    key = '$.render'
    mapping = reader.mapping(value, key)
    fields = {
        'publish_rate_hz',
        'stale_timeout_sec',
        'max_endpoint_skew_sec',
        'zero_stamp_policy',
        'show_nodes',
        'show_bones',
        'show_labels',
        'show_axes',
        'node_diameter_m',
        'bone_width_m',
        'marker_lifetime_sec',
    }
    reader.keys(mapping, key, fields, fields)
    return RenderConfig(
        publish_rate_hz=reader.number(
            mapping['publish_rate_hz'],
            f'{key}.publish_rate_hz',
            strictly_positive=True,
            maximum=240.0,
        ),
        stale_timeout_sec=reader.number(
            mapping['stale_timeout_sec'],
            f'{key}.stale_timeout_sec',
            strictly_positive=True,
            maximum=3600.0,
        ),
        max_endpoint_skew_sec=reader.number(
            mapping['max_endpoint_skew_sec'],
            f'{key}.max_endpoint_skew_sec',
            minimum=0.0,
            maximum=60.0,
        ),
        zero_stamp_policy=reader.enum(
            mapping['zero_stamp_policy'],
            f'{key}.zero_stamp_policy',
            ZeroStampPolicy,
        ),
        show_nodes=reader.boolean(mapping['show_nodes'], f'{key}.show_nodes'),
        show_bones=reader.boolean(mapping['show_bones'], f'{key}.show_bones'),
        show_labels=reader.boolean(mapping['show_labels'], f'{key}.show_labels'),
        show_axes=reader.boolean(mapping['show_axes'], f'{key}.show_axes'),
        node_diameter_m=reader.number(
            mapping['node_diameter_m'],
            f'{key}.node_diameter_m',
            strictly_positive=True,
            maximum=10.0,
        ),
        bone_width_m=reader.number(
            mapping['bone_width_m'],
            f'{key}.bone_width_m',
            strictly_positive=True,
            maximum=10.0,
        ),
        marker_lifetime_sec=reader.number(
            mapping['marker_lifetime_sec'],
            f'{key}.marker_lifetime_sec',
            strictly_positive=True,
            maximum=3600.0,
        ),
    )


def _parse_qos(reader: _Reader, value: Any) -> QosConfig:
    key = '$.qos'
    mapping = reader.mapping(value, key)
    fields = {'reliability', 'durability', 'history', 'depth'}
    reader.keys(mapping, key, fields, fields)
    return QosConfig(
        reliability=reader.enum(
            mapping['reliability'], f'{key}.reliability', Reliability
        ),
        durability=reader.enum(mapping['durability'], f'{key}.durability', Durability),
        history=reader.enum(mapping['history'], f'{key}.history', History),
        depth=reader.integer(
            mapping['depth'], f'{key}.depth', minimum=1, maximum=100_000
        ),
    )


def _parse_sources(reader: _Reader, value: Any) -> Tuple[SourceConfig, ...]:
    sequence = reader.sequence(value, '$.sources')
    if not sequence:
        raise reader.error('$.sources', 'must contain at least one source')
    sources = []
    seen_ids: Set[str] = set()
    seen_topics: Set[str] = set()
    fields = {'id', 'topic', 'label', 'role', 'enabled'}
    for index, item in enumerate(sequence):
        key = f'$.sources[{index}]'
        mapping = reader.mapping(item, key)
        reader.keys(mapping, key, fields, fields)
        source_id = reader.string(mapping['id'], f'{key}.id')
        if not _SOURCE_ID_PATTERN.fullmatch(source_id):
            raise reader.error(f'{key}.id', 'must match ^[a-z][a-z0-9_]*$')
        if source_id in seen_ids:
            raise reader.error(f'{key}.id', f'duplicate source id: {source_id}')
        topic = reader.string(mapping['topic'], f'{key}.topic')
        if not _TOPIC_PATTERN.fullmatch(topic):
            raise reader.error(f'{key}.topic', 'must be a fully qualified ROS topic name')
        if topic in seen_topics:
            raise reader.error(f'{key}.topic', f'duplicate source topic: {topic}')
        seen_ids.add(source_id)
        seen_topics.add(topic)
        sources.append(
            SourceConfig(
                id=source_id,
                topic=topic,
                label=reader.string(mapping['label'], f'{key}.label'),
                role=reader.enum(mapping['role'], f'{key}.role', SourceRole),
                enabled=reader.boolean(mapping['enabled'], f'{key}.enabled'),
            )
        )
    if not any(source.enabled for source in sources):
        raise reader.error('$.sources', 'must contain at least one enabled source')
    return tuple(sources)


def _parse_edges(
    reader: _Reader,
    value: Any,
    sources: Tuple[SourceConfig, ...],
) -> Tuple[Tuple[str, str], ...]:
    sequence = reader.sequence(value, '$.edges')
    enabled_ids = {source.id for source in sources if source.enabled}
    edges = []
    seen: Set[Tuple[str, str]] = set()
    for index, item in enumerate(sequence):
        key = f'$.edges[{index}]'
        endpoints = reader.sequence(item, key)
        if len(endpoints) != 2:
            raise reader.error(key, 'must contain exactly two source IDs')
        first = reader.string(endpoints[0], f'{key}[0]')
        second = reader.string(endpoints[1], f'{key}[1]')
        if first == second:
            raise reader.error(key, 'self edges are not allowed')
        if first not in enabled_ids:
            raise reader.error(f'{key}[0]', f'unknown or disabled source: {first}')
        if second not in enabled_ids:
            raise reader.error(f'{key}[1]', f'unknown or disabled source: {second}')
        canonical = tuple(sorted((first, second)))
        if canonical in seen:
            raise reader.error(key, f'duplicate edge: {first} - {second}')
        seen.add(canonical)
        edges.append((first, second))
    return tuple(edges)


def parse_runtime_config(data: Any, source: Path) -> RuntimeConfig:
    """Validate decoded YAML data as a live/bag runtime profile."""
    reader = _Reader(source)
    root = reader.mapping(data, '$')
    allowed = {
        'schema_version',
        'mode',
        'use_sim_time',
        'clock_start_timeout_sec',
        'bag',
        'static_transform',
    }
    required = {'schema_version', 'mode', 'use_sim_time', 'static_transform'}
    reader.keys(root, '$', allowed, required)

    schema_version = reader.integer(root['schema_version'], '$.schema_version')
    if schema_version != 1:
        raise reader.error('$.schema_version', 'only schema version 1 is supported')
    mode = reader.enum(root['mode'], '$.mode', RuntimeMode)
    use_sim_time = reader.boolean(root['use_sim_time'], '$.use_sim_time')
    if mode is RuntimeMode.LIVE and use_sim_time:
        raise reader.error('$.use_sim_time', 'live mode requires false')
    if mode is RuntimeMode.BAG and not use_sim_time:
        raise reader.error('$.use_sim_time', 'bag mode requires true')

    if 'clock_start_timeout_sec' in root:
        clock_timeout = reader.number(
            root['clock_start_timeout_sec'],
            '$.clock_start_timeout_sec',
            strictly_positive=True,
            maximum=3600.0,
        )
    else:
        clock_timeout = 5.0

    if mode is RuntimeMode.LIVE:
        if 'bag' in root:
            raise reader.error('$.bag', 'must be omitted in live mode')
        bag = None
    else:
        if 'bag' not in root:
            raise reader.error('$.bag', 'required key is missing in bag mode')
        bag = _parse_bag(reader, root['bag'])

    static_transform = _parse_static_transform(reader, root['static_transform'])
    return RuntimeConfig(
        schema_version=schema_version,
        mode=mode,
        use_sim_time=use_sim_time,
        clock_start_timeout_sec=clock_timeout,
        bag=bag,
        static_transform=static_transform,
    )


def _parse_bag(reader: _Reader, value: Any) -> BagConfig:
    key = '$.bag'
    mapping = reader.mapping(value, key)
    allowed = {'play_from_launch', 'path', 'rate', 'loop', 'start_paused'}
    reader.keys(mapping, key, allowed, {'play_from_launch'})
    play_from_launch = reader.boolean(
        mapping['play_from_launch'], f'{key}.play_from_launch'
    )
    path_text = _optional_string(reader, mapping, key, 'path')
    path: Optional[Path] = None
    if path_text:
        path = Path(path_text).expanduser()
        if not path.is_absolute():
            path = (reader.source.parent / path).resolve()
    if play_from_launch:
        if path is None:
            raise reader.error(f'{key}.path', 'is required when play_from_launch is true')
        if not path.exists():
            raise reader.error(f'{key}.path', f'does not exist: {path}')
    return BagConfig(
        play_from_launch=play_from_launch,
        path=path,
        rate=reader.number(
            mapping.get('rate', 1.0),
            f'{key}.rate',
            strictly_positive=True,
            maximum=100.0,
        ),
        loop=reader.boolean(mapping.get('loop', False), f'{key}.loop'),
        start_paused=reader.boolean(
            mapping.get('start_paused', False), f'{key}.start_paused'
        ),
    )


def _parse_static_transform(reader: _Reader, value: Any) -> StaticTransformConfig:
    key = '$.static_transform'
    mapping = reader.mapping(value, key)
    allowed = {
        'provider',
        'parent_frame',
        'child_frame',
        'translation_m',
        'rotation_rpy_rad',
    }
    reader.keys(mapping, key, allowed, {'provider'})
    provider = reader.enum(mapping['provider'], f'{key}.provider', StaticTransformProvider)

    parent_text = _optional_string(reader, mapping, key, 'parent_frame')
    child_text = _optional_string(reader, mapping, key, 'child_frame')
    parent = reader.frame(parent_text, f'{key}.parent_frame') if parent_text else None
    child = reader.frame(child_text, f'{key}.child_frame') if child_text else None

    if provider in {
        StaticTransformProvider.LAUNCHER,
        StaticTransformProvider.BAG,
        StaticTransformProvider.EXTERNAL,
    }:
        if parent is None:
            raise reader.error(f'{key}.parent_frame', f'is required for provider {provider.value}')
        if child is None:
            raise reader.error(f'{key}.child_frame', f'is required for provider {provider.value}')
        if parent == child:
            raise reader.error(f'{key}.child_frame', 'must differ from parent_frame')

    translation = None
    if 'translation_m' in mapping:
        translation = _vector3(reader, mapping['translation_m'], f'{key}.translation_m')
    rotation = None
    if 'rotation_rpy_rad' in mapping:
        rotation = _vector3(
            reader, mapping['rotation_rpy_rad'], f'{key}.rotation_rpy_rad'
        )
    if provider is StaticTransformProvider.LAUNCHER:
        if translation is None:
            raise reader.error(f'{key}.translation_m', 'is required for provider launcher')
        if rotation is None:
            raise reader.error(
                f'{key}.rotation_rpy_rad', 'is required for provider launcher'
            )

    return StaticTransformConfig(
        provider=provider,
        parent_frame=parent,
        child_frame=child,
        translation_m=translation,
        rotation_rpy_rad=rotation,
    )
