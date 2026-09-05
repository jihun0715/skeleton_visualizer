"""Strict validation for IMU visualizer configuration documents."""

import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Set

from .models import (
    BagConfig,
    ImuProfileConfig,
    PlotConfig,
    RenderConfig,
    RuntimeConfig,
    RuntimeMode,
)


PLOT_KEYS = (
    'orientation',
    'angular_velocity',
    'linear_acceleration',
    'magnetic_field',
    'battery_voltage',
)

DEFAULT_REFRESH_INTERVAL_MS = 100
DEFAULT_HISTORY_SECONDS = 30.0
DEFAULT_DOWNSAMPLING_FACTOR = 4

_TOPIC_PATTERN = re.compile(
    r'^/(?:[A-Za-z_][A-Za-z0-9_]*/)*[A-Za-z_][A-Za-z0-9_]*$'
)


class ConfigError(ValueError):
    """A configuration error carrying its source file and exact key path."""

    def __init__(self, source: Path, key: str, message: str) -> None:
        """Create a stable, command-line-friendly diagnostic."""
        self.source = Path(source)
        self.key = key
        self.message = message
        super().__init__(f'{self.source}:{self.key}: {message}')


def _join(parent: str, child: str) -> str:
    return f'{parent}.{child}' if parent != '$' else f'$.{child}'


class _Reader:
    """Path-aware conversion helpers used by both schemas."""

    def __init__(self, source: Path) -> None:
        self.source = Path(source)

    def error(self, key: str, message: str) -> ConfigError:
        return ConfigError(self.source, key, message)

    def mapping(self, value: Any, key: str) -> Mapping[str, Any]:
        if not isinstance(value, Mapping):
            raise self.error(key, 'must be a mapping')
        if any(not isinstance(item, str) for item in value):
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
        converted = value.strip()
        if not allow_empty and not converted:
            raise self.error(key, 'must not be empty')
        return converted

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


def parse_profile_config(data: Any, source: Path) -> ImuProfileConfig:
    """Validate decoded YAML data as an IMU plotting profile."""
    reader = _Reader(source)
    root = reader.mapping(data, '$')
    required = {
        'schema_version',
        'profile_name',
        'imu_indices',
        'topic_prefix',
        'plots',
    }
    allowed = required | {'render'}
    reader.keys(root, '$', allowed, required)

    schema_version = reader.integer(root['schema_version'], '$.schema_version')
    if schema_version != 1:
        raise reader.error('$.schema_version', 'only schema version 1 is supported')

    indices = _parse_imu_indices(reader, root['imu_indices'])
    topic_prefix = _parse_topic_prefix(reader, root['topic_prefix'])
    plots = _parse_plots(reader, root['plots'])
    render = _parse_render(reader, root.get('render', {}))
    return ImuProfileConfig(
        schema_version=schema_version,
        profile_name=reader.string(root['profile_name'], '$.profile_name'),
        imu_indices=indices,
        topic_prefix=topic_prefix,
        plots=plots,
        render=render,
    )


def _parse_imu_indices(reader: _Reader, value: Any) -> tuple[int, ...]:
    key = '$.imu_indices'
    values = reader.sequence(value, key)
    if not values:
        raise reader.error(key, 'must contain at least one IMU index')

    result = []
    seen: Set[int] = set()
    for position, raw_index in enumerate(values):
        item_key = f'{key}[{position}]'
        index = reader.integer(raw_index, item_key, minimum=0, maximum=8)
        if index in seen:
            raise reader.error(item_key, f'duplicate IMU index {index}')
        seen.add(index)
        result.append(index)
    return tuple(result)


def _parse_topic_prefix(reader: _Reader, value: Any) -> str:
    key = '$.topic_prefix'
    prefix = reader.string(value, key)
    if prefix.count('{index}') != 1:
        raise reader.error(key, 'must contain exactly one literal {index} placeholder')
    expanded = prefix.replace('{index}', '0')
    if not _TOPIC_PATTERN.fullmatch(expanded):
        raise reader.error(
            key,
            'must be an absolute ROS topic prefix with valid name tokens',
        )
    return prefix


def _parse_plots(reader: _Reader, value: Any) -> PlotConfig:
    key = '$.plots'
    mapping = reader.mapping(value, key)
    reader.keys(mapping, key, PLOT_KEYS, PLOT_KEYS)
    settings = {
        plot_key: reader.boolean(mapping[plot_key], f'{key}.{plot_key}')
        for plot_key in PLOT_KEYS
    }
    if not any(settings.values()):
        raise reader.error(key, 'at least one plot must be enabled')
    return PlotConfig(**settings)


def _parse_render(reader: _Reader, value: Any) -> RenderConfig:
    key = '$.render'
    mapping = reader.mapping(value, key)
    allowed = {
        'refresh_interval_ms',
        'history_seconds',
        'downsampling_factor',
    }
    reader.keys(mapping, key, allowed, set())

    refresh_interval_ms = reader.integer(
        mapping.get('refresh_interval_ms', DEFAULT_REFRESH_INTERVAL_MS),
        f'{key}.refresh_interval_ms',
        minimum=16,
        maximum=10000,
    )
    history_seconds = reader.number(
        mapping.get('history_seconds', DEFAULT_HISTORY_SECONDS),
        f'{key}.history_seconds',
        strictly_positive=True,
    )
    downsampling_factor = reader.integer(
        mapping.get(
            'downsampling_factor',
            DEFAULT_DOWNSAMPLING_FACTOR,
        ),
        f'{key}.downsampling_factor',
        minimum=1,
        maximum=10000,
    )
    return RenderConfig(
        refresh_interval_ms=refresh_interval_ms,
        history_seconds=history_seconds,
        downsampling_factor=downsampling_factor,
    )


def parse_runtime_config(data: Any, source: Path) -> RuntimeConfig:
    """Validate decoded YAML data as a live or bag runtime profile."""
    reader = _Reader(source)
    root = reader.mapping(data, '$')
    allowed = {
        'schema_version',
        'mode',
        'use_sim_time',
        'topic_wait_timeout_sec',
        'bag',
    }
    required = {
        'schema_version',
        'mode',
        'use_sim_time',
        'topic_wait_timeout_sec',
    }
    reader.keys(root, '$', allowed, required)

    schema_version = reader.integer(root['schema_version'], '$.schema_version')
    if schema_version != 1:
        raise reader.error('$.schema_version', 'only schema version 1 is supported')
    mode_text = reader.string(root['mode'], '$.mode')
    try:
        mode = RuntimeMode(mode_text)
    except ValueError as exc:
        raise reader.error('$.mode', 'must be one of: live, bag') from exc

    use_sim_time = reader.boolean(root['use_sim_time'], '$.use_sim_time')
    if mode is RuntimeMode.LIVE and use_sim_time:
        raise reader.error('$.use_sim_time', 'live mode requires false')
    if mode is RuntimeMode.BAG and not use_sim_time:
        raise reader.error('$.use_sim_time', 'bag mode requires true')

    timeout = reader.number(
        root['topic_wait_timeout_sec'],
        '$.topic_wait_timeout_sec',
        strictly_positive=True,
        maximum=3600.0,
    )
    if mode is RuntimeMode.LIVE:
        if 'bag' in root:
            raise reader.error('$.bag', 'must be omitted in live mode')
        bag = None
    else:
        if 'bag' not in root:
            raise reader.error('$.bag', 'required key is missing in bag mode')
        bag = _parse_bag(reader, root['bag'])

    return RuntimeConfig(
        schema_version=schema_version,
        mode=mode,
        use_sim_time=use_sim_time,
        topic_wait_timeout_sec=timeout,
        bag=bag,
    )


def _parse_bag(reader: _Reader, value: Any) -> BagConfig:
    key = '$.bag'
    mapping = reader.mapping(value, key)
    allowed = {
        'play_from_launch',
        'path',
        'rate',
        'loop',
        'start_paused',
        'delay_sec',
    }
    reader.keys(mapping, key, allowed, {'play_from_launch'})

    play_from_launch = reader.boolean(
        mapping['play_from_launch'], f'{key}.play_from_launch'
    )
    path_text = reader.string(
        mapping.get('path', ''), f'{key}.path', allow_empty=True
    )
    path: Optional[Path] = None
    if path_text:
        path = Path(path_text).expanduser()
        if not path.is_absolute():
            path = (reader.source.parent / path).resolve()
    if play_from_launch:
        if path is None:
            raise reader.error(
                f'{key}.path', 'is required when play_from_launch is true'
            )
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
        delay_sec=reader.number(
            mapping.get('delay_sec', 5.0),
            f'{key}.delay_sec',
            minimum=0.0,
            maximum=3600.0,
        ),
    )
