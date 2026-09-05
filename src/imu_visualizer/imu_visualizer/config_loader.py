"""Load IMU visualizer YAML configuration files."""

from pathlib import Path
from typing import Any, Mapping, Union

try:
    import yaml
except ModuleNotFoundError:  # Allows pure tests before ROS dependencies exist.
    yaml = None  # type: ignore[assignment]

from .models import ImuProfileConfig, RuntimeConfig
from .validation import ConfigError, parse_profile_config, parse_runtime_config


PathLike = Union[str, Path]


def _load_yaml(path_value: PathLike) -> tuple[Path, Mapping[str, Any]]:
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = path.resolve()
    if yaml is None:
        raise ConfigError(path, '$', 'PyYAML is required to load YAML configuration')
    try:
        with path.open('r', encoding='utf-8') as stream:
            document = yaml.safe_load(stream)
    except FileNotFoundError as exc:
        raise ConfigError(path, '$', 'configuration file does not exist') from exc
    except OSError as exc:
        raise ConfigError(path, '$', f'cannot read configuration: {exc}') from exc
    except yaml.YAMLError as exc:
        mark = getattr(exc, 'problem_mark', None)
        location = ''
        if mark is not None:
            location = f' at line {mark.line + 1}, column {mark.column + 1}'
        raise ConfigError(path, '$', f'invalid YAML{location}: {exc}') from exc
    if document is None:
        raise ConfigError(path, '$', 'configuration document is empty')
    if not isinstance(document, Mapping):
        raise ConfigError(path, '$', 'configuration root must be a mapping')
    return path, document


def load_profile_config(path: PathLike) -> ImuProfileConfig:
    """Read and validate an IMU plotting profile."""
    resolved, document = _load_yaml(path)
    return parse_profile_config(document, resolved)


def load_runtime_config(path: PathLike) -> RuntimeConfig:
    """Read and validate a live/bag runtime profile."""
    resolved, document = _load_yaml(path)
    return parse_runtime_config(document, resolved)
