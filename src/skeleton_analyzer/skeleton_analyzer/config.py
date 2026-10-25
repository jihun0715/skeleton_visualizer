from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Config:
    bag_root: Path
    input_position_unit: str = 'millimeter'

    @property
    def scale_to_meters(self) -> float:
        return 0.001 if self.input_position_unit == 'millimeter' else 1.0


def load_config(path: Path) -> Config:
    import yaml

    with path.open(encoding='utf-8') as stream:
        data = yaml.safe_load(stream)
    return validate_config(data, path)


def validate_config(data: object, path: Path) -> Config:
    if not isinstance(data, dict):
        raise ValueError(f'설정은 YAML mapping이어야 합니다: {path}')
    unknown = set(data) - {'bag_root', 'input_position_unit'}
    if unknown:
        raise ValueError(f'알 수 없는 설정 항목: {sorted(map(str, unknown))}')
    raw_path = data.get('bag_root')
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f'{path}의 bag_root에 bag 최상위 디렉토리를 지정하세요.')
    root = Path(raw_path).expanduser()
    if not root.is_absolute():
        root = path.resolve().parent / root
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f'bag_root 디렉토리가 없습니다: {root}')
    unit = data.get('input_position_unit', 'millimeter')
    if unit not in ('millimeter', 'meter'):
        raise ValueError('input_position_unit은 millimeter 또는 meter여야 합니다.')
    return Config(root, unit)
