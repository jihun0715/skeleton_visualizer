"""Command line entry point shared by the source wrapper and ros2 run."""

import argparse
import os
from pathlib import Path
import sys

from .config import load_config
from .pipeline import run


def workspace_output():
    configured = os.environ.get('DATASET_FORMING_WORKSPACE')
    if configured:
        return Path(configured).expanduser() / 'dataset'
    for path in (*Path(__file__).resolve().parents, Path.cwd(), *Path.cwd().parents):
        if (path / 'src' / 'dataset_forming').is_dir():
            return path / 'dataset'
    raise ValueError('soccer_ws를 찾지 못했습니다. --output으로 출력 경로를 지정하세요.')


def main(argv=None):
    parser = argparse.ArgumentParser(description='ROS 2 bags → four-IMU / mocap posture NPZ windows')
    parser.add_argument('root', type=Path, help='재귀적으로 검색할 최상위 bag 디렉터리')
    parser.add_argument('--config', type=Path, help='JSON 설정 파일')
    parser.add_argument('--output', type=Path, help='출력 디렉터리 (기본: soccer_ws/dataset)')
    parser.add_argument('--rate', type=float, help='출력 sampling rate (기본 50Hz)')
    parser.add_argument('--window-seconds', type=float, help='window 길이 (기본 1초)')
    parser.add_argument('--stride-frames', type=int, help='시작점 이동 간격 (기본 1프레임: 모든 시작점 탐색)')
    parser.add_argument('--max-gap-seconds', type=float, help='보간 허용 최대 gap (기본 0.1초)')
    parser.add_argument('--time-source', choices=('recorded', 'header'), help='정렬 timestamp 기준')
    parser.add_argument('--ignore-imu-covariance', action='store_true', default=None,
                        help='IMU covariance=-1 표시를 무시하고 실제 수치로 검사 (기본 동작)')
    parser.add_argument('--mocap-group', help='자동 선택 대신 그룹 지정, 예: /vrpn_mocap/Body1_static')
    parser.add_argument('--overwrite', action='store_true', help='해당 bag의 기존 생성 결과를 재생성')
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        for arg, field in [('rate', 'sample_rate_hz'), ('window_seconds', 'window_seconds'),
                           ('stride_frames', 'stride_frames'),
                           ('ignore_imu_covariance', 'ignore_imu_covariance'),
                           ('max_gap_seconds', 'max_gap_seconds'), ('time_source', 'time_source'),
                           ('mocap_group', 'mocap_group')]:
            value = getattr(args, arg)
            if value is not None:
                setattr(config, field, value)
        report = run(args.root, args.output or workspace_output(), config, args.overwrite)
        return 1 if report['failed_bags'] or not report['total_windows'] else 0
    except (ValueError, OSError, ImportError) as error:
        print(f'dataset_forming: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
