"""Per-bag transactional output, provenance and resumable directory conversion."""

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from datetime import datetime, timezone

import numpy as np

from . import SCHEMA_VERSION
from .alignment import choose_group
from .config import Config, IMU_NAMES
from .discovery import discover, encoded_component
from .reader import read_bag
from .kinematics import INPUT_LAYOUT, EULER_CONVENTION, TRUNK_DEFINITION


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)


def source_fingerprint(path: Path):
    files = []
    for item in sorted(path.rglob('*')):
        if item.is_symlink():
            raise ValueError(f'bag 내부 symlink는 지원하지 않습니다: {item}')
        if item.is_file():
            stat = item.stat()
            files.append([str(item.relative_to(path)), stat.st_size, stat.st_mtime_ns])
    payload = {'files': files, 'metadata': (path / 'metadata.yaml').read_text(encoding='utf-8')}
    return hashlib.sha256(json_text(payload).encode()).hexdigest()


def atomic_json(path: Path, value):
    fd, temp = tempfile.mkstemp(prefix='.dataset-', suffix='.json', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(json_text(value) + '\n')
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def convert_one(path, root, output, prefix, config, overwrite=False):
    relative_directory = Path(root.name) / path.relative_to(root)
    bag_output = output / relative_directory
    if not bag_output.resolve().is_relative_to(output):
        raise ValueError(f'출력 하위 디렉터리가 output 밖을 가리킵니다: {bag_output}')
    bag_output.mkdir(parents=True, exist_ok=True)
    manifest_path = bag_output / 'manifest.json'
    fingerprint = source_fingerprint(path)
    identity = {
        'schema_version': SCHEMA_VERSION, 'source_bag': str(path),
        'source_fingerprint': fingerprint, 'config': config.to_dict(),
    }
    previous = None
    # A newly discovered earlier bag may change take numbers. Keep the manifest stable
    # and recognize this bag directory's previous take numbers for resume/overwrite.
    parent_prefix = prefix.rsplit('__take', 1)[0]
    window_pattern = re.compile(re.escape(parent_prefix) + r'__take\d{3,}__window\d{5,}\.npz')
    existing_windows = {item.relative_to(output).as_posix() for item in bag_output.iterdir()
                        if window_pattern.fullmatch(item.name)}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding='utf-8'))
        same = all(previous.get(k) == v for k, v in identity.items())
        complete = set(previous.get('files', [])) == existing_windows and all(
            (output / name).is_file() for name in existing_windows
        )
        if same and complete and not overwrite:
            return {**previous, 'status': 'existing'}
        if not overwrite:
            raise ValueError(f'{manifest_path.name}: 입력/설정 변경 또는 불완전한 출력입니다. --overwrite로 재생성하세요.')
    elif existing_windows and not overwrite:
        raise ValueError(f'{prefix}: 완료 manifest 없는 출력이 존재합니다. --overwrite로 재생성하세요.')
    bag = read_bag(path, config)
    chosen, candidates = choose_group(bag, config)
    warnings = list(bag.warnings)
    if config.ignore_imu_covariance:
        warnings.append('IMU covariance=-1 표시를 무시했습니다. 실제 수치와 시간 gap 검사는 적용합니다.')
    if config.time_source == 'recorded':
        warnings.append('bag 기록 시각 기준 정렬입니다. 장치 지연/clock offset 자동 추정은 하지 않습니다.')
    if config.imu_reference_to_mocap is None:
        warnings.append('IMU reference와 mocap 좌표계의 calibration은 적용되지 않았습니다.')
    if config.gravity_vector is None:
        warnings.append('가속도 중력 보정은 적용되지 않았습니다. 센서 출력의 중력 포함 여부를 확인하세요.')
    if len([c for c in candidates if c.get('saved_windows', 0) > 0]) > 1:
        warnings.append('여러 mocap 그룹이 유효합니다. IMU 착용자와 선택된 body가 같은지 확인하세요.')
    metadata = {
        **identity, 'source_relative': str(path.relative_to(root)),
        'parent_relative': '.' if path == root else str(path.parent.relative_to(root)),
        'output_relative': relative_directory.as_posix(),
        'manifest': manifest_path.relative_to(output).as_posix(),
        'imu_names': list(IMU_NAMES), 'segment_names': config.target_segments,
        'target_definition': 'mocap segment origins minus Pelvis origin; NOT anatomical joint centers',
        'orientation_frame': 'imu_reference',
        'archive_orientation_frame': 'mocap' if config.imu_reference_to_mocap is not None else 'imu_reference',
        'quaternion_order': 'xyzw',
        'input_layout': INPUT_LAYOUT,
        'imu_euler_convention': EULER_CONVENTION,
        'trunk_definition': TRUNK_DEFINITION,
        'selection': chosen.report, 'candidates': candidates, 'warnings': warnings,
        'topic_diagnostics': {name: stream.diagnostics() for name, stream in
                              {**bag.imu, **bag.poses}.items()},
    }
    files = []
    # All windows are generated before replacing outputs. The manifest is the completion marker.
    with tempfile.TemporaryDirectory(prefix='.forming-', dir=bag_output) as staging:
        stage = Path(staging)
        for lo, hi in chosen.windows:
            index = lo // config.stride_frames
            basename = f'{prefix}__window{index:05d}.npz'
            name = (relative_directory / basename).as_posix()
            files.append(name)
            if (output / name).exists() and not overwrite:
                raise ValueError(f'{name}: 완료 manifest 없는 출력이 존재합니다. --overwrite로 재생성하세요.')
            record = {
                'schema_version': SCHEMA_VERSION,
                'source_bag': str(path), 'source_relative': metadata['source_relative'],
                'source_fingerprint': fingerprint, 'group': chosen.group,
                'window_index': index, 'start_ns': int(chosen.arrays['time_ns'][lo]),
                'start_frame': lo,
                'end_exclusive_ns': int(chosen.arrays['time_ns'][lo]) + round(config.window_seconds * 1e9),
                'config': config.to_dict(), 'target_definition': metadata['target_definition'],
                'orientation_frame': metadata['orientation_frame'],
                'archive_orientation_frame': metadata['archive_orientation_frame'],
                'input_layout': INPUT_LAYOUT, 'imu_euler_convention': EULER_CONVENTION,
                'trunk_definition': TRUNK_DEFINITION,
            }
            payload = {key: value[lo:hi] for key, value in chosen.arrays.items()}
            payload.update({
                'metadata_json': np.asarray(json_text(record)),
                'imu_names': np.asarray(IMU_NAMES),
                'segment_names': np.asarray(config.target_segments),
                'sample_rate_hz': np.asarray(config.sample_rate_hz),
            })
            np.savez_compressed(stage / basename, **payload)
        # Detect modifications while reading (e.g. an actively recorded bag).
        if fingerprint != source_fingerprint(path):
            raise ValueError('처리 중 원본 bag이 변경되었습니다. 녹화 종료 후 다시 실행하세요.')
        # Invalidate the old completion marker before replacing any windows.
        manifest_path.unlink(missing_ok=True)
        for name in files:
            os.replace(stage / Path(name).name, output / name)
        if overwrite:
            # Also remove owned stale windows after an interrupted commit lost its manifest.
            for stale in existing_windows - set(files):
                (output / stale).unlink(missing_ok=True)
    result = {**metadata, 'files': files, 'status': 'created' if files else 'no_windows'}
    atomic_json(manifest_path, result)
    return result


def log_quality(result, log):
    selection = result['selection']
    if result['files']:
        return
    reasons = {
        'insufficient_overlap': '센서들의 공통 시간 구간이 window보다 짧음',
        'no_valid_frames': '모든 필수 센서가 동시에 유효한 프레임이 없음',
        'valid_runs_too_short': '유효 프레임은 있지만 연속 구간이 window보다 짧음',
        'stride_missed_valid_runs': 'stride가 유효 구간의 시작점을 건너뜀 (--stride-frames 1 권장)',
    }
    log(f'  0개 이유: {reasons.get(selection.get("no_windows_reason"), "기존 보고서에 상세 원인 없음; --overwrite 필요")}')
    log(f'  공통구간 {selection["overlap_seconds"]:.3f}s, '
        f'유효 {selection["valid_frames"]}/{selection["aligned_frames"]} frames, '
        f'최장 연속 {selection.get("longest_valid_run_seconds", 0):.3f}s, '
        f'검사 시작점 {selection["candidate_windows"]}개')
    for source in selection.get('invalid_sources', [])[:5]:
        log(f'  {source["topic"]} [{source["component"]}]: '
            f'무효 {source["invalid_frames"]}/{source["total_frames"]} frames '
            f'(gap 초과 {source["over_gap_frames"]}, 값 무효 {source["invalid_value_frames"]}, '
            f'범위 밖 {source["outside_range_frames"]})')
        stats = result.get('topic_diagnostics', {}).get(source['topic'], {})
        key = {'acceleration': 'unavailable_acceleration_count',
               'orientation': 'unavailable_orientation_count',
               'gyro': 'unavailable_gyro_count'}.get(source['component'])
        if key and stats.get(key, 0):
            log(f'    원본 covariance=-1: {stats[key]}/{stats["messages"]} messages')


def run(root: Path, output: Path, config: Config, overwrite=False, log=print):
    root, output = root.expanduser().resolve(), output.expanduser().resolve()
    config.validate()
    if config.ignore_imu_covariance:
        log('IMU covariance=-1 표시 무시 모드: 실제 수치와 시간 gap은 계속 검사합니다.')
    if not root.is_dir():
        raise ValueError(f'입력 디렉터리가 없습니다: {root}')
    if output == root or root.is_relative_to(output):
        raise ValueError('출력 경로는 입력 루트와 같거나 그 상위일 수 없습니다.')
    entries, duplicates = discover(root, output, config.prefer_humble)
    if not entries:
        raise ValueError('metadata.yaml이 있는 ROS 2 bag 디렉터리를 찾지 못했습니다.')
    if any(output == path or output.is_relative_to(path) for path, _ in entries):
        raise ValueError('출력 경로가 bag 내부에 있습니다. 별도 출력 디렉터리를 사용하세요.')
    output.mkdir(parents=True, exist_ok=True)
    lock = output / '.dataset_forming.lock'
    try:
        fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise ValueError(f'다른 변환이 실행 중이거나 중단된 lock이 있습니다: {lock}') from error
    os.close(fd)
    results = []
    try:
        for index, (path, prefix) in enumerate(entries, 1):
            log(f'[{index}/{len(entries)}] {path}')
            try:
                result = convert_one(path, root, output, prefix, config, overwrite)
                log(f'  {result["status"]}: {len(result["files"])} windows, {result["selection"]["group"]}')
                log_quality(result, log)
            except Exception as error:
                result = {'source_bag': str(path), 'status': 'failed', 'error': str(error)}
                log(f'  실패: {error}')
            results.append(result)
        report = {
            'schema_version': SCHEMA_VERSION, 'root': str(root), 'output': str(output),
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'config': config.to_dict(), 'duplicate_bags_excluded': duplicates,
            'bags': results, 'total_windows': sum(len(r.get('files', [])) for r in results),
            'failed_bags': sum(r['status'] == 'failed' for r in results),
        }
        report_path = output / f'{encoded_component(root.name)[:140]}__report.json'
        atomic_json(report_path, report)
        log(f'완료: {report["total_windows"]} windows, 실패 {report["failed_bags"]} bags. 보고서: {report_path}')
        return report
    finally:
        lock.unlink(missing_ok=True)
