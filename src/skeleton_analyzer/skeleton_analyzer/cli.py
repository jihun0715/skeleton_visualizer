import argparse
from pathlib import Path
import sys

from .analysis import analyze_bag
from .bag_reader import check_runtime, read_bag
from .config import load_config
from .discovery import discover_bags
from .reports import draw_topic_log, make_output_directory, topic_log_filename, write_reports


def percent(value: float | None) -> str:
    return 'N/A' if value is None else f'{value:.2f}%'


def run(config_path: Path, output_base: Path) -> int:
    config = load_config(config_path)
    paths = discover_bags(config.bag_root)
    if not paths:
        raise ValueError(f'ROS 2 bag을 찾지 못했습니다: {config.bag_root}')
    check_runtime()
    # Fail before reading large bags if plotting dependencies are unavailable.
    from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: F401

    output = make_output_directory(output_base)
    print(f'분석 대상: {len(paths)} bag | 입력 단위: {config.input_position_unit}', flush=True)
    print(f'결과 경로: {output}', flush=True)
    results = []
    interrupted = False
    for number, path in enumerate(paths, 1):
        print(f'[{number}/{len(paths)}] {path}', flush=True)
        try:
            data = read_bag(path)
            report = analyze_bag(data, config.scale_to_meters)
            topic_image = Path('topic_logs') / topic_log_filename(number, path)
            draw_topic_log(output / topic_image, data, report)
            report['topic_log_image'] = str(topic_image)
            del data  # Keep message buffers for only one bag at a time.
        except KeyboardInterrupt:
            interrupted = True
            results.append({'bag': str(path), 'status': 'error', 'error': 'interrupted'})
            print('중단 요청: 완료된 bag의 결과를 저장합니다.', file=sys.stderr, flush=True)
            break
        except Exception as error:
            report = {'bag': str(path), 'status': 'error', 'error': f'{type(error).__name__}: {error}'}
            print(f'  분석 실패: {report["error"]}', file=sys.stderr, flush=True)
            results.append(report)
            continue
        results.append(report)
        print(
            f'  정상 비율 평균: {percent(report["mean_normal_percent"])} '
            f'(활성 Body의 {report["scored_active_topics"]}/{report["active_topics"]} 토픽 판정)',
            flush=True,
        )
        print(f'  선택 그룹: {report["selected_group"] or "없음"}', flush=True)
        print(f'  토픽 이미지: {output / topic_image}', flush=True)
        if report['status'] in ('no_skeleton_topics', 'no_active_skeleton'):
            print('  기록된 Body PoseStamped 토픽이 없어 점수를 부여하지 않습니다.', flush=True)
        for body in report['bodies']:
            print(
                f'  {body["body_group"]}: 평균 {percent(body["mean_normal_percent"])} | '
                f'판정 토픽 동시 정상 {percent(body["all_scored_topics_normal_percent"])} | '
                f'끊김 {body["dropout_episodes"]}회 / 위치 {body["located_episodes"]}회',
                flush=True,
            )
        for warning in report['warnings']:
            print(f'  주의: {warning}', flush=True)
    write_reports(output, config, results)
    failures = sum(result['status'] == 'error' for result in results)
    print(f'완료: {len(results) - failures} bag 처리, {failures} bag 실패', flush=True)
    print(f'bag별 요약 이미지: {output / "summary.png"}', flush=True)
    print(f'토픽별 시간 로그 이미지: {output / "topic_logs"}', flush=True)
    print(f'통합 위치 이미지: {output / "dropout_map.png"}', flush=True)
    return 130 if interrupted else (1 if failures else 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='ROS 2 bag의 스켈레톤 토픽 연속성을 직접 분석합니다.')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        return run(args.config, args.output_dir)
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f'skeleton_analyzer: {type(error).__name__}: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
