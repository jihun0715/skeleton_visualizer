"""Human-readable tables and a single headless, metric XY dropout map."""

import csv
from datetime import datetime
import json
from pathlib import Path

from .analysis import GAP_FACTOR, MIN_INTERVALS, MIN_RATE_SUPPORT
from .config import Config


TABLE_FIELDS = {
    'bag_summary.csv': (
        'bag', 'status', 'duration_s', 'active_body_groups', 'active_topics',
        'scored_active_topics', 'mean_normal_percent', 'error',
    ),
    'body_summary.csv': (
        'bag', 'body_group', 'active', 'topics', 'scored_topics', 'unscored_topics',
        'never_received_topics', 'mean_normal_percent', 'all_topics_normal_percent',
        'dropout_episodes', 'located_episodes',
    ),
    'topic_summary.csv': (
        'bag', 'body_group', 'topic', 'status', 'messages', 'unique_timestamps',
        'duplicate_timestamps', 'out_of_order_messages', 'normal_hz', 'rate_support',
        'normal_percent', 'bag_duration_s', 'normal_seconds', 'missing_seconds',
        'gap_count', 'max_gap_seconds',
    ),
    'topic_gaps.csv': ('bag', 'body_group', 'topic', 'kind', 'start_s', 'end_s', 'duration_s'),
    'dropout_events.csv': (
        'bag', 'body_group', 'start_s', 'end_s', 'duration_s', 'affected_topics',
        'x_m', 'y_m', 'position_method', 'trunk_sample_age_s', 'frame_id',
    ),
}


def make_output_directory(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    target = base / name
    target.mkdir(exist_ok=False)
    return target


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=TABLE_FIELDS[path.name], extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
                for key, value in row.items()
            })


def draw_map(path: Path, bags: list[dict], events: list[dict]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 8), dpi=160, facecolor='white')
    FigureCanvasAgg(figure)
    axes = figure.add_subplot(111)
    for method, color, marker, label in (
        ('trunk_near_onset', '#df2929', 'o', 'Trunk position near dropout onset'),
        ('last_before_trunk_gap', '#d67b00', 'x', 'Last Trunk position before its own gap'),
    ):
        points = [event for event in events if event['position_method'] == method]
        if points:
            axes.scatter(
                [point['x_m'] for point in points], [point['y_m'] for point in points],
                c=color, marker=marker, s=14, alpha=0.45, linewidths=0.7, label=label,
            )
    located = sum(event['x_m'] is not None for event in events)
    failed = sum(bag['status'] == 'error' for bag in bags)
    figure.suptitle('Skeleton dropout locations — all bags', fontsize=15, y=0.97)
    axes.set_title(
        f'{len(bags) - failed} processed bags / {failed} failed | '
        f'{len(events)} episodes: {located} located, {len(events) - located} unlocated',
        fontsize=10, pad=12,
    )
    axes.set_xlabel('Mocap X (m)')
    axes.set_ylabel('Mocap Y (m)')
    axes.set_aspect('equal', adjustable='box')
    axes.grid(True, alpha=0.25)
    axes.set_axisbelow(True)
    axes.margins(0.08)
    if located:
        axes.legend(loc='best', fontsize=9)
    else:
        axes.text(
            0.5, 0.5,
            'No located dropout episodes\nSee topic_summary.csv for absent / unscored topics',
            transform=axes.transAxes, ha='center', va='center', fontsize=11,
        )
    figure.text(
        0.5, 0.025,
        'One dot per overlapping-gap episode per body. Positions are onset proxies, not paths inside gaps.\n'
        'Raw event counts, not exposure-normalized failure probability. No TF transform is applied.',
        ha='center', fontsize=8, color='#555555',
    )
    figure.subplots_adjust(left=0.11, right=0.97, bottom=0.13, top=0.87)
    figure.savefig(path)
    figure.clear()


def write_reports(output: Path, config: Config, bags: list[dict]) -> None:
    tables = {'bag_summary.csv': bags}
    for key, filename in (
        ('bodies', 'body_summary.csv'), ('topics', 'topic_summary.csv'),
        ('gaps', 'topic_gaps.csv'), ('events', 'dropout_events.csv'),
    ):
        tables[filename] = [
            {'bag': bag['bag'], **row} for bag in bags for row in bag.get(key, [])
        ]
    for filename, rows in tables.items():
        write_csv(output / filename, rows)
    document = {
        'schema_version': 1,
        'config': {
            'bag_root': str(config.bag_root),
            'input_position_unit': config.input_position_unit,
            'output_position_unit': 'meter',
        },
        'method': {
            'timestamp': 'bag_recorded_receive_timestamp_not_header_stamp',
            'denominator': 'entire_bag_duration_including_leading_and_trailing_gaps',
            'normal_period': 'median_of_dominant_positive_interval_cluster',
            'minimum_intervals': MIN_INTERVALS,
            'minimum_rate_support': MIN_RATE_SUPPORT,
            'gap_threshold_periods': GAP_FACTOR,
            'internal_missing_time': 'next_timestamp - previous_timestamp - normal_period',
            'bag_mean': 'equal_weight_scored_topics_in_active_body_groups',
            'inactive_groups': 'reported_but_excluded_from_bag_mean',
            'map': 'one_onset_proxy_per_overlapping_gap_episode_per_body',
            'map_excludes': 'never_received_and_unscored_topics_have_no_measurable_onset',
            'causality': 'recorded_gaps_only; cannot_identify_camera_vs_publisher_vs_recording_loss',
        },
        'bags': bags,
    }
    with (output / 'report.json').open('w', encoding='utf-8') as stream:
        json.dump(document, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    # Tables remain available even if a plotting backend fails.
    draw_map(output / 'dropout_map.png', bags, tables['dropout_events.csv'])
