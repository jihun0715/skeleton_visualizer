"""Image-first reports: per-bag topic strips, overview and exposure-aware map."""

from datetime import datetime
import json
from pathlib import Path
import re

import numpy as np

from .analysis import GAP_FACTOR, MAP_CELL_METERS, MIN_INTERVALS, MIN_RATE_SUPPORT, NS_PER_SECOND
from .config import Config
from .model import BagData


def make_output_directory(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    target = base / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    target.mkdir(exist_ok=False)
    return target


def new_figure(size):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=size, dpi=160, facecolor='white')
    FigureCanvasAgg(figure)
    return figure


def topic_log_filename(number: int, bag: Path) -> str:
    name = re.sub(r'[^\w.-]+', '_', bag.name)[:80] or 'bag'
    return f'{number:04d}_{name}_topic_log.png'


def plot_times(times, start_ns: int, duration_ns: int, resolution: int = 4000) -> np.ndarray:
    """One dot per sub-pixel bin; never join dots across an empty bin.

    Only the PNG is raster-decimated. All metric calculations use all messages.
    """
    relative = np.asarray(times, dtype=np.int64) - start_ns
    if len(relative) > resolution:
        bins = np.floor(relative / max(duration_ns, 1) * resolution).astype(np.int64)
        _, indices = np.unique(bins, return_index=True)
        relative = relative[indices]
    return relative / NS_PER_SECOND


def draw_topic_log(path: Path, data: BagData, report: dict) -> None:
    rows = report['topics']
    height = max(3.2, len(rows) * 0.38 + 1.6)
    figure = new_figure((16, height))
    axes = figure.subplots(max(1, len(rows)), 1, sharex=True, squeeze=False)[:, 0]
    present = [row for row in rows if row['first_ns'] is not None]
    start = min((row['first_ns'] for row in present), default=data.start_ns)
    end = max((row['last_ns'] for row in present), default=start)
    duration = max(1, end - start)
    x_end = max(duration / NS_PER_SECOND, 0.01)
    group = report['selected_group']
    score = report['mean_normal_percent']
    score_text = 'N/A' if score is None else f'{score:.2f}%'
    figure.text(0.5, 1 - 0.20 / height, f'Skeleton topic activity — {data.path.name}',
                ha='center', va='top', fontsize=13)
    figure.text(0.5, 1 - 0.49 / height,
                f'{group or "No active Body group"}  |  mean normal: {score_text}  |  '
                f'scored: {report["scored_active_topics"]}/{len(rows)} topics',
                ha='center', va='top', fontsize=10)
    for axis, row in zip(axes, rows):
        label = row['topic']
        if group and label.startswith(group + '_'):
            label = label[len(group) + 1:]
        axis.set_ylabel(label, rotation=0, ha='right', va='center', fontsize=9)
        if row['first_ns'] is not None:
            first = (row['first_ns'] - start) / NS_PER_SECOND
            last = (row['last_ns'] - start) / NS_PER_SECOND
            if first > 0:
                axis.axvspan(0, first, color='#eeeeee', zorder=0)
            if last < x_end:
                axis.axvspan(last, x_end, color='#eeeeee', zorder=0)
            times = plot_times(data.topics[row['topic']].times, start, duration)
            axis.plot(times, np.zeros(len(times)), '.', color='#ed4444', markersize=1.2,
                      linestyle='None', markeredgewidth=0, rasterized=True)
        else:
            axis.set_facecolor('#eeeeee')
            axis.text(0.01, 0.5, 'no messages (not scored)', transform=axis.transAxes,
                      color='#777777', va='center', fontsize=8)
        hz = 'N/A Hz' if row['normal_hz'] is None else f'{row["normal_hz"]:.1f} Hz'
        percent = 'N/A' if row['normal_percent'] is None else f'{row["normal_percent"]:.2f}%'
        gaps = 'N/A' if row['gap_count'] is None else str(row['gap_count'])
        axis.text(1.01, 0.5, f'{percent}  |  {hz}  |  gaps {gaps}', transform=axis.transAxes,
                  va='center', fontsize=8)
    if not rows:
        axes[0].text(0.5, 0.5, 'No active skeleton topics — no 0% score assigned',
                     transform=axes[0].transAxes, ha='center', va='center', color='#777777')
    for axis in axes:
        axis.set_xlim(0, x_end)
        axis.set_ylim(-0.6, 0.6)
        axis.set_yticks([])
        axis.grid(axis='x', alpha=0.25)
        axis.tick_params(axis='x', labelsize=8, length=2)
        for spine in axis.spines.values():
            spine.set_color('#bbbbbb')
            spine.set_linewidth(0.5)
    axes[-1].set_xlabel('Elapsed time from first message in selected group (s)', fontsize=9)
    figure.text(0.5, 0.13 / height,
                'Red dots: recorded messages. Blank inside a row: missing messages. '
                'Gray: outside that topic\'s first/last message (excluded).',
                ha='center', fontsize=8, color='#555555')
    figure.subplots_adjust(left=0.27, right=0.82, bottom=0.62 / height,
                           top=1 - 0.95 / height, hspace=0.28)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    figure.clear()


def aggregate_cells(bags: list[dict]) -> list[dict]:
    """Sum time first, divide afterwards: never average per-bag percentages."""
    combined = {}
    for bag in bags:
        for cell in bag.get('spatial_exposure', {}).get('cells', []):
            key = cell['ix'], cell['iy']
            entry = combined.setdefault(key, {'ix': key[0], 'iy': key[1], 'normal_s': 0.0,
                                              'dropout_s': 0.0, 'x_sum': 0.0, 'y_sum': 0.0})
            entry['normal_s'] += cell['normal_s']
            entry['dropout_s'] += cell['dropout_s']
            if cell['normal_s'] > 0:
                entry['x_sum'] += cell['normal_x_m'] * cell['normal_s']
                entry['y_sum'] += cell['normal_y_m'] * cell['normal_s']
    cells = []
    for _, entry in sorted(combined.items()):
        total = entry['normal_s'] + entry['dropout_s']
        if total <= 0:
            continue
        good = entry['normal_s']
        cells.append({**entry, 'dropout_percent': 100 * entry['dropout_s'] / total,
                      'normal_x_m': entry['x_sum'] / good if good else None,
                      'normal_y_m': entry['y_sum'] / good if good else None})
    return cells


def draw_map(path: Path, bags: list[dict]) -> None:
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap

    events = [event for bag in bags for event in bag.get('events', [])]
    cells = aggregate_cells(bags)
    figure = new_figure((15, 7.2))
    left, right = figure.subplots(1, 2, sharex=True, sharey=True)
    normal = [cell for cell in cells if cell['normal_s'] > 0]
    if normal:
        left.scatter([cell['normal_x_m'] for cell in normal], [cell['normal_y_m'] for cell in normal],
                     c='#2aa650', s=11, alpha=0.30, linewidths=0, label='Normal locations', zorder=2)
    for method, marker, label in (
        ('trunk_near_onset', 'o', 'Dropout onset'),
        ('last_before_trunk_gap', 'x', 'Last position before Trunk loss'),
    ):
        points = [event for event in events if event['position_method'] == method]
        if points:
            left.scatter([p['x_m'] for p in points], [p['y_m'] for p in points],
                         c='#e75b5b', marker=marker, s=13, alpha=0.18, linewidths=0.7,
                         label=label, zorder=3)
    if cells:
        size = MAP_CELL_METERS
        vertices = [[(cell['ix'] * size, cell['iy'] * size),
                     ((cell['ix'] + 1) * size, cell['iy'] * size),
                     ((cell['ix'] + 1) * size, (cell['iy'] + 1) * size),
                     (cell['ix'] * size, (cell['iy'] + 1) * size)] for cell in cells]
        color_map = LinearSegmentedColormap.from_list('continuity', ['#79c98d', '#f6e6bd', '#ea8c8c'])
        collection = PolyCollection(vertices, array=np.array([c['dropout_percent'] for c in cells]),
                                    cmap=color_map, edgecolors='none', clim=(0, 100), zorder=1)
        right.add_collection(collection)
        right.autoscale_view()
        bar = figure.colorbar(collection, ax=right, fraction=0.045, pad=0.025)
        bar.set_label('Dropout time / located, scored time (%)', fontsize=9)
    else:
        right.text(0.5, 0.5, 'No valid Trunk exposure for a rate map',
                   transform=right.transAxes, ha='center', va='center', fontsize=10)
    located = sum(event['x_m'] is not None for event in events)
    failures = sum(bag['status'] == 'error' for bag in bags)
    unlocated = sum(bag.get('spatial_exposure', {}).get('unlocated_s', 0) for bag in bags)
    figure.suptitle('Skeleton continuity map — selected active group from each bag', fontsize=14, y=0.97)
    figure.text(0.5, 0.91,
                f'{len(bags) - failures} processed bags / {failures} failed  |  '
                f'{located}/{len(events)} dropout onsets located  |  '
                f'{unlocated:.2f} s without a usable Trunk position', ha='center', fontsize=10)
    left.set_title('Normal locations + faint dropout onsets', fontsize=11)
    right.set_title('Visit-time-normalized dropout ratio (25 cm cells)', fontsize=11)
    for axis in (left, right):
        axis.set_xlabel('Mocap X (m)')
        axis.set_aspect('equal', adjustable='box')
        axis.grid(True, alpha=0.20)
        axis.set_axisbelow(True)
        axis.margins(0.08)
    left.set_ylabel('Mocap Y (m)')
    if normal or located:
        left.legend(loc='best', fontsize=8)
    else:
        left.text(0.5, 0.5, 'No located samples', transform=left.transAxes,
                  ha='center', va='center', color='#777777')
    figure.text(0.5, 0.045,
                'Right: seconds with any scored topic missing / seconds with a recent Trunk position, '
                'within the common scored interval.\n'
                'Unknown positions during Trunk loss are excluded from the ratio, not counted as normal. '
                'Red onset counts on the left are not failure probabilities.',
                ha='center', fontsize=8, color='#555555')
    figure.subplots_adjust(left=0.07, right=0.96, bottom=0.15, top=0.84, wspace=0.19)
    figure.savefig(path)
    figure.clear()


def draw_summaries(output: Path, bags: list[dict]) -> None:
    # Keep long batch reports readable without creating an enormous single PNG.
    for page, offset in enumerate(range(0, max(1, len(bags)), 60)):
        rows = bags[offset:offset + 60]
        height = max(3.2, len(rows) * 0.39 + 1.5)
        figure = new_figure((14, height))
        axis = figure.add_subplot(111)
        labels = []
        for index, bag in enumerate(rows):
            group = (bag.get('selected_group') or bag['status']).rsplit('/', 1)[-1]
            name = Path(bag['bag']).name
            labels.append(f'{offset + index + 1:04d}  {name[:42]}\n{group}')
            value = bag.get('mean_normal_percent')
            if value is not None:
                axis.barh(index, value, height=0.55, color='#7bb995')
            text = 'N/A' if value is None else f'{value:.2f}%'
            axis.text(102, index, text, va='center', fontsize=9)
        axis.set_yticks(range(len(rows)), labels, fontsize=8)
        axis.set_xlim(0, 115)
        axis.set_ylim(max(len(rows) - 0.4, 0.6), -0.7)
        axis.set_xticks([0, 25, 50, 75, 100])
        axis.set_xlabel('Mean topic normal time (%) — first to last message of each topic')
        axis.grid(axis='x', alpha=0.25)
        axis.set_axisbelow(True)
        figure.suptitle('Skeleton bag continuity summary', y=1 - 0.18 / height, fontsize=13)
        figure.text(0.5, 0.13 / height,
                    'One active group per bag. Inactive groups are omitted; unscored topics are N/A, not 0%. '
                    'See topic_logs/ for individual topic strips.', ha='center', fontsize=8, color='#555555')
        figure.subplots_adjust(left=0.32, right=0.95, bottom=0.7 / height, top=1 - 0.6 / height)
        filename = 'summary.png' if page == 0 else f'summary_{page + 1:03d}.png'
        figure.savefig(output / filename)
        figure.clear()


def write_reports(output: Path, config: Config, bags: list[dict]) -> None:
    document = {
        'schema_version': 2,
        'config': {'bag_root': str(config.bag_root), 'input_position_unit': config.input_position_unit,
                   'output_position_unit': 'meter'},
        'method': {
            'timestamp': 'bag_recorded_receive_timestamp_not_header_stamp',
            'denominator': 'per_topic_first_to_last_recorded_message; leading/trailing_excluded',
            'selection': 'one_group_per_bag; most_messages_then_lexical_group_name',
            'normal_period': 'median_of_dominant_positive_interval_cluster',
            'minimum_intervals': MIN_INTERVALS, 'minimum_rate_support': MIN_RATE_SUPPORT,
            'gap_threshold_periods': GAP_FACTOR,
            'internal_missing_time': 'next_timestamp - previous_timestamp - normal_period',
            'bag_mean': 'equal_weight_scored_topics_in_selected_group',
            'inactive_groups': 'not_scored_not_plotted',
            'map': 'normal_locations_and_onset_proxies_plus_time_weighted_dropout_ratio',
            'map_cell_size_m': MAP_CELL_METERS,
            'map_denominator': 'located_seconds_in_common_scored_topic_window',
            'map_unknown_positions': 'excluded_from_ratio; never_treated_as_normal',
            'causality': 'recorded_gaps_only; cannot_identify_camera_vs_publisher_vs_recording_loss',
        },
        'bags': bags,
    }
    with (output / 'report.json').open('w', encoding='utf-8') as stream:
        json.dump(document, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    draw_map(output / 'dropout_map.png', bags)
    draw_summaries(output, bags)
