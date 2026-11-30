"""Offline ROS 2 bag conversion with recorded/header clocks and byte-preserving export."""

from collections import Counter, defaultdict
import hashlib
import heapq
import json
import os
from pathlib import Path
import re
import struct
import tempfile

import numpy as np

from .alignment import align_stream, motion_flags, packet_period, regrid_mocap, valid_rows
from .schema import SEGMENTS, MISSING, OBSERVED, ALIGNED, FILLED

IMU_TYPE = 'sensor_msgs/msg/Imu'
POSE_TYPE = 'geometry_msgs/msg/PoseStamped'
IMU_TOPICS = tuple(f'/ebimu/imu_{i}/data' for i in range(9))
IMU_NAMES = ('imu_0', 'LThigh', 'RThigh', 'LShank', 'RShank', 'imu_5', 'imu_6', 'imu_7', 'imu_8')
UNIT_SCALE = {'m': 1., 'cm': .01, 'mm': .001}
_POSE_TOPIC = re.compile(r'^(.*?/Body\d+_(?:static|dynamic))_(.+)/pose$', re.I)
_ALIASES = {s.lower(): s for s in SEGMENTS}


class _RecordingID:
    """Identify a recording independently of path, storage backend or inter-topic tie order."""

    def __init__(self, connections):
        self.streams = {(c.topic, c.msgtype): hashlib.sha256() for c in connections}

    def add(self, connection, time_ns, payload):
        digest = self.streams[connection.topic, connection.msgtype]
        digest.update(struct.pack('<qQ', time_ns, len(payload)))
        digest.update(payload)

    def finish(self):
        digest = hashlib.sha256()
        for names, stream in sorted(self.streams.items()):
            digest.update(('\0'.join(names) + '\0').encode())
            digest.update(stream.digest())
        return digest.hexdigest()


def _store():
    from rosbags.typesys import Stores, get_typestore
    return get_typestore(Stores.ROS2_HUMBLE)


def _select_group(connections, requested):
    groups = defaultdict(dict)
    nonempty = set()
    for c in connections:
        match = _POSE_TOPIC.fullmatch(c.topic)
        if not match or c.msgtype != POSE_TYPE or c.topic.startswith('/repaired/'):
            continue
        name = _ALIASES.get(re.sub('[^a-z0-9]', '', match[2].lower()))
        if name:
            group = match[1]
            if name in groups[group] and groups[group][name] != c.topic:
                raise ValueError(f'Duplicate segment {group}/{name}')
            groups[group][name] = c.topic
            if c.msgcount:
                nonempty.add(group)
    if requested is None:
        if len(nonempty) != 1:
            raise ValueError(f'Select a recorded mocap group with --group. Active groups: {sorted(nonempty)}')
        requested = next(iter(nonempty))
    if requested not in nonempty:
        reason = 'No recorded mocap messages in' if requested in groups else 'Unknown mocap group'
        raise ValueError(f'{reason} {requested}. Active groups: {sorted(nonempty)}')
    return requested, groups[requested]


def _vec(v):
    return (v.x, v.y, v.z)


def _quat(q):
    return (q.x, q.y, q.z, q.w)


def _column(records, column, dtype, width=None):
    arr = np.asarray([r[column] for r in records], dtype=dtype)
    return arr if width is None else arr.reshape(-1, width)


def _raw_stream(records, imu=False):
    times = _column(records, 0, np.int64)
    order = np.argsort(times, kind='stable')
    if len(order):
        order = order[np.r_[np.diff(times[order]) != 0, True]]
    headers = _column(records, 1, np.int64)
    frame_ids = set(r[2] for r in records)
    if len(frame_ids) > 1:
        raise ValueError(f'Frame ID changes inside a topic: {sorted(frame_ids)}')
    t = times[order]
    period, support = packet_period(t)
    # Keep original-topic indices even after sorting and collapsing duplicate stamps.
    arrays = {'time': t, 'header': headers[order], 'source_index': order.astype(np.int64)}
    channels = [('acc', 3), ('gyro', 3), ('quat', 4)] if imu else [('pos', 3), ('quat', 4)]
    diagnostics = {
        'messages': len(times), 'unique_stamps': len(order), 'frame_id': next(iter(frame_ids), ''),
        'header_zero': int(np.count_nonzero(headers == 0)),
        'header_backward': int(np.count_nonzero(np.diff(headers) < 0)),
        'recorded_backward': int(np.count_nonzero(np.diff(times) < 0)),
        'period_ns': period, 'period_support': support,
        'period_status': ('undetermined' if period is None else 'low_support' if support < .5 else 'ok'),
        'internal_gaps': (int(np.count_nonzero(np.diff(t) > 1.5 * period)) if period else None),
    }
    for k, (name, width) in enumerate(channels, 3):
        array = _column(records, k, np.float64, width)[order]
        good = valid_rows(array, quaternion=width == 4)
        diagnostics[f'invalid_{name}'] = int(np.count_nonzero(~good))
        array[~good] = np.nan
        arrays[name] = array
    if imu:
        diagnostics['covariance_unavailable_counts'] = _column(records, 6, int, 3).sum(axis=0).tolist()
    return arrays, diagnostics


def validate_conversion_options(rate, position_unit, imu_topics=None, imu_names=None):
    if position_unit not in UNIT_SCALE or not np.isfinite(rate) or not 0 < rate <= 10000:
        raise ValueError('Select units mm/cm/m and a sample rate in (0, 10000] Hz')
    if any(x is not None and not isinstance(x, (list, tuple)) for x in (imu_topics, imu_names)):
        raise ValueError('IMU topics and names must be ordered lists')
    topics = list(IMU_TOPICS if imu_topics is None else imu_topics)
    names = list(IMU_NAMES if imu_names is None and topics == list(IMU_TOPICS)
                 else topics if imu_names is None else imu_names)
    if (len(topics) != 9 or not all(isinstance(x,str) and x.startswith('/') for x in topics) or len(set(topics)) != 9
            or len(names) != 9 or not all(isinstance(x,str) and x for x in names) or len(set(names)) != 9):
        raise ValueError('Provide nine distinct absolute IMU topics and nine distinct sensor names')
    return topics, names


def convert_bag(bag: Path, *, group=None, rate=50.0, position_unit='mm', imu_topics=None, imu_names=None):
    """Build a full-take grid; missing sensors and absent segments remain masked."""
    from rosbags.rosbag2 import Reader
    path = Path(bag).resolve()
    topics, names = validate_conversion_options(rate, position_unit, imu_topics, imu_names)
    store = _store()
    with Reader(path) as reader:
        if not reader.message_count:
            raise ValueError(f'Empty bag: {path}')
        group, by_segment = _select_group(reader.connections, group)
        pose_topics = set(by_segment.values())
        imu_set = set(topics)
        records = defaultdict(list)
        counts = Counter()
        fingerprint = _RecordingID(reader.connections)
        start, end = reader.start_time, reader.end_time - 1
        for c, stamp, payload in reader.messages():
            counts[c.id] += 1
            fingerprint.add(c, stamp, payload)
            if c.topic not in imu_set and c.topic not in pose_topics:
                continue
            if c.topic in imu_set and c.msgtype != IMU_TYPE:
                raise ValueError(f'{c.topic} is {c.msgtype}, expected {IMU_TYPE}')
            msg = store.deserialize_cdr(payload, c.msgtype)
            clock = msg.header.stamp
            head = (stamp, clock.sec * 10**9 + clock.nanosec, msg.header.frame_id)
            if c.topic in imu_set:
                flags = tuple(v[0] == -1 for v in (msg.linear_acceleration_covariance,
                                                   msg.angular_velocity_covariance, msg.orientation_covariance))
                values = (_vec(msg.linear_acceleration), _vec(msg.angular_velocity), _quat(msg.orientation), flags)
            else:
                values = (_vec(msg.pose.position), _quat(msg.pose.orientation))
            records[c.topic].append(head + values)
        if any(counts[c.id] != c.msgcount for c in reader.connections):
            raise ValueError(f'Read message count disagrees with bag metadata: {path}')
        if not any(records[t] for t in topics):
            imu_counts = Counter()
            for c in reader.connections:
                if c.msgtype == IMU_TYPE:
                    imu_counts[c.topic] += counts[c.id]
            raise ValueError(f'No IMU messages on the selected topics: {topics}. '
                             f'IMU topics in bag (message counts): {dict(sorted(imu_counts.items()))}')
    grid = start + np.rint(np.arange(int((end - start) * rate / 1e9) + 1) * (1e9 / rate)).astype(np.int64)
    grid = grid[grid <= end]
    data = {'time_ns': grid, 'sample_rate_hz': np.array(rate), 'imu_names': np.asarray(names),
            'segment_names': np.asarray(SEGMENTS)}
    diagnostics = {}
    for streams, imu in [(topics, True), ([by_segment.get(s) for s in SEGMENTS], False)]:
        for index, topic in enumerate(streams):
            raw, info = _raw_stream(records[topic], imu)
            if topic:
                diagnostics[topic] = info
            if not imu:
                raw['pos'] *= UNIT_SCALE[position_unit]
                for component, values in [('pos', raw['pos']), ('rot', raw['quat'])]:
                    flags = motion_flags(raw['time'], values, info['period_ns'], component == 'rot')
                    raw[f'{component}_qc'] = flags
                    info[f'{component}_held_samples'] = int(np.count_nonzero(flags & 1))
                    info[f'{component}_speed_outliers'] = int(np.count_nonzero(flags & 2))
            prefix = 'raw_imu_' if imu else 'raw_'
            for key, vector in raw.items():
                data[f'{prefix}{key}_{index}'] = vector
            if imu:
                for rawkey, key, flag in [('acc', 'acc_sensor', 'acc_valid'), ('gyro', 'gyro', 'gyro_valid'),
                                          ('quat', 'imu_quat', 'imu_orientation_valid')]:
                    if key not in data:
                        data[key] = np.full((len(grid), 9, raw[rawkey].shape[1]), np.nan, np.float32)
                        data[flag] = np.zeros((len(grid), 9), bool)
                    values, source = align_stream(raw['time'], raw[rawkey], grid, info['period_ns'], rawkey == 'quat')
                    data[key][:, index] = values
                    data[flag][:, index] = source != MISSING
    frames = {diagnostics[t]['frame_id'] for t in pose_topics if diagnostics[t]['messages']}
    if len(frames) > 1:
        raise ValueError(f'Mocap segments use different coordinate frames: {sorted(frames)}')
    meta = {'schema': 'dataset_interpolate.trial.v1', 'schema_version': 1, 'bag_id': fingerprint.finish(),
            'source_bag': str(path), 'relative_bag': path.name, 'group': group, 'imu_topics': topics,
            'imu_names': names, 'segment_topics': by_segment, 'source_position_unit': position_unit,
            'world_frame': next(iter(frames), ''), 'time_source': 'recorded', 'time_offset_ns': 0,
            'quaternion_order': 'xyzw', 'gap_factor': 1.5, 'diagnostics': diagnostics,
            'mocap_qc_bits': {'1': 'identical for at least 0.5 s at normal cadence',
                              '2': 'speed above Q3 + 6 IQR and 0.25 m/s or 45 deg/s'},
            'start_ns': int(start), 'end_ns': int(end), 'ignore_imu_covariance': True}
    data['metadata_json'] = np.asarray(json.dumps(meta, ensure_ascii=False, allow_nan=False))
    regrid_mocap(data)
    return data


def _pose_message(store, frame_id, header_ns, position, quaternion):
    types = store.types
    sec, ns = divmod(int(header_ns), 10**9)
    header = types['std_msgs/msg/Header'](types['builtin_interfaces/msg/Time'](sec, ns), frame_id)
    pose = types['geometry_msgs/msg/Pose'](types['geometry_msgs/msg/Point'](*position),
                                         types['geometry_msgs/msg/Quaternion'](*quaternion))
    return types[POSE_TYPE](header, pose)


def _synth_events(data, j, meta, skipped):
    """Emit grid estimates only for absent packets; invalid received packets use original timestamps."""
    t = data[f'raw_time_{j}']
    headers = data[f'raw_header_{j}']
    period, _ = packet_period(t)
    grid = data['time_ns']
    ps, qs = data['filled_pos_source'][:, j], data['filled_rot_source'][:, j]
    candidates = np.flatnonzero(((ps == FILLED) | (qs == FILLED)) & (ps != MISSING) & (qs != MISSING))
    name = str(data['segment_names'][j])
    if period is None:
        skipped[name, 'unknown_period'] += len(candidates)
        return
    for i in candidates:
        stamp = int(grid[i])
        right = int(np.searchsorted(t, stamp))
        if right == 0 or right == len(t) or t[right] == stamp:
            continue
        lo, hi = int(t[right - 1]), int(t[right])
        if hi - lo <= 1.5 * period:
            continue
        # Adjacent records already represent their own sampling instants, including off-grid ones.
        if min(stamp - lo, hi - stamp) < 0.5 * period:
            continue
        lheader, rheader = int(headers[right - 1]), int(headers[right])
        elapsed = rheader - lheader
        if (lheader <= 0 or elapsed <= 0
                or abs(elapsed - (hi - lo)) > max(5 * period, (hi - lo) / 5)):
            skipped[name, 'unreliable_header_clock'] += 1
            continue
        header = lheader + ((stamp - lo) * elapsed + (hi - lo) // 2) // (hi - lo)
        yield stamp, j, header, int(ps[i]), int(qs[i]), i


def _clone_connection(writer, c, store, topic=None):
    kwargs = {'serialization_format': c.ext.serialization_format,
              'offered_qos_profiles': c.ext.offered_qos_profiles}
    if c.digest and (c.msgdef.data or c.msgtype not in store.types):
        # Unknown custom messages can still be copied as native CDR with the original type hash.
        kwargs.update(msgdef=c.msgdef.data, rihs01=c.digest)
    else:
        # Historical Humble bags frequently have no embedded type definitions.
        if c.msgtype not in store.types and c.msgdef.data:
            from rosbags.typesys import get_types_from_msg, get_types_from_idl
            definitions = (get_types_from_idl(c.msgdef.data) if c.msgdef.format.name == 'IDL'
                           else get_types_from_msg(c.msgdef.data, c.msgtype))
            store.register(definitions)
        if c.msgtype not in store.types:
            raise ValueError(f'Cannot copy {c.topic}: type definition missing for {c.msgtype}')
        kwargs['typestore'] = store
    return writer.add_connection(topic or c.topic, c.msgtype, **kwargs)


_SOURCE_FILE = 'repair_sources.npz'


def read_repair_sources(bag):
    """Read exported provenance; each per-segment row keys a repaired topic + recorded timestamp."""
    with np.load(Path(bag) / _SOURCE_FILE, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def read_repaired_bag(bag):
    """Read emitted PoseStamped values together with their validated component sources (native units)."""
    from rosbags.rosbag2 import Reader
    sources = read_repair_sources(bag)
    store = _store()
    rows = {}
    with Reader(Path(bag)) as reader:
        for j, name in enumerate(sources['topics'].tolist()):
            if not name:
                continue
            times = sources[f'time_ns_{j}']
            for column in ('pos_source', 'rot_source'):
                flags = sources[f'{column}_{j}']
                if flags.shape != times.shape or not np.isin(flags, [OBSERVED, ALIGNED, FILLED]).all():
                    raise ValueError(f'Invalid {column} in provenance for {name}')
            if times.ndim != 1 or np.any(np.diff(times) <= 0):
                raise ValueError(f'Invalid repaired time axis for {name}')
            connections = [c for c in reader.connections if c.topic == name and c.msgtype == POSE_TYPE]
            if len(connections) != 1:
                raise ValueError(f'Expected one repaired pose connection for {name}')
            positions, quaternions, stamps = [], [], []
            for i, (c, stamp, payload) in enumerate(reader.messages(connections=connections)):
                if i >= len(times) or times[i] != stamp:
                    raise ValueError(f'Pose timestamp and source mask disagree for {name}')
                msg = store.deserialize_cdr(payload, c.msgtype)
                positions.append(_vec(msg.pose.position))
                quaternions.append(_quat(msg.pose.orientation))
                stamps.append(msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec)
            if len(stamps) != len(times):
                raise ValueError(f'Missing poses in {name}')
            rows[name] = {'time_ns': times, 'header_ns': np.asarray(stamps, dtype=np.int64),
                          'pos': np.asarray(positions).reshape(-1, 3),
                          'quat': np.asarray(quaternions).reshape(-1, 4),
                          'pos_source': sources[f'pos_source_{j}'], 'rot_source': sources[f'rot_source_{j}']}
    return rows


def export_bag(data: dict, original_bag: Path, output_bag: Path) -> None:
    """Publish a new bag and its per-message provenance only after checking source identity."""
    from rosbags.rosbag2 import Reader, Writer, StoragePlugin
    original, out = Path(original_bag).resolve(), Path(output_bag).resolve()
    if out.exists() or out.is_relative_to(original):
        raise ValueError(f'Output must be a new path outside the source bag: {out}')
    meta = json.loads(str(data['metadata_json']))
    topics = [meta['segment_topics'].get(str(name)) for name in data['segment_names']]
    lookup = {name: j for j, name in enumerate(topics) if name}
    scale = UNIT_SCALE[meta['source_position_unit']]
    store = _store()
    skipped = Counter()
    rows = [[] for _ in topics]
    grid_events = heapq.merge(*[_synth_events(data, j, meta, skipped) for j in lookup.values()])
    next_grid = next(grid_events, None)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.repaired-', dir=out.parent) as staging:
        stage = Path(staging) / out.name
        with Reader(original) as reader:
            existing = {c.topic for c in reader.connections}
            if any('/repaired' + topic in existing for topic in lookup):
                raise ValueError('Source already contains destination /repaired topics')
            missing = set(lookup) - existing
            if missing:
                raise ValueError(f'Wrong original bag: missing {sorted(missing)}')
            # ROS 2 metadata v8 uses the QoS format read by both Humble and Jazzy.
            storage = StoragePlugin.MCAP if original.suffix == '.mcap' or any(original.glob('*.mcap*')) else StoragePlugin.SQLITE3
            with Writer(stage, version=8, storage_plugin=storage) as writer:
                copied, repaired = {}, {}
                for c in reader.connections:
                    copied[c.id] = _clone_connection(writer, c, store)
                    if c.topic in lookup:
                        j = lookup[c.topic]
                        if j in repaired:
                            raise ValueError(f'Multiple connections for repaired source {c.topic}')
                        repaired[j] = _clone_connection(writer, c, store, '/repaired' + c.topic)
                fingerprint = _RecordingID(reader.connections)
                counts = Counter()
                raw_counts = Counter()
                topic_counter = Counter()

                def emit(j, stamp, payload, ps, qs):
                    writer.write(repaired[j], stamp, payload)
                    rows[j].append((stamp, ps, qs))

                def emit_grid(event):
                    stamp, j, header, ps, qs, i = event
                    p, q = data['filled_pos'][i, j], data['filled_quat'][i, j]
                    if not np.isfinite(p).all() or not valid_rows(q[None], quaternion=True)[0]:
                        raise ValueError('Filled sources point to invalid pose values')
                    msg = _pose_message(store, meta['world_frame'], header, p.astype(float) / scale, q)
                    emit(j, stamp, store.serialize_cdr(msg, POSE_TYPE), ps, qs)

                for c, stamp, payload in reader.messages():
                    while next_grid and next_grid[0] <= stamp:
                        emit_grid(next_grid)
                        next_grid = next(grid_events, None)
                    fingerprint.add(c, stamp, payload)
                    writer.write(copied[c.id], stamp, payload)
                    counts[c.id] += 1
                    if c.topic not in lookup:
                        continue
                    j = lookup[c.topic]
                    raw_times = data[f'raw_time_{j}']
                    i = int(np.searchsorted(raw_times, stamp))
                    ordinal = topic_counter[c.topic]
                    topic_counter[c.topic] += 1
                    if i >= len(raw_times) or ordinal != data[f'raw_source_index_{j}'][i]:
                        continue  # Preserve all duplicates on the original topic; one record on /repaired.
                    if stamp != data[f'raw_time_{j}'][i]:
                        raise ValueError('Original recorded clock disagrees with NPZ')
                    raw_counts[j] += 1
                    # The actual original packet is authoritative, even for a masked evaluation NPZ.
                    msg = store.deserialize_cdr(payload, c.msgtype)
                    ps = OBSERVED if np.isfinite(_vec(msg.pose.position)).all() else MISSING
                    orientation = np.asarray(_quat(msg.pose.orientation))
                    qs = OBSERVED if valid_rows(orientation[None], quaternion=True)[0] else MISSING
                    if not (ps and qs):
                        for src, val, observed, width in [('pos', 'pos', ps, 3), ('rot', 'quat', qs, 4)]:
                            key = f'raw_filled_{src}_source_{j}'
                            if observed or key not in data or data[key][i] != FILLED:
                                continue
                            v = data[f'raw_filled_{val}_{j}'][i]
                            if not valid_rows(v[None], quaternion=width == 4)[0]:
                                raise ValueError('Filled raw component is invalid')
                            if width == 3:
                                msg.pose.position = store.types['geometry_msgs/msg/Point'](*(v.astype(float) / scale))
                                ps = FILLED
                            else:
                                msg.pose.orientation = store.types['geometry_msgs/msg/Quaternion'](*v)
                                qs = FILLED
                        if not (ps and qs):
                            skipped[str(data['segment_names'][j]), 'partial_pose'] += 1
                            continue
                        payload = store.serialize_cdr(msg, POSE_TYPE)
                    emit(j, stamp, payload, ps, qs)
                while next_grid:
                    emit_grid(next_grid)
                    next_grid = next(grid_events, None)
                if (fingerprint.finish() != meta['bag_id']
                        or any(counts[c.id] != c.msgcount for c in reader.connections)):
                    raise ValueError('Recording identity or count mismatch; export aborted')
                if any(raw_counts[j] != len(data[f'raw_time_{j}']) for j in lookup.values()):
                    raise ValueError('Raw mocap samples do not correspond to original bag')
        sidecar = {'topics': np.asarray(['/repaired' + t if t else '' for t in topics]),
                   'bag_id': np.array(meta['bag_id']), 'unit': np.array(meta['source_position_unit']),
                   'skipped_json': np.array(json.dumps([dict(segment=s, reason=r, count=n)
                                                        for (s, r), n in skipped.items()]))}
        for j, samples in enumerate(rows):
            values = np.asarray(samples, np.int64).reshape(-1, 3)
            order = np.argsort(values[:, 0], kind='stable')
            sidecar[f'time_ns_{j}'] = values[order, 0]
            sidecar[f'pos_source_{j}'] = values[order, 1].astype(np.uint8)
            sidecar[f'rot_source_{j}'] = values[order, 2].astype(np.uint8)
        np.savez_compressed(stage / _SOURCE_FILE, **sidecar)
        os.rename(stage, out)
