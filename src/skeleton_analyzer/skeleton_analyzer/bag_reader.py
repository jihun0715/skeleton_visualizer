"""Read recorded receive timestamps once, deserializing only Trunk positions."""

import math
from pathlib import Path

from .model import BagData, TopicSamples, TrunkTrack, parse_topic


def check_runtime() -> None:
    try:
        import rosbag2_py  # noqa: F401
        from geometry_msgs.msg import PoseStamped  # noqa: F401
        from rclpy.serialization import deserialize_message  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            'ROS 2 Python 환경이 필요합니다. ROS setup.bash를 source하고 '
            'rosbag2_py, geometry_msgs 설치를 확인하세요.'
        ) from error


def storage_for(path: Path) -> str:
    if path.is_file():
        return {'.db3': 'sqlite3', '.mcap': 'mcap'}[path.suffix.lower()]
    import yaml

    with (path / 'metadata.yaml').open(encoding='utf-8') as stream:
        document = yaml.safe_load(stream)
    metadata = document['rosbag2_bagfile_information']
    mode = metadata.get('compression_mode') or ''
    if mode.lower() not in ('', 'none'):
        # SequentialCompressionReader can write decompressed files into the bag.
        # Never modify source data or silently overlook compressed messages.
        raise ValueError(
            f'rosbag2 {mode} 압축 bag은 지원하지 않습니다. 원본을 보존한 별도 '
            '비압축 사본을 분석하세요. MCAP 자체 chunk 압축은 지원합니다.'
        )
    storage = metadata.get('storage_identifier')
    if storage not in ('sqlite3', 'mcap'):
        raise ValueError(f'지원하지 않는 bag storage_identifier: {storage!r}')
    return storage


def read_bag(path: Path) -> BagData:
    # Lazy imports allow unit tests, config validation and --help without ROS.
    import rosbag2_py
    from geometry_msgs.msg import PoseStamped
    from rclpy.serialization import deserialize_message

    reader = rosbag2_py.SequentialReader()
    try:
        reader.open(
            rosbag2_py.StorageOptions(uri=str(path), storage_id=storage_for(path)),
            rosbag2_py.ConverterOptions('', ''),
        )
        metadata = reader.get_metadata()
        start_ns = int(metadata.starting_time.nanoseconds)
        duration_ns = int(metadata.duration.nanoseconds)
        if duration_ns < 0:
            raise ValueError('bag metadata의 duration이 음수입니다.')
        data = BagData(path, start_ns, start_ns + duration_ns, {})
        expected_counts = {}
        for item in metadata.topics_with_message_count:
            topic = item.topic_metadata
            key = parse_topic(topic.name)
            if key is None:
                continue
            if topic.type != 'geometry_msgs/msg/PoseStamped':
                data.warnings.append(f'{topic.name}: 지원하지 않는 타입 {topic.type}; 제외')
                continue
            if topic.serialization_format != 'cdr':
                raise ValueError(f'{topic.name}: CDR이 아닌 메시지 직렬화 형식')
            if topic.name in data.topics:
                raise ValueError(f'bag metadata에 중복 토픽 정의가 있습니다: {topic.name}')
            data.topics[topic.name] = TopicSamples(
                key=key, trunk=TrunkTrack() if key.is_trunk else None,
            )
            expected_counts[topic.name] = int(item.message_count)
        if not data.topics:
            return data
        reader.set_filter(rosbag2_py.StorageFilter(topics=list(data.topics)))
        while reader.has_next():
            topic, payload, recorded_ns = reader.read_next()
            samples = data.topics.get(topic)
            if samples is None:
                continue
            recorded_ns = int(recorded_ns)
            if not data.start_ns <= recorded_ns <= data.end_ns:
                raise ValueError(f'{topic}: 메시지 시각이 metadata의 bag 시간 범위를 벗어납니다.')
            samples.times.append(recorded_ns)
            track = samples.trunk
            if track is None:
                continue
            try:
                message = deserialize_message(payload, PoseStamped)
                position = message.pose.position
                x, y, z = float(position.x), float(position.y), float(position.z)
                if not all(math.isfinite(v) for v in (x, y, z)):
                    raise ValueError('non-finite Trunk position')
                track.frames.add(message.header.frame_id)
            except Exception:
                track.invalid_count += 1
                continue
            track.times.append(recorded_ns)
            track.x.append(x)
            track.y.append(y)
        for topic, samples in data.topics.items():
            if len(samples.times) != expected_counts[topic]:
                raise ValueError(
                    f'{topic}: metadata 메시지 수({expected_counts[topic]})와 '
                    f'실제로 읽은 수({len(samples.times)})가 다릅니다. '
                    '누락된 split 파일/손상된 bag인지 확인하세요.'
                )
            if samples.trunk is not None and samples.trunk.invalid_count:
                data.warnings.append(
                    f'{topic}: 읽을 수 없거나 유한하지 않은 Trunk 위치 '
                    f'{samples.trunk.invalid_count}개; 위치 분석에서만 제외'
                )
        return data
    finally:
        close = getattr(reader, 'close', None)
        if close is not None:
            close()
        del reader
