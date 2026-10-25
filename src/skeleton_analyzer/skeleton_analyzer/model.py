"""Compact input containers; no ROS imports or running nodes required here."""

from array import array
from dataclasses import dataclass, field
from pathlib import Path
import re


TOPIC_PATTERN = re.compile(
    r'^(?P<namespace>(?:/[^/]+)*)/(?P<body>body\d+)'
    r'(?:_(?:(?P<mode>dynamic|static)_)?(?P<part>.+))?/pose$', re.IGNORECASE,
)


@dataclass(frozen=True)
class TopicKey:
    name: str
    namespace: str
    body: str
    mode: str
    part: str

    @property
    def group(self) -> str:
        return f'{self.namespace}/{self.body}_{self.mode}'

    @property
    def is_trunk(self) -> bool:
        return self.part.casefold() == 'trunk'


def parse_topic(name: str) -> TopicKey | None:
    match = TOPIC_PATTERN.fullmatch(name)
    if not match:
        return None
    values = match.groupdict()
    return TopicKey(
        name, values['namespace'], 'Body' + values['body'][4:],
        (values['mode'] or 'unspecified').lower(), values['part'] or '',
    )


@dataclass
class TrunkTrack:
    times: array = field(default_factory=lambda: array('q'))
    x: array = field(default_factory=lambda: array('d'))
    y: array = field(default_factory=lambda: array('d'))
    frames: set[str] = field(default_factory=set)
    invalid_count: int = 0


@dataclass
class TopicSamples:
    key: TopicKey
    times: array = field(default_factory=lambda: array('q'))
    trunk: TrunkTrack | None = None


@dataclass
class BagData:
    path: Path
    start_ns: int
    end_ns: int
    topics: dict[str, TopicSamples]
    warnings: list[str] = field(default_factory=list)
