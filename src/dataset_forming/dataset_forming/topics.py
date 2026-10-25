"""Canonical segment aliases for Body0/Body1, static/dynamic and namespaces."""

from dataclasses import dataclass
import re

from .config import SEGMENTS


PATTERN = re.compile(
    r'^(?P<ns>(?:/[^/]+)*)/(?P<body>Body\d+)_(?P<mode>static|dynamic)_(?P<part>.+)/pose$',
    re.IGNORECASE,
)
ALIASES = {re.sub(r'[^a-z0-9]', '', name.lower()): name for name in SEGMENTS}


@dataclass(frozen=True)
class Topic:
    group: str
    segment: str
    mode: str


def parse_topic(name: str) -> Topic | None:
    match = PATTERN.fullmatch(name)
    if match is None:
        return None
    part = re.sub(r'[^a-z0-9]', '', match['part'].lower())
    if part not in ALIASES:
        return None  # WRTLab, markers and joint-center topics are not segment origins.
    body = 'Body' + str(int(match['body'][4:]))
    mode = match['mode'].lower()
    return Topic(f'{match["ns"]}/{body}_{mode}', ALIASES[part], mode)
