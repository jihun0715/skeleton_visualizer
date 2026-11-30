"""Conventional display connections between mocap segment origins.

These connections are a visualization aid, not anatomical joint centers or
constraints on physical bone lengths.
"""

from collections.abc import Sequence


DEFAULT_SEGMENT_NAMES = (
    "Pelvis", "Trunk", "HeadNeck",
    "LUpperArm", "LForearm", "LHand",
    "RUpperArm", "RForearm", "RHand",
    "LThigh", "LShank", "LFoot", "RThigh", "RShank", "RFoot",
)

SEGMENT_CONNECTIONS = (
    ("Pelvis", "Trunk"), ("Trunk", "HeadNeck"),
    ("Trunk", "LUpperArm"), ("LUpperArm", "LForearm"), ("LForearm", "LHand"),
    ("Trunk", "RUpperArm"), ("RUpperArm", "RForearm"), ("RForearm", "RHand"),
    ("Pelvis", "LThigh"), ("LThigh", "LShank"), ("LShank", "LFoot"),
    ("Pelvis", "RThigh"), ("RThigh", "RShank"), ("RShank", "RFoot"),
)


def _normalize_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Each segment name must be a nonempty string.")
    return "".join(character.lower() for character in name if character.isalnum())


def skeleton_edges(segment_names: Sequence[str]) -> list[tuple[int, int]]:
    """Return index pairs for available segments, preserving the input ordering.

    Case, underscores, spaces, and slashes are ignored when matching names.
    Missing segments do not create guessed connections; unknown names are still
    rendered as points by the viewer.
    """
    normalized = [_normalize_name(name) for name in segment_names]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Segment names must be unique after normalization.")
    lookup = {name: index for index, name in enumerate(normalized)}
    edges = []
    for parent, child in SEGMENT_CONNECTIONS:
        parent_key, child_key = _normalize_name(parent), _normalize_name(child)
        if parent_key in lookup and child_key in lookup:
            edges.append((lookup[parent_key], lookup[child_key]))
    return edges
