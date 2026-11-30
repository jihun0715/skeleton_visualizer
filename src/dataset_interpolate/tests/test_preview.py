"""Preview averaging preserves frame identity, source identity, and clip bounds."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from dataset_interpolate.config import load_config
from dataset_interpolate.preview import PreviewCollector


EPOCH_NS = 1_750_000_000_000_000_000
STEP_NS = 20_000_000
SOURCE = {
    "source_bag": "/capture/session_a",
    "source_fingerprint": {"size": 123456, "mtime_ns": EPOCH_NS},
    "group": "Body0_dynamic",
}


class PreviewDataset:
    """Only the paths and metadata needed by the preview collector."""

    def __init__(self, paths=None, metadata=None):
        self.paths = paths or [Path("/dataset/a/window_00000.npz"), Path("/dataset/a/window_00001.npz")]
        self.metadata = metadata or [deepcopy(SOURCE) for _ in self.paths]

    def read_window(self, index):
        return {"metadata": self.metadata[index]}


def _window(frame_numbers, error=0.0):
    frame_numbers = np.asarray(frame_numbers)
    target = np.zeros((len(frame_numbers), 2, 3), dtype=np.float32)
    target[:, 1, 0] = frame_numbers * 0.01
    target[:, 1, 2] = -0.4
    prediction = target.copy()
    prediction[:, 1, 0] += error
    stamps = EPOCH_NS + frame_numbers.astype(np.int64) * STEP_NS
    return prediction, target, stamps


def _update(collector, index, frame_numbers, error=0.0):
    prediction, target, stamps = _window(frame_numbers, error)
    collector.update([index], prediction[None], target[None], stamps[None])


def test_overlap_is_averaged_by_exact_timestamp_across_batches():
    collector = PreviewCollector(PreviewDataset(), max_frames=20)
    _update(collector, 0, [0, 1, 2], error=0.02)
    _update(collector, 1, [1, 2, 3], error=0.08)
    target, prediction, seconds = collector.arrays()

    assert target.shape == prediction.shape == (4, 2, 3)
    np.testing.assert_allclose(seconds, [0, 0.02, 0.04, 0.06], rtol=0, atol=1e-12)
    np.testing.assert_allclose(prediction[:, 1, 0] - target[:, 1, 0], [0.02, 0.05, 0.05, 0.08], atol=1e-8)
    np.testing.assert_array_equal(target, _window([0, 1, 2, 3])[1])


def test_clip_limit_keeps_averaging_retained_frames_from_later_windows():
    collector = PreviewCollector(PreviewDataset(), max_frames=3)
    _update(collector, 0, [0, 1, 2], error=0.02)
    _update(collector, 1, [1, 2, 3], error=0.08)
    _update(collector, 1, [2, 3, 4], error=0.14)
    # A later non-overlapping window must not enlarge the bounded preview.
    _update(collector, 1, [5, 6, 7], error=10.0)
    target, prediction, seconds = collector.arrays()

    assert len(target) == 3
    np.testing.assert_allclose(seconds, [0, 0.02, 0.04], rtol=0, atol=1e-12)
    np.testing.assert_allclose(prediction[:, 1, 0] - target[:, 1, 0], [0.02, 0.05, 0.08], atol=1e-8)


def test_one_frame_bound_is_supported():
    collector = PreviewCollector(PreviewDataset(), max_frames=1)
    _update(collector, 0, [0, 1, 2], error=0.02)
    _update(collector, 1, [0, 1, 2], error=0.08)
    target, prediction, seconds = collector.arrays()

    assert target.shape == prediction.shape == (1, 2, 3)
    np.testing.assert_array_equal(seconds, [0])
    np.testing.assert_allclose(prediction[0, 1, 0], 0.05, atol=1e-8)


@pytest.mark.parametrize("changed_key,changed_value", [
    ("source_bag", "/capture/session_b"),
    ("source_fingerprint", {"size": 999999, "mtime_ns": EPOCH_NS}),
    ("group", "Body1_dynamic"),
])
def test_different_source_in_same_directory_is_excluded(changed_key, changed_value):
    changed = deepcopy(SOURCE)
    changed[changed_key] = changed_value
    dataset = PreviewDataset(metadata=[deepcopy(SOURCE), changed])
    collector = PreviewCollector(dataset, max_frames=20)
    _update(collector, 0, [0, 1, 2], error=0.02)
    _update(collector, 1, [1, 2, 3], error=10.0)
    target, prediction, seconds = collector.arrays()

    assert len(seconds) == 3
    np.testing.assert_allclose(prediction[:, 1, 0] - target[:, 1, 0], 0.02, atol=1e-8)


def test_different_directory_is_excluded_even_with_identical_metadata():
    dataset = PreviewDataset(paths=[Path("/dataset/a/window.npz"), Path("/dataset/b/window.npz")])
    collector = PreviewCollector(dataset, max_frames=20)
    _update(collector, 0, [0, 1, 2], error=0.02)
    _update(collector, 1, [1, 2, 3], error=10.0)
    target, prediction, seconds = collector.arrays()

    assert len(seconds) == 3
    np.testing.assert_allclose(prediction[:, 1, 0] - target[:, 1, 0], 0.02, atol=1e-8)


def test_conflicting_ground_truth_at_one_timestamp_is_reported():
    collector = PreviewCollector(PreviewDataset(), max_frames=20)
    _update(collector, 0, [0, 1, 2])
    prediction, target, stamps = _window([1, 2, 3])
    target[0, 1, 2] += 0.01
    with pytest.raises(ValueError, match="disagree on GT"):
        collector.update([1], prediction[None], target[None], stamps[None])


def test_arrays_are_sorted_even_if_windows_arrive_out_of_order():
    collector = PreviewCollector(PreviewDataset(), max_frames=20)
    _update(collector, 1, [2, 3, 4])
    _update(collector, 0, [0, 1, 2])
    target, prediction, seconds = collector.arrays()

    np.testing.assert_array_equal(target, _window([0, 1, 2, 3, 4])[1])
    np.testing.assert_array_equal(prediction, target)
    np.testing.assert_allclose(seconds, np.arange(5) * 0.02, rtol=0, atol=1e-12)


def test_accumulation_does_not_modify_input_or_share_returned_arrays():
    collector = PreviewCollector(PreviewDataset(), max_frames=20)
    prediction, target, stamps = _window([0, 1, 2], error=0.03)
    original_prediction, original_target = prediction.copy(), target.copy()
    collector.update([0], prediction[None], target[None], stamps[None])
    _update(collector, 1, [0, 1, 2], error=0.09)
    np.testing.assert_array_equal(prediction, original_prediction)
    np.testing.assert_array_equal(target, original_target)

    first_target, first_prediction, _ = collector.arrays()
    first_target[:] = 99
    first_prediction[:] = 99
    next_target, next_prediction, _ = collector.arrays()
    np.testing.assert_array_equal(next_target, original_target)
    np.testing.assert_allclose(next_prediction[:, 1, 0] - next_target[:, 1, 0], 0.06, atol=1e-8)


def test_empty_preview_has_clear_error():
    collector = PreviewCollector(PreviewDataset(), max_frames=20)
    with pytest.raises(ValueError, match="No preview frames"):
        collector.arrays()


@pytest.mark.parametrize("up_axis", ["y", "z"])
def test_config_accepts_vertical_axes_supported_by_viewer(tmp_path, up_axis):
    path = tmp_path / "test.json"
    path.write_text(json.dumps({
        "test_dir": ["/dataset/test"],
        "checkpoint": "model.pt",
        "up_axis": up_axis,
    }), encoding="utf-8")
    assert load_config(path, "test").up_axis == up_axis


def test_config_rejects_unsupported_vertical_axis(tmp_path):
    path = tmp_path / "test.json"
    path.write_text(json.dumps({
        "test_dir": ["/dataset/test"],
        "checkpoint": "model.pt",
        "up_axis": "x",
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="up_axis"):
        load_config(path, "test")
