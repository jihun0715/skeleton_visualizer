"""Bounded, timestamp-averaged clips from distinct source bags."""

import json

import numpy as np

from .rotations import project_to_so3


def _source(metadata):
    return (metadata.get("source_bag"), metadata.get("source_fingerprint"), metadata.get("group"))


class PreviewCollector:
    """Average overlapping predictions for one bag/group without changing GT."""

    def __init__(self, dataset, max_frames: int, first_index: int = 0, metadata=None):
        if max_frames < 1:
            raise ValueError("max_frames must be positive")
        self.dataset = dataset
        self.directory = dataset.paths[first_index].parent
        self.max_frames = max_frames
        self.frames = {}
        self.head_frames = {}
        self.orientation_frames = {}
        self.trunk_frames = {}
        self.metadata = dataset.read_window(first_index)["metadata"] if metadata is None else metadata
        self.source = _source(self.metadata)

    def update(self, indices, predictions, targets, timestamps):
        for index, prediction, target, time_ns in zip(indices, predictions, targets, timestamps):
            if self.dataset.paths[index].parent != self.directory:
                continue
            metadata = self.dataset.read_window(index)["metadata"]
            if _source(metadata) == self.source:
                self.add_window(prediction, target, time_ns)

    def add_window(self, prediction, target, time_ns, head_prediction=None, *,
                   prediction_orientation=None, target_orientation=None, orientation_valid=None,
                   prediction_trunk_motion=None, target_trunk_motion=None, trunk_motion_valid=None):
        supplied = [value is not None for value in (prediction_orientation, target_orientation, orientation_valid)]
        if any(supplied) and not all(supplied):
            raise ValueError("Preview needs predicted/target orientations and validity together")
        trunk_supplied = [value is not None for value in (prediction_trunk_motion, target_trunk_motion, trunk_motion_valid)]
        if any(trunk_supplied) and not all(trunk_supplied):
            raise ValueError("Preview needs predicted/target trunk motion and validity together")
        for frame, (stamp, predicted, actual) in enumerate(zip(time_ns, prediction, target)):
            stamp = int(stamp)
            if stamp in self.frames:
                stored = self.frames[stamp]
                if not np.allclose(stored[0], actual, rtol=0, atol=1e-6):
                    raise ValueError("Overlapping preview windows disagree on GT at the same timestamp")
                stored[1] += predicted
                stored[2] += 1
            elif len(self.frames) < self.max_frames:
                self.frames[stamp] = [actual.copy(), predicted.astype(np.float64), 1]
            if stamp in self.frames and prediction_orientation is not None:
                gt, pred, valid = target_orientation[frame], prediction_orientation[frame], orientation_valid[frame]
                if stamp in self.orientation_frames:
                    stored = self.orientation_frames[stamp]
                    if not np.array_equal(stored[1], valid) or not np.allclose(stored[0][valid], gt[valid], rtol=0, atol=1e-6):
                        raise ValueError("Overlapping preview windows disagree on GT orientation")
                    stored[2] += pred
                    stored[3] += 1
                else:
                    self.orientation_frames[stamp] = [gt.copy(), valid.copy(), pred.astype(np.float64), 1]
            if stamp in self.frames and head_prediction is not None:
                probabilities = np.asarray(head_prediction["balance_probabilities"], dtype=np.float64)
                energy = float(head_prediction["energy"])
                if stamp in self.head_frames:
                    stored = self.head_frames[stamp]
                    stored[0] += probabilities
                    stored[1] += energy
                    stored[2] += 1
                else:
                    self.head_frames[stamp] = [probabilities.copy(), energy, 1]
            if stamp in self.frames and prediction_trunk_motion is not None:
                gt, pred, valid = target_trunk_motion[frame], prediction_trunk_motion[frame], trunk_motion_valid[frame]
                if stamp in self.trunk_frames:
                    stored = self.trunk_frames[stamp]
                    if not np.array_equal(stored[1], valid) or not np.allclose(stored[0][valid], gt[valid], rtol=0, atol=1e-6):
                        raise ValueError("Overlapping preview windows disagree on trunk GT")
                    stored[2] += pred
                    stored[3] += 1
                else:
                    self.trunk_frames[stamp] = [gt.copy(), valid.copy(), pred.astype(np.float64), 1]

    def trunk_arrays(self):
        if not self.trunk_frames:
            return {}
        if self.trunk_frames.keys() != self.frames.keys():
            raise ValueError("Preview trunk predictions are missing for some pose frames")
        values = [self.trunk_frames[stamp] for stamp in sorted(self.frames)]
        return {
            "target_trunk_motion": np.stack([value[0] for value in values]),
            "trunk_motion_valid": np.stack([value[1] for value in values]),
            "prediction_trunk_motion": np.stack([value[2] / value[3] for value in values]),
        }

    def orientation_arrays(self):
        if not self.orientation_frames:
            return {}
        if self.orientation_frames.keys() != self.frames.keys():
            raise ValueError("Preview orientations are missing for some pose frames")
        values = [self.orientation_frames[stamp] for stamp in sorted(self.frames)]
        return {
            "target_orientation": np.stack([value[0] for value in values]),
            "orientation_valid": np.stack([value[1] for value in values]),
            "prediction_orientation": project_to_so3(np.stack([value[2] / value[3] for value in values])),
        }

    def head_arrays(self):
        """Window predictions averaged over the same timestamps as the pose clip."""
        if not self.head_frames:
            return {}
        if self.head_frames.keys() != self.frames.keys():
            raise ValueError("Preview head predictions are missing for some pose frames")
        values = [self.head_frames[stamp] for stamp in sorted(self.frames)]
        return {
            "balance_probabilities": np.stack([p / count for p, _, count in values]),
            "energy": np.asarray([e / count for _, e, count in values]),
        }

    def arrays(self):
        if not self.frames:
            raise ValueError("No preview frames collected")
        stamps = sorted(self.frames)
        target = np.stack([self.frames[stamp][0] for stamp in stamps])
        prediction = np.stack([self.frames[stamp][1] / self.frames[stamp][2] for stamp in stamps])
        times = (np.asarray(stamps, dtype=np.int64) - stamps[0]) / 1e9
        return target, prediction, times


class MultiPreviewCollector:
    """Keep the first N distinct bags encountered in the sorted test loader.

    One directory/group per bag is used, so duplicate exports or multiple bodies
    from the same capture cannot consume the whole clip budget or be merged.
    Missing source metadata falls back to the window directory.
    """

    def __init__(self, dataset, max_frames: int, max_sequences: int = 5):
        if max_frames < 1 or max_sequences < 1:
            raise ValueError("Preview frame and sequence limits must be positive")
        self.dataset = dataset
        self.max_frames = max_frames
        self.max_sequences = max_sequences
        self.clips = {}

    def update(self, indices, predictions, targets, timestamps, head_predictions=None, *,
               prediction_orientation=None, target_orientation=None, orientation_valid=None,
               prediction_trunk_motion=None, target_trunk_motion=None, trunk_motion_valid=None):
        for row, (index, prediction, target, time_ns) in enumerate(zip(indices, predictions, targets, timestamps)):
            directory = self.dataset.paths[index].parent
            metadata = self.dataset.read_window(index)["metadata"]
            bag = metadata.get("source_bag") or str(directory)
            key = json.dumps([bag, metadata.get("source_fingerprint")], sort_keys=True)
            clip = self.clips.get(key)
            if clip is None:
                if len(self.clips) >= self.max_sequences:
                    continue
                clip = PreviewCollector(self.dataset, self.max_frames, index, metadata)
                self.clips[key] = clip
            if directory == clip.directory and _source(metadata) == clip.source:
                heads = ({key: head_predictions[key][row] for key in ("balance_probabilities", "energy")}
                         if head_predictions is not None else None)
                rotations = ({} if prediction_orientation is None else {
                    "prediction_orientation": prediction_orientation[row],
                    "target_orientation": target_orientation[row], "orientation_valid": orientation_valid[row]})
                motion = ({} if prediction_trunk_motion is None else {
                    "prediction_trunk_motion": prediction_trunk_motion[row],
                    "target_trunk_motion": target_trunk_motion[row], "trunk_motion_valid": trunk_motion_valid[row]})
                clip.add_window(prediction, target, time_ns, heads, **rotations, **motion)
