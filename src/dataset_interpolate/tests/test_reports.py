"""Multi-bag identity, numerical diagnostics and real headless report exports."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from dataset_interpolate.preview import MultiPreviewCollector
from dataset_interpolate.reporting import export_visualizations, plot_training_history, sequence_errors


EPOCH_NS = 1_750_000_000_000_000_000
NAMES = ["Pelvis", "LFoot", "RFoot", "Trunk"]
SCHEMA = {"segment_names": NAMES, "root_index": 0, "sample_rate_hz": 50,
          "target_transform": {"name": "pelvis_thigh_yaw"}}


class FakeDataset:
    def __init__(self, bag_ids):
        self.paths = [Path(f"/dataset/bag_{bag}/window_{index:05d}.npz")
                      for index, bag in enumerate(bag_ids)]
        self.metadata = [{"source_bag": f"/capture/bag_{bag}",
                          "source_fingerprint": {"size": bag + 100, "mtime_ns": EPOCH_NS},
                          "group": "Body0_dynamic"} for bag in bag_ids]

    def read_window(self, index):
        return {"metadata": self.metadata[index]}


def update(collector, index, frames=(0, 1), error=0.01):
    frames = np.asarray(frames)
    target = np.zeros((len(frames), len(NAMES), 3))
    target[:, 1] = [0.1, 0.1, -0.8]
    target[:, 2] = [0.1, -0.1, -0.8]
    target[:, 3] = [0, 0, 0.4]
    target[:, 1, 0] += frames * 0.02
    prediction = target.copy()
    prediction[:, 1:, 0] += error
    stamps = EPOCH_NS + frames.astype(np.int64) * 20_000_000
    collector.update([index], prediction[None], target[None], stamps[None])


class MultiPreviewTests(unittest.TestCase):
    def test_first_five_bags_with_overlaps_do_not_merge_equal_timestamps(self):
        dataset = FakeDataset([0, 0, 1, 2, 3, 4, 5, 0])
        collector = MultiPreviewCollector(dataset, max_frames=3, max_sequences=5)
        update(collector, 0, (0, 1, 2), 0.02)
        update(collector, 1, (1, 2, 3), 0.08)
        for index in range(2, 7):
            update(collector, index, error=index)
        update(collector, 7, (2, 3, 4), 0.14)
        self.assertEqual(len(collector.clips), 5)
        clips = list(collector.clips.values())
        self.assertEqual([clip.source[0] for clip in clips], [f"/capture/bag_{i}" for i in range(5)])
        gt, pred, times = clips[0].arrays()
        np.testing.assert_allclose(times, [0, 0.02, 0.04], atol=1e-12)
        np.testing.assert_allclose(pred[:, 1, 0] - gt[:, 1, 0], [0.02, 0.05, 0.08])
        for index, clip in enumerate(clips[1:], 2):
            gt, pred, _ = clip.arrays()
            np.testing.assert_allclose(pred[:, 1, 0] - gt[:, 1, 0], index)

    def test_other_groups_and_duplicate_directories_do_not_fill_bag_budget(self):
        dataset = FakeDataset([0, 0, 0, 1])
        dataset.metadata[1]["group"] = "Body1_dynamic"
        dataset.paths[2] = Path("/dataset/duplicate/window.npz")
        collector = MultiPreviewCollector(dataset, 5)
        update(collector, 0, error=0.02)
        update(collector, 1, error=5)
        update(collector, 2, error=10)
        update(collector, 3, error=0.04)
        self.assertEqual(len(collector.clips), 2)
        gt, pred, _ = next(iter(collector.clips.values())).arrays()
        np.testing.assert_allclose(pred[:, 1, 0] - gt[:, 1, 0], 0.02)

    def test_missing_source_metadata_falls_back_to_directory(self):
        dataset = FakeDataset([0, 1])
        dataset.metadata = [{}, {}]
        collector = MultiPreviewCollector(dataset, 1)
        update(collector, 0)
        update(collector, 1)
        self.assertEqual(len(collector.clips), 2)
        self.assertTrue(all(len(clip.arrays()[0]) == 1 for clip in collector.clips.values()))

    def test_conflicting_gt_is_rejected_and_inputs_are_not_modified(self):
        collector = MultiPreviewCollector(FakeDataset([0]), 5)
        update(collector, 0)
        clip = next(iter(collector.clips.values()))
        gt, pred, _ = clip.arrays()
        original_gt, original_pred = gt.copy(), pred.copy()
        clip.add_window(pred, gt, np.asarray(sorted(clip.frames)))
        np.testing.assert_array_equal(gt, original_gt)
        np.testing.assert_array_equal(pred, original_pred)
        gt[0, 1, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "disagree on GT"):
            clip.add_window(pred, gt, np.asarray(sorted(clip.frames)))


class ReportingTests(unittest.TestCase):
    def test_mm_units_root_exclusion_and_lower_body_selection(self):
        target = np.zeros((2, 4, 3))
        prediction = target.copy()
        prediction[:, 0, 0] = 100
        prediction[:, 1] = [0.03, 0.04, 0]
        prediction[:, 2, 0] = 0.1
        prediction[:, 3, 0] = 0.2
        result = sequence_errors(target, prediction, NAMES, 0)
        np.testing.assert_allclose(result["full_body"], (50 + 100 + 200) / 3)
        np.testing.assert_allclose(result["lower_body"], 75)
        self.assertAlmostEqual(result["per_segment"]["LFoot"], 50)
        self.assertIsNone(sequence_errors(target[:, [0, 3]], prediction[:, [0, 3]], ["Pelvis", "Trunk"], 0)["lower_body"])

    def test_train_only_history_omits_validation_and_empty_history_is_skipped(self):
        history = [{"epoch": 1, "train": {"loss_total": 0.1, "mpjpe_mm": 20}, "validation": None}]
        with patch("dataset_interpolate.reporting._save", side_effect=lambda figure, path: figure):
            figure = plot_training_history(history, "unused.png")
        self.assertEqual([line.get_label() for line in figure.axes[0].lines], ["Train"])
        self.assertEqual(len(figure.axes[2].lines), 0)
        self.assertIsNone(plot_training_history([], "unused.png"))

    def test_five_real_exports_have_unique_paths_source_metadata_and_diagnostics(self):
        from PIL import Image

        collector = MultiPreviewCollector(FakeDataset(range(6)), 2, 5)
        for index in range(6):
            update(collector, index)
        metrics = {"per_segment_mm": dict(zip(NAMES, [0, 10, 10, 10]))}
        history = [{"epoch": 1, "train": {"loss_total": 0.1, "mpjpe_mm": 20,
                                         "lower_body_mpjpe_mm": 18},
                    "validation": {"loss_total": 0.2, "mpjpe_mm": 30, "lower_body_mpjpe_mm": 28}}]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            manifest = export_visualizations(collector, SCHEMA, output, output / "overlay.png",
                                             "z", metrics, history, epoch=1)
            self.assertEqual(len(manifest["clips"]), 5)
            overlays = [Path(clip["files"]["overlay"]) for clip in manifest["clips"]]
            self.assertEqual(overlays, [output / "overlay.png"] + [output / f"overlay_{i:02d}.png" for i in range(2, 6)])
            for clip in manifest["clips"]:
                self.assertEqual(clip["frames"], 2)
                for key in ("overlay", "error_over_time", "per_segment_error", "foot_xyz"):
                    with Image.open(clip["files"][key]) as image:
                        self.assertEqual(image.format, "PNG")
                        self.assertGreater(np.asarray(image).std(), 10)
                with np.load(clip["files"]["preview"], allow_pickle=False) as stored:
                    self.assertEqual(stored["target_pose"].shape, (2, 4, 3))
                    np.testing.assert_array_equal(stored["time_ns"], [EPOCH_NS, EPOCH_NS + 20_000_000])
                    self.assertEqual(json.loads(str(stored["source_json"]))["source_bag"], clip["source_bag"])
            self.assertTrue(Path(manifest["all_test_per_segment_error"]).is_file())
            self.assertTrue(Path(manifest["training_curves"]).is_file())
            self.assertEqual(json.loads((output / "visualizations/manifest.json").read_text()), manifest)


if __name__ == "__main__":
    unittest.main()
