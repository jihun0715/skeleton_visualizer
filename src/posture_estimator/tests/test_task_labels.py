"""Path routing, Gaussian energy targets and metrics without ML dependencies."""

from pathlib import Path
import unittest

import numpy as np

from posture_estimator.labels import BALANCE_CLASSES, label_from_path, summarize_labels
from posture_estimator.noise import apply_energy_label_noise
from posture_estimator.task_metrics import TaskMetrics


class PathLabelTests(unittest.TestCase):
    def test_user_balance_and_energy_layouts(self):
        for class_id, name in enumerate(BALANCE_CLASSES):
            path = f"/dataset/Soccer_Mocap/jogging_standby/{name}/rosbag2_2026_10_20-11_06_00_humble/window.npz"
            label = label_from_path(path)
            self.assertEqual(label.task, "balance")
            self.assertEqual(label.balance_target, class_id)
            self.assertFalse(label.energy_mask)
        for action in ("accel-decel", "jump", "run", "stand", "walk"):
            for energy in (0, 10, 20, 70, 100):
                label = label_from_path(f"/dataset/Soccer_Mocap/{action}/{energy}/rosbag2_test/window.npz")
                self.assertEqual(label.task, "energy")
                self.assertEqual(label.energy_target, energy)
                self.assertTrue(label.energy_mask)
                self.assertEqual(label.balance_target, -1)

    def test_custom_bag_and_direct_exports_and_subfolders(self):
        for path in ("/dataset/jump/30/bag/window.npz", "/dataset/jump/30/window.npz",
                     "/dataset/jump/30/rosbag2_test/windows/nested/window.npz"):
            self.assertEqual(label_from_path(path).energy_target, 30)
        self.assertEqual(label_from_path(Path("/dataset/walk/LEFT/bag/window.npz")).balance_target, 0)

    def test_unlabelled_bags_do_not_inherit_distant_numbers_or_filename_labels(self):
        for path in ("/dataset/10/261026_test/rosbag2_test/window.npz",
                     "/dataset/left/test/rosbag2_test/window.npz",
                     "/dataset/test/bag/jump__100__left__window.npz"):
            self.assertEqual(label_from_path(path).task, "pose")

    def test_energy_out_of_range_is_rejected_with_path(self):
        for value in ("-1", "101", "999"):
            with self.assertRaisesRegex(ValueError, "energy directory label"):
                label_from_path(f"/dataset/jump/{value}/rosbag2_test/window.npz")

    def test_summary_distinguishes_zero_energy_from_missing_label(self):
        labels = [label_from_path(f"/dataset/walk/{name}/rosbag2_test/window.npz")
                  for name in ("left", "left", "right", "balanced", "0", "100", "unlabelled")]
        summary = summarize_labels(labels)
        self.assertEqual(summary["pose_windows"], 7)
        self.assertEqual(summary["balance_classes"], {"left": 2, "right": 1, "balanced": 1})
        self.assertEqual(summary["energy_windows"], 2)
        self.assertEqual(summary["energy_values"], [0, 100])
        self.assertEqual(summary["pose_only_windows"], 1)


class EnergyNoiseTests(unittest.TestCase):
    def test_masked_seeded_noise_preserves_inputs_and_is_batch_independent(self):
        targets = np.array([10, 0, 100, 50], dtype=np.float32)
        mask = np.array([True, False, True, True])
        indices = np.array([8, 2, 10, 3])
        before = targets.copy()
        result = apply_energy_label_noise(targets, mask, indices, std=10, seed=42)
        np.testing.assert_array_equal(targets, before)
        self.assertEqual(result[1], targets[1])
        separate = np.concatenate([apply_energy_label_noise(targets[i:i+1], mask[i:i+1], indices[i:i+1], seed=42)
                                   for i in range(len(targets))])
        np.testing.assert_array_equal(result, separate)
        order = [3, 0, 1, 2]
        np.testing.assert_array_equal(result[order], apply_energy_label_noise(targets[order], mask[order], indices[order], seed=42))
        self.assertFalse(np.array_equal(result, apply_energy_label_noise(targets, mask, indices, seed=43)))
        np.testing.assert_array_equal(targets, apply_energy_label_noise(targets, mask, indices, std=0))

    def test_sigma_ten_and_no_clipping_bias_at_boundary(self):
        targets = np.full(12000, 100, dtype=np.float32)
        result = apply_energy_label_noise(targets, np.ones(len(targets), dtype=bool), np.arange(len(targets)), seed=17)
        self.assertAlmostEqual(float(result.mean()), 100, delta=0.3)
        self.assertAlmostEqual(float(result.std()), 10, delta=0.3)
        self.assertTrue(np.any(result > 100))

    def test_invalid_noise_values_are_rejected(self):
        for std in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                apply_energy_label_noise(np.array([50.0]), np.array([True]), np.array([0]), std=std)
        with self.assertRaises(ValueError):
            apply_energy_label_noise(np.array([110.0]), np.array([True]), np.array([0]))


class TaskMetricTests(unittest.TestCase):
    def test_clean_metrics_count_only_each_tasks_labels(self):
        metrics = TaskMetrics()
        metrics.update(np.array([[3, 0, 0], [3, 0, 0], [0, 0, 3], [0, 3, 0]]),
                       np.array([999, 999, 999, 80]), np.array([0, 1, 2, -1]),
                       np.array([0, 0, 0, 50]), np.array([False, False, False, True]))
        result = metrics.compute()
        self.assertEqual(result["balance_confusion_matrix"], [[1, 0, 0], [1, 0, 0], [0, 0, 1]])
        self.assertAlmostEqual(result["balance_accuracy"], 2/3)
        self.assertEqual(result["balance_windows"], 3)
        self.assertEqual(result["energy_windows"], 1)
        self.assertEqual(result["energy_mae"], 30)
        self.assertEqual(result["energy_rmse"], 30)

    def test_missing_task_metrics_are_null(self):
        result = TaskMetrics().compute()
        self.assertIsNone(result["balance_accuracy"])
        self.assertIsNone(result["energy_mae"])
        self.assertEqual(result["energy_windows"], 0)


if __name__ == "__main__":
    unittest.main()
