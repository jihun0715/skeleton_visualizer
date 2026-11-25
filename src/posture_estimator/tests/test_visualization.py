"""Viewer contracts and actual headless export checks."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from posture_estimator.skeleton import skeleton_edges
from posture_estimator.visualization import GT_COLOR, PREDICTION_COLOR, visualize_sequence


class SkeletonTests(unittest.TestCase):
    def test_subset_and_names_are_mapped_in_supplied_order(self):
        names = ["L_Shank", "Pelvis", "LThigh", "Head/Neck", "Trunk", "Unknown"]
        self.assertEqual(skeleton_edges(names), [(1, 4), (4, 3), (1, 2), (2, 0)])

    def test_duplicate_aliases_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            skeleton_edges(["LThigh", "L_Thigh"])


class VisualizationTests(unittest.TestCase):
    def setUp(self):
        self.names = ["Pelvis", "LThigh", "LShank", "LFoot"]
        self.target = np.array([
            [[0, 0, 0], [0.1, 0, -0.1], [0.12, 0, -0.5], [0.15, 0, -0.9]],
            [[0, 0, 0], [0.1, 0, -0.1], [0.12, 0.2, -0.5], [0.15, 0.3, -0.8]],
        ])
        self.prediction = self.target + np.array([0.03, 0.02, 0.01])

    def test_headless_png_overlay_uses_shared_equal_axes(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "overlay.png"
            figure, animation = visualize_sequence(
                self.target, self.prediction, self.names, output=output, show=False,
                times=np.array([5.0, 5.02]),
            )
            self.assertIsNone(animation)
            self.assertEqual(len(figure.axes), 4)
            with Image.open(output) as image:
                self.assertEqual(image.format, "PNG")
                self.assertGreater(image.width, 500)
                self.assertGreater(np.asarray(image).std(), 10)
            axes = figure.axes[0]
            limits = np.array([axes.get_xlim3d(), axes.get_ylim3d(), axes.get_zlim3d()])
            self.assertTrue(np.allclose(np.diff(limits, axis=1), np.diff(limits, axis=1)[0]))
            all_points = np.concatenate((self.target, self.prediction), axis=0)
            self.assertTrue(np.all(all_points >= limits[:, 0]))
            self.assertTrue(np.all(all_points <= limits[:, 1]))
            self.assertEqual(axes.lines[0].get_color(), GT_COLOR)
            self.assertEqual(axes.lines[1].get_color(), PREDICTION_COLOR)
            np.testing.assert_array_equal(np.array(axes.lines[0].get_data_3d()).T, self.target[0])
            np.testing.assert_array_equal(np.array(axes.lines[1].get_data_3d()).T, self.prediction[0])
            for view, dimensions in zip(figure.axes[1:], ((1, 2), (0, 2), (1, 0))):
                np.testing.assert_array_equal(np.array(view.lines[0].get_data()).T,
                                              self.target[0][:, dimensions])

    def test_gif_has_multiple_frames_and_fixed_limits(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "overlay.gif"
            figure, animation = visualize_sequence(
                self.target, self.prediction, self.names, output=output, show=False,
                balance_probabilities=np.array([[0.8, 0.1, 0.1], [0.1, 0.2, 0.7]]),
                energy=np.array([20.0, 75.5]),
            )
            self.assertTrue(any("BALANCE: LEFT  |  80%" == text.get_text() for text in figure.texts))
            self.assertTrue(any("ENERGY: 20.0 / 100" == text.get_text() for text in figure.texts))
            limits_before = figure.axes[0].get_w_lims()
            animation._func(1)
            self.assertTrue(any("BALANCE: BALANCED  |  70%" == text.get_text() for text in figure.texts))
            self.assertTrue(any("ENERGY: 75.5 / 100" == text.get_text() for text in figure.texts))
            self.assertEqual(figure.axes[0].get_w_lims(), limits_before)
            np.testing.assert_array_equal(np.array(figure.axes[1].lines[1].get_data()).T,
                                          self.prediction[1][:, (1, 2)])
            with Image.open(output) as image:
                self.assertEqual(image.n_frames, 2)

    def test_y_up_preserves_input_coordinates(self):
        figure, _ = visualize_sequence(self.target, self.prediction, self.names, show=False, up_axis="y")
        np.testing.assert_array_equal(np.array(figure.axes[0].lines[0].get_data_3d()).T, self.target[0])
        self.assertEqual(figure.axes[0].get_ylabel(), "Y (m)")
        np.testing.assert_array_equal(np.array(figure.axes[1].lines[0].get_data()).T,
                                      self.target[0][:, (2, 1)])

    def test_trunk_gt_and_prediction_update_with_independent_validity(self):
        from PIL import Image

        names = ["Pelvis", "Trunk", "LFoot"]
        target = np.array([
            [[0, 0, 0], [0, 0, z], [0.1, 0, -0.9]] for z in (0.35, 0.40, 0.45)
        ])
        prediction = target + [0, 0, 0.04]
        gt_motion = np.array([[2.25, 0.8, np.nan, 0.1],
                              [np.nan, 0.9, -0.04, 0.2],
                              [1.35, np.nan, np.nan, np.nan]])
        pred_motion = np.array([[1.10, 0.65, 0.02, -0.05],
                                [1.20, 0.75, 0.03, -0.04],
                                [1.30, 0.85, 0.04, -0.03]])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "trunk.gif"
            figure, animation = visualize_sequence(
                target, prediction, names, show=False, output=output,
                target_trunk_motion=gt_motion, trunk_motion_valid=np.isfinite(gt_motion),
                prediction_trunk_motion=pred_motion,
            )
            captions = {text.get_color(): text for text in figure.texts
                        if text.get_text().startswith("TRUNK ")}
            gt_caption, pred_caption = captions[GT_COLOR], captions[PREDICTION_COLOR]
            self.assertIn("height  2.250 m", gt_caption.get_text())
            self.assertIn("vx +0.800", gt_caption.get_text())
            self.assertIn("vy    N/A", gt_caption.get_text())
            self.assertIn("height  1.100 m", pred_caption.get_text())
            self.assertIn("vz -0.050", pred_caption.get_text())

            floors = {artist.get_label(): artist for artist in figure.axes[0].collections
                      if artist.get_label() in {"GT floor", "Predicted floor"}}
            self.assertEqual(set(floors), {"GT floor", "Predicted floor"})
            self.assertLess(figure.axes[0].get_zlim3d()[0], -1.90)
            floor_lines = [{line.get_label(): line for line in view.lines
                            if line.get_label() in floors} for view in figure.axes[1:3]]
            for lines in floor_lines:
                np.testing.assert_allclose(lines["GT floor"].get_ydata(), [-1.90, -1.90])
                np.testing.assert_allclose(lines["Predicted floor"].get_ydata(), [-0.71, -0.71])
                self.assertEqual(lines["GT floor"].get_color(), GT_COLOR)
                self.assertEqual(lines["Predicted floor"].get_color(), PREDICTION_COLOR)

            limits = figure.axes[0].get_w_lims()
            animation._func(1)
            self.assertIn("height    N/A m", gt_caption.get_text())
            self.assertIn("vx +0.900", gt_caption.get_text())
            self.assertFalse(floors["GT floor"].get_visible())
            self.assertTrue(floors["Predicted floor"].get_visible())
            for lines in floor_lines:
                self.assertFalse(lines["GT floor"].get_visible())
                np.testing.assert_allclose(lines["Predicted floor"].get_ydata(), [-0.76, -0.76])

            animation._func(2)
            self.assertIn("height  1.350 m", gt_caption.get_text())
            self.assertEqual(gt_caption.get_text().count("N/A"), 3)
            self.assertIn("height  1.300 m", pred_caption.get_text())
            self.assertTrue(floors["GT floor"].get_visible())
            for lines in floor_lines:
                self.assertTrue(lines["GT floor"].get_visible())
                np.testing.assert_allclose(lines["GT floor"].get_ydata(), [-0.90, -0.90])
            self.assertEqual(figure.axes[0].get_w_lims(), limits)
            figure.canvas.draw()
            with Image.open(output) as image:
                self.assertEqual(image.n_frames, 3)

    def test_missing_trunk_gt_is_not_displayed_as_zero_or_used_for_bounds(self):
        target = np.array([[[0, 0, 0], [0, 0, 0.35]]])
        motion = np.array([[1.25, 0.8, -0.04, 0.1]])
        figures = []
        for gt_args in ({}, {"target_trunk_motion": np.full((1, 4), 1e10),
                            "trunk_motion_valid": np.zeros((1, 4), dtype=bool)}):
            figure, _ = visualize_sequence(
                target, target, ["Pelvis", "Trunk"], show=False, up_axis="y",
                prediction_trunk_motion=motion, **gt_args,
            )
            figures.append(figure)
            caption = next(text for text in figure.texts if text.get_text().startswith("TRUNK GT"))
            self.assertEqual(caption.get_text().count("N/A"), 4)
            self.assertNotIn("GT floor", [artist.get_label() for artist in figure.axes[0].collections])
            # Y-up changes the view only: the physical floor remains normal to Z.
            for view in (figure.axes[1], figure.axes[3]):
                line = next(line for line in view.lines if line.get_label() == "Predicted floor")
                np.testing.assert_allclose(line.get_xdata(), [-0.9, -0.9])
            figure.canvas.draw()
        self.assertEqual(figures[0].axes[0].get_w_lims(), figures[1].axes[0].get_w_lims())

    def test_validation_rejects_wrong_shape_nonfinite_and_bad_times(self):
        invalid = self.prediction.copy()
        invalid[0, 0, 0] = np.nan
        cases = [
            (self.target[0], self.prediction[0], self.names, {}),
            (self.target, self.prediction[:, :2], self.names, {}),
            (self.target, invalid, self.names, {}),
            (self.target, self.prediction, self.names[:-1], {}),
            (self.target, self.prediction, self.names, {"times": np.array([1.0, 1.0])}),
            (self.target, self.prediction, self.names, {"sample_rate_hz": 0}),
            (self.target, self.prediction, self.names, {"up_axis": "x"}),
        ]
        for target, prediction, names, kwargs in cases:
            with self.subTest(kwargs=kwargs, shape=target.shape):
                with self.assertRaises(ValueError):
                    visualize_sequence(target, prediction, names, show=False, **kwargs)

    def test_missing_display_is_reported(self):
        with patch("posture_estimator.visualization.sys.platform", "linux"):
            with patch.dict("os.environ", {}, clear=True):
                with self.assertRaisesRegex(RuntimeError, "needs a display"):
                    visualize_sequence(self.target, self.prediction, self.names, show=True)

    def test_single_unknown_segment_is_still_visible(self):
        figure, _ = visualize_sequence(
            np.zeros((1, 1, 3)), np.ones((1, 1, 3)) * 0.01, ["Custom"], show=False,
        )
        figure.canvas.draw()
        self.assertEqual(len(figure.axes[0].lines), 2)

    def test_displayed_error_excludes_pelvis_and_handles_root_only(self):
        target = np.zeros((1, 2, 3))
        prediction = np.array([[[1.0, 0, 0], [0.03, 0.04, 0]]])
        figure, _ = visualize_sequence(target, prediction, ["Pelvis", "LThigh"], show=False)
        self.assertIn("Mean origin error 50.0 mm", figure._suptitle.get_text())
        figure, _ = visualize_sequence(target[:, :1], prediction[:, :1], ["Pelvis"], show=False)
        self.assertIn("Mean origin error 0.0 mm", figure._suptitle.get_text())


if __name__ == "__main__":
    unittest.main()
