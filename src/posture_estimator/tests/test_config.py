"""Config parsing checks runnable with only Python's standard library."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from posture_estimator.config import config_parser, load_config


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name).resolve() / "configs with spaces"
        self.directory.mkdir()

    def write(self, value, name="settings.json"):
        path = self.directory / name
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def test_paths_are_relative_to_config_directory_not_working_directory(self):
        path = self.write({
            "train_dir": ["../data/training trial", "/dataset/other"],
            "val_dir": ["../data/validation"],
            "output": "../runs/experiment", "resume": "../runs/experiment/last.pt",
        })
        settings = load_config(path, "train")
        self.assertEqual(settings.train_dir,
                         [self.directory.parent / "data/training trial", Path("/dataset/other")])
        self.assertEqual(settings.val_dir, [self.directory.parent / "data/validation"])
        self.assertEqual(settings.output, self.directory.parent / "runs/experiment")
        self.assertEqual(settings.resume, settings.output / "last.pt")

    def test_test_config_paths_booleans_and_viewer_settings(self):
        path = self.write({
            "test_dir": ["~/posture_test"], "checkpoint": "../runs/best.pt",
            "save_predictions": True, "visualize": False, "up_axis": "y",
            "visualization_output": "../runs/overlay.gif", "visualize_max_frames": 250,
        })
        settings = load_config(path, "test")
        self.assertEqual(settings.test_dir, [Path("~/posture_test").expanduser().resolve()])
        self.assertEqual(settings.checkpoint, self.directory.parent / "runs/best.pt")
        self.assertEqual(settings.visualization_output, self.directory.parent / "runs/overlay.gif")
        self.assertTrue(settings.save_predictions)
        self.assertFalse(settings.visualize)
        self.assertEqual(settings.up_axis, "y")

    def test_optional_settings_and_null_paths(self):
        train = load_config(self.write({"train_dir": ["train"], "val_dir": None}), "train")
        self.assertEqual(train.val_dir, [])
        self.assertIsNone(train.resume)
        self.assertEqual(train.epochs, 100)
        self.assertTrue(train.rotation_randomize)
        self.assertEqual(train.rotation_max_degrees, 20.0)
        test = load_config(self.write({"test_dir": ["test"], "checkpoint": "best.pt"}), "test")
        self.assertIsNone(test.visualization_output)
        self.assertFalse(test.visualize)
        self.assertEqual(test.visualize_max_sequences, 5)
        self.assertTrue(test.visualize_orientation)
        self.assertEqual(test.orientation_arrow_length_m, 0.06)
        self.assertFalse(test.rotation_randomize)
        self.assertEqual(test.rotation_max_degrees, 20.0)
        self.assertEqual(test.seed, 42)

    def test_rotation_options_apply_in_both_modes(self):
        for mode, required in (("train", {"train_dir": ["a"]}),
                               ("test", {"test_dir": ["a"], "checkpoint": "best.pt"})):
            for enabled, angle in ((True, 0), (False, 12.5), (True, 180)):
                with self.subTest(mode=mode, enabled=enabled, angle=angle):
                    settings = load_config(self.write({**required, "rotation_randomize": enabled,
                                                      "rotation_max_degrees": angle, "seed": 17}), mode)
                    self.assertEqual(settings.rotation_randomize, enabled)
                    self.assertEqual(settings.rotation_max_degrees, angle)
                    self.assertEqual(settings.seed, 17)
            for key, value in (("rotation_randomize", "true"), ("rotation_randomize", 1),
                               ("rotation_max_degrees", -1), ("rotation_max_degrees", 181),
                               ("rotation_max_degrees", float("nan")),
                               ("rotation_max_degrees", float("inf")),
                               ("rotation_max_degrees", True), ("rotation_max_degrees", "20"),
                               ("seed", -1)):
                with self.subTest(mode=mode, key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    load_config(self.write({**required, key: value}), mode)

    def test_unknown_missing_duplicate_keys_and_malformed_json_fail(self):
        for value, mode, message in (
            ({"train_dir": ["train"], "batch_szie": 2}, "train", "Unknown train config keys: batch_szie"),
            ({}, "train", "Missing train config keys: train_dir"),
            ({"test_dir": ["test"]}, "test", "Missing test config keys: checkpoint"),
            ([], "train", "JSON object"),
        ):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, message):
                load_config(self.write(value), mode)
        for content in ('{"train_dir": ["a"], "train_dir": ["b"]}', '{"train_dir": [}'):
            path = self.directory / "broken.json"
            path.write_text(content, encoding="utf-8")
            with self.subTest(content=content), self.assertRaisesRegex(ValueError, str(path)):
                load_config(path, "train")

    def test_noise_settings_apply_in_train_and_test(self):
        for mode, required in (("train", {"train_dir": ["a"]}),
                               ("test", {"test_dir": ["a"], "checkpoint": "best.pt"})):
            defaults = load_config(self.write(required), mode)
            self.assertFalse(defaults.mocap_noise)
            self.assertFalse(defaults.imu_noise)
            values = {"mocap_noise": True, "imu_noise": True, "mocap_noise_std_mm": 0.5,
                      "imu_lin_noise_std_mps2": 0, "imu_rot_noise_std_degrees": 0.05}
            settings = load_config(self.write({**required, **values}), mode)
            for key, value in values.items():
                self.assertEqual(getattr(settings, key), value)
            for key in ("mocap_noise", "imu_noise"):
                with self.assertRaisesRegex(ValueError, key):
                    load_config(self.write({**required, key: "false"}), mode)
            for key in ("mocap_noise_std_mm", "imu_lin_noise_std_mps2", "imu_rot_noise_std_degrees"):
                for value in (-1, float("nan"), float("inf"), True, "0.1"):
                    with self.subTest(mode=mode, key=key, value=value), self.assertRaisesRegex(ValueError, key):
                        load_config(self.write({**required, key: value}), mode)

    def test_bad_train_types_and_ranges_fail_early(self):
        for key, value in (
            ("train_dir", "a"), ("train_dir", []), ("val_dir", "a"), ("output", None),
            ("resume", ""), ("batch_size", True), ("epochs", 0), ("num_workers", -1),
            ("hidden_size", 4.5), ("seed", -1), ("learning_rate", 0),
            ("velocity_weight", float("nan")), ("weight_decay", float("inf")),
            ("orientation_weight", -1), ("orientation_weight", True),
            ("dropout", 1), ("grad_clip", "1"), ("device", "cuda:-1"),
        ):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                load_config(self.write({"train_dir": ["a"], key: value}), "train")

    def test_bad_test_types_and_viewer_options_fail_early(self):
        for key, value in (
            ("test_dir", []), ("checkpoint", ""), ("visualize", "false"),
            ("save_predictions", 1), ("visualize_max_frames", 0),
            ("visualize_max_sequences", 0), ("visualize_max_sequences", 1.5),
            ("visualize_max_sequences", True),
            ("visualize_orientation", 1), ("orientation_arrow_length_m", 0),
            ("orientation_arrow_length_m", float("inf")),
            ("up_axis", "x"), ("visualization_output", "overlay.pdf"),
        ):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                load_config(self.write({"test_dir": ["a"], "checkpoint": "best.pt", key: value}), "test")

    def test_missing_file_reports_config_path(self):
        missing = self.directory / "missing.json"
        with self.assertRaisesRegex(ValueError, str(missing)):
            load_config(missing, "train")

    def test_multihead_loss_and_training_only_energy_noise_options(self):
        config = load_config(self.write({"train_dir": ["a"]}), "train")
        self.assertEqual((config.pose_weight, config.balance_weight, config.energy_weight), (1.0, 0.01, 0.1))
        self.assertEqual(config.orientation_weight, 0.01)
        self.assertTrue(config.energy_noise)
        self.assertEqual(config.energy_noise_std, 10)
        for key, value in (("pose_weight", 0), ("balance_weight", -1), ("energy_weight", float("nan")),
                           ("energy_noise_std", -1), ("energy_noise", "true")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                load_config(self.write({"train_dir": ["a"], key: value}), "train")
        with self.assertRaisesRegex(ValueError, "Unknown test config"):
            load_config(self.write({"test_dir": ["a"], "checkpoint": "best.pt", "energy_noise": True}), "test")

    def test_cli_defaults_custom_config_and_removed_overrides(self):
        for mode in ("train", "test"):
            parser = config_parser(mode, "Test CLI")
            self.assertEqual(parser.parse_args([]).config, Path("config") / f"{mode}.json")
            custom = self.directory / "custom.json"
            self.assertEqual(parser.parse_args(["--config", str(custom)]).config, custom)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                parser.parse_args(["--batch-size", "2"])
            self.assertEqual(error.exception.code, 2)

    def test_shipped_configs_are_valid_and_checkpoint_matches_training(self):
        root = Path(__file__).resolve().parents[1]
        train = load_config(root / "config/train.json", "train")
        test = load_config(root / "config/test.json", "test")
        self.assertEqual(train.output, root / "runs/baseline")
        self.assertEqual(test.checkpoint, train.output / "best.pt")
        self.assertEqual(test.output, root / "runs/test_trial")
        self.assertIsNone(train.resume)
        self.assertTrue(train.rotation_randomize)
        self.assertFalse(test.rotation_randomize)
        self.assertTrue(train.mocap_noise)
        self.assertTrue(train.imu_noise)
        self.assertFalse(test.mocap_noise)
        self.assertFalse(test.imu_noise)


if __name__ == "__main__":
    unittest.main()
