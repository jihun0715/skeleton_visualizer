"""Config parsing checks runnable with only Python's standard library."""

import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from dataset_interpolate.config import default_config, check_resume_overrides, config_parser, load_cli_config, load_config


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

    def test_pose_and_trunk_weights(self):
        config = load_config(self.write({"train_dir": ["a"]}), "train")
        self.assertEqual((config.pose_weight, config.orientation_weight, config.trunk_weight), (1.0, .01, .01))
        for key, value in (("pose_weight", 0), ("trunk_weight", -1), ("orientation_weight", -1)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                load_config(self.write({"train_dir": ["a"], key: value}), "train")

    def test_cli_omitted_options_do_not_override_json_defaults(self):
        for mode in ("train", "test"):
            parser = config_parser(mode, "Test CLI")
            self.assertEqual(vars(parser.parse_args([])), {"config": default_config(mode)})
            custom = self.directory / "custom.json"
            self.assertEqual(parser.parse_args(["--config", str(custom)]).config, custom)

    def test_cli_overrides_only_selected_values_without_modifying_json(self):
        path = self.write({"train_dir": ["train"], "epochs": 100, "batch_size": 64,
                           "learning_rate": 0.001, "dropout": 0.4, "mocap_noise": True})
        original = path.read_bytes()
        parser = config_parser("train", "Test CLI")
        for spelling in ("--batch-size", "--batch_size"):
            settings = load_cli_config(parser.parse_args([
                "--config", str(path), "--epochs", "50", spelling, "32",
            ]), "train")
            self.assertEqual((settings.epochs, settings.batch_size), (50, 32))
            self.assertEqual(settings.learning_rate, .001)
            self.assertEqual(settings.dropout, .4)
            self.assertTrue(settings.mocap_noise)
            self.assertEqual(settings.num_workers, 4)
        self.assertEqual(path.read_bytes(), original)

    def test_default_config_and_epoch_override_match_user_command(self):
        directory = self.directory / "config"
        directory.mkdir()
        (directory / "train.json").write_text(json.dumps({"train_dir": ["../train"], "epochs": 100}))
        with contextlib.chdir(self.directory):
            settings = load_cli_config(config_parser("train", "Test CLI").parse_args([
                "--config", "config/train.json", "--epochs", "50", "--batch-size", "32",
            ]), "train")
        self.assertEqual(settings.epochs, 50)
        self.assertEqual(settings.batch_size, 32)
        self.assertEqual(settings.train_dir, [self.directory / "train"])

    def test_cli_booleans_support_explicit_values_flags_and_negative_flags(self):
        for mode, required in (("train", {"train_dir": ["train"]}),
                               ("test", {"test_dir": ["test"], "checkpoint": "best.pt"})):
            path = self.write({**required, "mocap_noise": True, "imu_noise": False,
                               "rotation_randomize": True})
            parser = config_parser(mode, "Test CLI")
            settings = load_cli_config(parser.parse_args([
                "--config", str(path), "--mocap-noise", "false", "--imu-noise", "--no-rotation-randomize",
            ]), mode)
            self.assertFalse(settings.mocap_noise)
            self.assertTrue(settings.imu_noise)
            self.assertFalse(settings.rotation_randomize)
            settings = load_cli_config(parser.parse_args([
                "--config", str(path), "--mocap-noise", "False", "--mocap-noise", "true",
                "--imu_noise", "false",
            ]), mode)
            self.assertTrue(settings.mocap_noise)
            self.assertFalse(settings.imu_noise)

    def test_cli_paths_use_cwd_and_untouched_json_paths_keep_config_directory(self):
        path = self.write({"train_dir": ["../from_json"], "val_dir": ["../validation"],
                           "output": "../original_run", "resume": "../original.pt"})
        overrides = {"output": "runs/cli", "val_dir": ["relative/validation", "/dataset/val"], "resume": None}
        with contextlib.chdir(self.directory.parent):
            settings = load_config(path, "train", overrides=overrides)
        self.assertEqual(settings.train_dir, [self.directory.parent / "from_json"])
        self.assertEqual(settings.val_dir, [self.directory.parent / "relative/validation", Path("/dataset/val")])
        self.assertEqual(settings.output, self.directory.parent / "runs/cli")
        self.assertIsNone(settings.resume)
        self.assertEqual(overrides["output"], "runs/cli")
        self.assertEqual(overrides["val_dir"], ["relative/validation", "/dataset/val"])

    def test_cli_lists_required_paths_and_nullable_paths(self):
        parser = config_parser("train", "Test CLI")
        path = self.write({"val_dir": ["val"], "resume": "last.pt"})
        settings = load_cli_config(parser.parse_args([
            "--config", str(path), "--train-dir", "/dataset/a", "/dataset/b with spaces",
            "--val-dir", "--resume", "null",
        ]), "train")
        self.assertEqual(settings.train_dir, [Path("/dataset/a"), Path("/dataset/b with spaces")])
        self.assertEqual(settings.val_dir, [])
        self.assertIsNone(settings.resume)
        path = self.write({"visualize": True, "visualization_output": "old.mp4"})
        settings = load_cli_config(config_parser("test", "Test CLI").parse_args([
            "--config", str(path), "--test-dir", "/dataset/test", "--checkpoint", "/weights/best.pt",
            "--visualization-output", "null", "--no-visualize", "--orientation-arrow-length-m", "0.04",
        ]), "test")
        self.assertEqual(settings.test_dir, [Path("/dataset/test")])
        self.assertEqual(settings.checkpoint, Path("/weights/best.pt"))
        self.assertIsNone(settings.visualization_output)
        self.assertFalse(settings.visualize)
        self.assertEqual(settings.orientation_arrow_length_m, .04)

    def test_cli_values_use_same_validation_as_json(self):
        path = self.write({"train_dir": ["train"]})
        parser = config_parser("train", "Test CLI")
        for option, value, message in (("--epochs", "0", "epochs"), ("--batch-size", "-1", "batch_size"),
                                       ("--learning-rate", "nan", "learning_rate"),
                                       ("--dropout", "1", "dropout"), ("--device", "bad", "device")):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, message):
                load_cli_config(parser.parse_args(["--config", str(path), option, value]), "train")
        for arguments in (["--epochs", "1.5"], ["--imu-noise", "0"], ["--batch-szie", "2"],
                          ["--batch", "2"], ["--train-dir"]):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as error:
                parser.parse_args(arguments)
            self.assertEqual(error.exception.code, 2)
        with self.assertRaisesRegex(ValueError, "Unknown train override keys"):
            load_config(path, "train", overrides={"epoch": 50})

    def test_evaluation_alias_and_test_share_config_and_cli_precedence(self):
        parser = argparse.ArgumentParser()
        config_parser("test", "Test CLI", parser.add_subparsers(dest="command", required=True))

        def settings(*arguments):
            cli = parser.parse_args(arguments)
            mode = vars(cli).pop("command")
            return load_cli_config(cli, mode)

        path = self.write({"checkpoint": "best.pt", "test_dir": ["val"], "tasks": ["pose"],
                           "patterns": ["leg"], "durations": [0.2], "split": "validation",
                           "samples": 3, "num_workers": 2, "hermite": True})
        for name in ("test", "evaluate"):
            with self.subTest(name=name):
                args = settings(name, "--config", str(path))
                self.assertEqual(args.tasks, ["pose"])
                self.assertEqual(args.test_dir, [self.directory / "val"])
                self.assertEqual((args.split, args.samples, args.num_workers), ("validation", 3, 2))
                args = settings(name, "other", "--config", str(path),
                                "--tasks", "interpolation", "--patterns", "foot", "--durations", "1", "2",
                                "--samples", "1", "--workers", "0", "--no-hermite")
                self.assertEqual(args.test_dir, [(Path.cwd() / "other").resolve()])
                self.assertEqual(args.tasks, ["interpolation"])
                self.assertEqual((args.patterns, args.durations), (["foot"], [1., 2.]))
                self.assertEqual((args.samples, args.num_workers, args.hermite), (1, 0, False))
        self.assertEqual(settings("test").tasks, ["pose", "interpolation"])
        self.assertEqual(settings("evaluate").tasks, ["interpolation"])
        with self.assertRaisesRegex(ValueError, "positional"):
            settings("evaluate", "a", "--test-dir", "b")

    def test_resume_accepts_run_options_and_rejects_silently_ignored_changes(self):
        path = self.write({"train_dir": ["train"], "resume": "last.pt", "learning_rate": .01})
        checkpoint = {"model_config": {"hidden_size": 128, "dropout": .1},
                      "train_config": {"learning_rate": .001, "seed": 42, "imu_noise": True}}
        parser = config_parser("train", "Test CLI")
        # JSON settings keep the existing checkpoint restoration behavior.
        check_resume_overrides(load_config(path, "train"), checkpoint)
        args = load_cli_config(parser.parse_args([
            "--config", str(path), "--epochs", "200", "--batch-size", "32", "--device", "cpu",
            "--hidden-size", "128", "--learning-rate", ".001",
        ]), "train")
        check_resume_overrides(args, checkpoint)
        for flag, value in (("--learning-rate", ".02"), ("--hidden-size", "256"), ("--imu-noise", "false")):
            args = load_cli_config(parser.parse_args(["--config", str(path), flag, value]), "train")
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, f"Cannot change {flag} while resuming"):
                check_resume_overrides(args, checkpoint)

    def test_shipped_configs_are_valid_and_checkpoint_matches_training(self):
        root = Path(__file__).resolve().parents[1]
        train = load_config(root / "config/train.json", "train")
        test = load_config(root / "config/test.json", "test")
        self.assertEqual(train.output, Path("/output/runs/pose_trunk"))
        self.assertEqual(test.checkpoint, train.output / "best.pt")
        self.assertEqual(test.output, Path("/output/runs/test"))
        self.assertEqual(test.tasks, ["pose", "interpolation"])
        self.assertEqual(test.patterns, ["foot", "leg", "mixed", "pelvis", "all"])
        self.assertEqual(test.durations, [.1, .5, 1, 2, 3])
        self.assertIsNone(train.resume)
        self.assertTrue(train.rotation_randomize)
        self.assertFalse(test.rotation_randomize)
        self.assertTrue(train.mocap_noise)
        self.assertTrue(train.imu_noise)
        self.assertFalse(test.mocap_noise)
        self.assertFalse(test.imu_noise)


if __name__ == "__main__":
    unittest.main()
