"""Tests for the workspace-level build and launch wrapper scripts."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
BUILD_SCRIPT = WORKSPACE_ROOT / "scripts" / "build.sh"
START_SCRIPT = WORKSPACE_ROOT / "scripts" / "start_skeleton_visualizer.sh"


class ScriptTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.temp_root = Path(self.temporary_directory.name)
        self.workspace = self.temp_root / "workspace with spaces"
        self.bin_directory = self.temp_root / "fake bin"
        self.outside_directory = self.temp_root / "outside workspace"

        (self.workspace / "scripts").mkdir(parents=True)
        package_root = self.workspace / "src" / "skeleton_visualizer"
        package_root.mkdir(parents=True)
        (package_root / "package.xml").write_text("<package/>\n", encoding="utf-8")
        self.bin_directory.mkdir()
        self.outside_directory.mkdir()

        shutil.copy2(BUILD_SCRIPT, self.workspace / "scripts" / "build.sh")
        shutil.copy2(
            START_SCRIPT,
            self.workspace / "scripts" / "start_skeleton_visualizer.sh",
        )

        self.capture_file = self.temp_root / "command capture.txt"
        self.environment = os.environ.copy()
        self.environment["PATH"] = (
            f"{self.bin_directory}{os.pathsep}/usr/bin{os.pathsep}/bin"
        )
        self.environment["CAPTURE_FILE"] = str(self.capture_file)

    def make_overlay(self) -> None:
        install_directory = self.workspace / "install"
        install_directory.mkdir()
        (install_directory / "setup.bash").write_text(
            "if [[ -n \"${COLCON_TRACE}\" ]]; then :; fi\n"
            "export SKELETON_TEST_OVERLAY_SOURCED=1\n",
            encoding="utf-8",
        )

    def make_command(self, name: str) -> Path:
        command_path = self.bin_directory / name
        command_path.write_text(
            "#!/usr/bin/env bash\n"
            "{\n"
            "  printf 'cwd=%s\\n' \"$PWD\"\n"
            "  printf 'overlay=%s\\n' \"${SKELETON_TEST_OVERLAY_SOURCED:-}\"\n"
            "  for argument in \"$@\"; do\n"
            "    printf 'arg=%s\\n' \"$argument\"\n"
            "  done\n"
            "} > \"$CAPTURE_FILE\"\n",
            encoding="utf-8",
        )
        command_path.chmod(0o755)
        return command_path

    def run_script(
        self,
        script_name: str,
        *arguments: str,
        ros_distro: str | None = "humble",
    ) -> subprocess.CompletedProcess[str]:
        environment = self.environment.copy()
        if ros_distro is None:
            environment.pop("ROS_DISTRO", None)
        else:
            environment["ROS_DISTRO"] = ros_distro

        return subprocess.run(
            ["/bin/bash", str(self.workspace / "scripts" / script_name), *arguments],
            cwd=self.outside_directory,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )

    def capture_lines(self) -> list[str]:
        return self.capture_file.read_text(encoding="utf-8").splitlines()

    def test_repository_scripts_have_valid_bash_syntax_and_are_executable(self) -> None:
        for script in (BUILD_SCRIPT, START_SCRIPT):
            with self.subTest(script=script.name):
                self.assertTrue(os.access(script, os.X_OK))
                result = subprocess.run(
                    ["/bin/bash", "-n", str(script)],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_build_requires_sourced_ros_environment(self) -> None:
        self.make_command("colcon")

        result = self.run_script("build.sh", ros_distro=None)

        self.assertEqual(result.returncode, 2)
        self.assertIn("ROS_DISTRO is not set", result.stderr)
        self.assertFalse(self.capture_file.exists())

    def test_build_requires_colcon(self) -> None:
        dirname = shutil.which("dirname")
        self.assertIsNotNone(dirname)
        (self.bin_directory / "dirname").symlink_to(dirname)
        self.environment["PATH"] = str(self.bin_directory)

        result = self.run_script("build.sh")

        self.assertEqual(result.returncode, 2)
        self.assertIn("colcon was not found", result.stderr)

    def test_build_invokes_colcon_from_resolved_workspace(self) -> None:
        self.make_command("colcon")

        result = self.run_script("build.sh")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.capture_lines(),
            [
                f"cwd={self.workspace.resolve()}",
                "overlay=",
                "arg=build",
                "arg=--symlink-install",
                "arg=--packages-select",
                "arg=skeleton_visualizer",
            ],
        )

    def test_start_fails_before_ros2_when_overlay_is_missing(self) -> None:
        self.make_command("ros2")

        result = self.run_script("start_skeleton_visualizer.sh")

        self.assertEqual(result.returncode, 2)
        self.assertIn("install/setup.bash is missing", result.stderr)
        self.assertIn("scripts/build.sh first", result.stderr)
        self.assertFalse(self.capture_file.exists())

    def test_start_defaults_and_sources_overlay_from_any_working_directory(self) -> None:
        self.make_overlay()
        self.make_command("ros2")

        result = self.run_script("start_skeleton_visualizer.sh")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.capture_lines(),
            [
                f"cwd={self.workspace.resolve()}",
                "overlay=1",
                "arg=launch",
                "arg=skeleton_visualizer",
                "arg=skeleton_visualizer.launch.py",
                "arg=graph_config_file:=config/profiles/body0_dynamic.yaml",
                "arg=runtime_config_file:=config/runtime/live.yaml",
                "arg=rviz:=true",
                f"arg=topic_log_output:={self.workspace.resolve() / 'logs' / 'topic_log.png'}",
            ],
        )

    def test_start_preserves_explicit_paths_with_spaces(self) -> None:
        self.make_overlay()
        self.make_command("ros2")
        input_directory = self.outside_directory / "inputs with spaces"
        input_directory.mkdir()
        graph_config = input_directory / "custom graph.yaml"
        runtime_config = input_directory / "custom runtime.yaml"
        bag_path = input_directory / "trial bag"
        graph_config.write_text("schema_version: 1\n", encoding="utf-8")
        runtime_config.write_text("schema_version: 1\n", encoding="utf-8")
        bag_path.mkdir()

        result = self.run_script(
            "start_skeleton_visualizer.sh",
            "--runtime",
            "bag",
            "--profile",
            "body0_static",
            "--rviz",
            "false",
            "--graph-config",
            str(graph_config.relative_to(self.outside_directory)),
            "--runtime-config",
            str(runtime_config.relative_to(self.outside_directory)),
            "--bag",
            str(bag_path.relative_to(self.outside_directory)),
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            self.capture_lines(),
            [
                f"cwd={self.workspace.resolve()}",
                "overlay=1",
                "arg=launch",
                "arg=skeleton_visualizer",
                "arg=skeleton_visualizer.launch.py",
                f"arg=graph_config_file:={graph_config.resolve()}",
                f"arg=runtime_config_file:={runtime_config.resolve()}",
                "arg=rviz:=false",
                f"arg=topic_log_output:={self.workspace.resolve() / 'logs' / 'topic_log.png'}",
                f"arg=bag_path:={bag_path.resolve()}",
            ],
        )

    def test_start_rejects_invalid_arguments(self) -> None:
        self.make_overlay()
        self.make_command("ros2")
        bag_path = self.outside_directory / "bag"
        bag_path.mkdir()
        cases = (
            ("--runtime", "replay"),
            ("--profile", "unknown"),
            ("--rviz", "yes"),
            ("--runtime",),
            ("--bag",),
            ("--bag", str(bag_path)),
            ("--unknown",),
        )

        for arguments in cases:
            with self.subTest(arguments=arguments):
                self.capture_file.unlink(missing_ok=True)
                result = self.run_script("start_skeleton_visualizer.sh", *arguments)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(self.capture_file.exists())

    def test_start_requires_ros2_after_sourcing_overlay(self) -> None:
        self.make_overlay()

        result = self.run_script("start_skeleton_visualizer.sh")

        self.assertEqual(result.returncode, 2)
        self.assertIn("ros2 was not found", result.stderr)


if __name__ == "__main__":
    unittest.main()
