import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[3] / 'scripts' / 'analyze_skeleton.sh'


class LauncherTests(unittest.TestCase):
    def test_help_does_not_need_ros(self):
        environment = dict(os.environ)
        environment.pop('ROS_DISTRO', None)
        result = subprocess.run(['bash', str(SCRIPT), '--help'], env=environment,
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0)
        self.assertIn('analyzer.yaml', result.stdout)

    def test_missing_underlay_has_clear_error(self):
        environment = dict(os.environ)
        environment.pop('ROS_DISTRO', None)
        result = subprocess.run(['bash', str(SCRIPT)], env=environment,
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn('setup.bash', result.stderr)

    def test_passes_source_config_and_workspace_output_from_other_cwd(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / 'workspace with spaces'
            (root / 'scripts').mkdir(parents=True)
            (root / 'install').mkdir()
            (root / 'bin').mkdir()
            (root / 'install' / 'setup.bash').write_text('# mock overlay\n', encoding='utf-8')
            script = root / 'scripts' / SCRIPT.name
            shutil.copy2(SCRIPT, script)
            ros2 = root / 'bin' / 'ros2'
            ros2.write_text(
                '#!/usr/bin/env bash\n'
                'if [[ "$1" == "pkg" ]]; then exit 0; fi\n'
                'printf "<%s>\\n" "$@"\n', encoding='utf-8',
            )
            ros2.chmod(0o755)
            environment = dict(os.environ)
            environment['PATH'] = f'{root / "bin"}:{environment["PATH"]}'
            environment['ROS_DISTRO'] = 'test'
            result = subprocess.run(['bash', str(script)], cwd=Path(directory).parent,
                                    env=environment, capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines(), [
                '<run>', '<skeleton_analyzer>', '<analyze>', '<--config>',
                f'<{root}/src/skeleton_analyzer/config/analyzer.yaml>', '<--output-dir>',
                f'<{root}/logs/skeleton_analyzer>',
            ])


if __name__ == '__main__':
    unittest.main()
