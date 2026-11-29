"""Exercise launcher arguments with a fake Docker executable, without a daemon."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


WORKSPACE = next(
    (parent for parent in Path(__file__).resolve().parents
     if (parent / "scripts" / "posture_estimator" / "docker.sh").is_file()),
    None,
)
pytestmark = pytest.mark.skipif(
    WORKSPACE is None,
    reason="Workspace-level Docker scripts are not included in the installed Python package",
)


@pytest.fixture
def launcher(tmp_path):
    workspace = tmp_path / "workspace with spaces"
    scripts = workspace / "scripts" / "posture_estimator"
    scripts.mkdir(parents=True)
    (workspace / "src" / "posture_estimator").mkdir(parents=True)
    (workspace / "Dockerfile").touch()
    for name in ("docker.sh", "docker_build.sh"):
        shutil.copy2(WORKSPACE / "scripts" / "posture_estimator" / name, scripts / name)
    dataset = tmp_path / "dataset with spaces"
    dataset.mkdir()
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    log = tmp_path / "docker_calls.jsonl"
    docker = fakebin / "docker"
    docker.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['FAKE_DOCKER_LOG'], 'a') as handle:\n"
        "    handle.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1:3] == ['container', 'inspect']:\n"
        "    sys.exit(0 if os.environ.get('FAKE_DOCKER_EXISTS') else 1)\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    env = dict(os.environ, PATH=f"{fakebin}{os.pathsep}{os.environ['PATH']}",
               FAKE_DOCKER_LOG=str(log))
    env.pop("FAKE_DOCKER_EXISTS", None)

    def invoke(script, arguments, *, existing=False):
        log.unlink(missing_ok=True)
        run_env = dict(env)
        if existing:
            run_env["FAKE_DOCKER_EXISTS"] = "1"
        result = subprocess.run(
            ["bash", str(scripts / script), *arguments], cwd=tmp_path,
            env=run_env, capture_output=True, text=True, check=False,
        )
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return result, calls

    return workspace, dataset, invoke


def test_build_resolves_workspace_and_custom_image(launcher):
    workspace, _, invoke = launcher
    result, calls = invoke("docker_build.sh", ["--image", "test/posture:cuda"])
    assert result.returncode == 0, result.stderr
    assert calls == [["build", "--platform", "linux/amd64", "--file",
                      str(workspace / "Dockerfile"), "--tag", "test/posture:cuda", str(workspace)]]


def test_gpu_mounts_ownership_and_command_arguments(launcher):
    workspace, dataset, invoke = launcher
    command = ["python", "-c", 'print("arguments with spaces")']
    result, calls = invoke("docker.sh", ["--dataset", str(dataset), "--gpu", "0", "--", *command])
    assert result.returncode == 0, result.stderr
    run = calls[-1]
    assert run[0] == "run" and "--rm" in run and "--privileged" not in run
    assert run[run.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    assert run[run.index("--gpus") + 1] == "device=0"
    assert f"type=bind,src={dataset},dst=/dataset,readonly" in run
    assert f"type=bind,src={workspace / 'src/posture_estimator'},dst=/posture_estimator" in run
    assert run[-4:] == ["posture-estimator:latest", *command]


def test_cpu_mode_starts_default_shell(launcher):
    _, dataset, invoke = launcher
    result, calls = invoke("docker.sh", ["--dataset", str(dataset), "--cpu", "--name", "cpu-test"])
    assert result.returncode == 0, result.stderr
    assert "--gpus" not in calls[-1]
    assert calls[-1][calls[-1].index("--name") + 1] == "cpu-test"
    assert calls[-1][-2:] == ["posture-estimator:latest", "bash"]


def test_existing_container_is_never_deleted_or_replaced(launcher):
    _, dataset, invoke = launcher
    result, calls = invoke("docker.sh", ["--dataset", str(dataset)], existing=True)
    assert result.returncode == 1
    assert "already exists" in result.stderr
    assert calls == [["container", "inspect", "posture-estimator"]]


def test_invalid_paths_and_missing_values_do_not_call_docker(launcher):
    workspace, _, invoke = launcher
    for script, arguments in (
        ("docker.sh", ["--dataset", str(workspace / "missing")]),
        ("docker.sh", ["--dataset"]),
        ("docker_build.sh", ["--image", "--help"]),
    ):
        result, calls = invoke(script, arguments)
        assert result.returncode != 0
        assert not calls
