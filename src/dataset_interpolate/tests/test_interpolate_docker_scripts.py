"""Check actual Docker argv without a local Docker daemon or NVIDIA device."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


SCRIPTS = Path(__file__).resolve().parents[3] / 'scripts' / 'dataset_interpolate'
pytestmark = pytest.mark.skipif(not SCRIPTS.is_dir(), reason='Workspace launchers are outside the package-only build context')


@pytest.fixture
def launcher(tmp_path):
    ws = tmp_path / 'space in workspace'
    scripts = ws / 'scripts' / 'dataset_interpolate'
    scripts.mkdir(parents=True)
    for name in ('docker.sh', 'docker_build.sh'):
        script = SCRIPTS / name
        if script.exists():
            shutil.copy2(script, scripts / name)
    (ws / 'src' / 'dataset_interpolate').mkdir(parents=True)
    (ws / 'src' / 'dataset_interpolate' / 'Dockerfile').touch()
    cwd = tmp_path / 'separate invocation directory'
    cwd.mkdir()
    fakebin = tmp_path / 'bin'
    fakebin.mkdir()
    docker = fakebin / 'docker'
    docker.write_text(f'#!{sys.executable}\n'
                      'import json, os, sys\n'
                      'with open(os.environ["DOCKER_TEST_LOG"], "a") as out:\n'
                      '    print(json.dumps(sys.argv[1:]), file=out)\n'
                      'if sys.argv[1:3] == ["container", "inspect"]:\n'
                      '    sys.exit(0 if os.environ["CONTAINER_EXISTS"] == "yes" else 1)\n')
    docker.chmod(0o755)
    log = tmp_path / 'docker-calls.jsonl'

    def run(*args, build=False, exists=False):
        script = scripts / ('docker_build.sh' if build else 'docker.sh')
        assert script.is_file() and os.access(script, os.X_OK), f'Missing executable {script.name}'
        log.unlink(missing_ok=True)
        env = dict(os.environ, PATH=f'{fakebin}{os.pathsep}{os.environ["PATH"]}',
                   DOCKER_TEST_LOG=str(log), CONTAINER_EXISTS='yes' if exists else 'no')
        result = subprocess.run([str(script), *map(str,args)], stdin=subprocess.DEVNULL,
                                cwd=cwd, env=env, capture_output=True, text=True)
        return result, [json.loads(row) for row in log.read_text().splitlines()] if log.exists() else []

    return ws, cwd, run


def option(argv, flag):
    return argv[argv.index(flag) + 1]


@pytest.mark.parametrize('cpu,tag', [(False, None), (True, None), (True, 'custom/pipeline:debug')])
def test_build_targets_context_and_tag(launcher, cpu, tag):
    ws, _, run = launcher
    args = (['--image', tag] if tag else []) + (['--cpu'] if cpu else [])
    result, calls = run(*args, build=True)
    assert result.returncode == 0, result.stderr
    [cmd] = calls
    package = ws / 'src' / 'dataset_interpolate'
    assert cmd[0] == 'build' and cmd[-1] == str(package)
    assert option(cmd, '--file') == str(package / 'Dockerfile')
    assert option(cmd, '--target') == ('cpu' if cpu else 'cuda')
    assert option(cmd, '--tag') == (tag or ('dataset-interpolate:cpu' if cpu else 'dataset-interpolate:latest'))
    if cpu:
        assert '--platform' not in cmd
    else:
        assert option(cmd, '--platform') == 'linux/amd64'


def test_default_run_paths_user_gpu_and_shell(launcher):
    ws, _, run = launcher
    (ws / 'dataset').mkdir()
    result, calls = run()
    assert result.returncode == 0, result.stderr
    assert calls[0] == ['container', 'inspect', 'dataset-interpolate']
    cmd = calls[1]
    assert cmd[0] == 'run' and '--rm' in cmd and '-t' not in cmd and '--privileged' not in cmd
    assert option(cmd, '--user') == f'{os.getuid()}:{os.getgid()}'
    assert option(cmd, '--workdir') == '/opt/dataset_interpolate'
    assert option(cmd, '--name') == 'dataset-interpolate'
    assert option(cmd, '--gpus') == 'device=0'
    assert 'MPLBACKEND=Agg' in cmd and cmd.count('--mount') == 2
    assert f'type=bind,src={ws}/dataset,dst=/dataset,readonly' in cmd
    assert f'type=bind,src={ws}/output/dataset_interpolate,dst=/output' in cmd
    assert (ws/'output'/'dataset_interpolate').is_dir()
    assert cmd[-2:] == ['dataset-interpolate:latest','bash']


def test_relative_mounts_command_boundaries_and_overrides(launcher):
    _, cwd, run = launcher
    data = cwd / 'data set'
    data.mkdir()
    out = cwd / 'data set results'  # Common path prefixes are safe if the directories are siblings.
    command = ['python', '-c', 'print("one argument")', '--gpu']
    result, calls = run('--dataset', data.name, '--output', out.name, '--name', 'one',
                        '--image', 'custom:v1', '--gpu', 'all', '--', *command)
    assert result.returncode == 0, result.stderr
    cmd = calls[-1]
    assert option(cmd, '--name') == 'one' and option(cmd, '--gpus') == 'all'
    assert f'type=bind,src={data},dst=/dataset,readonly' in cmd
    assert f'type=bind,src={out},dst=/output' in cmd
    assert cmd[-(len(command)+1):] == ['custom:v1', *command]
    (out/'already-here').write_text('keep')
    for extra, tag in [([], 'dataset-interpolate:cpu'), (['--image','custom:cpu'], 'custom:cpu')]:
        result, calls = run('--dataset', data, '--output', out, *extra, '--cpu', *command)
        assert result.returncode == 0, result.stderr
        assert '--gpus' not in calls[-1] and 'NVIDIA_VISIBLE_DEVICES=void' in calls[-1]
        assert calls[-1][-(len(command)+1):] == [tag, *command]
        assert (out/'already-here').read_text() == 'keep'


def test_overlaps_symlinks_and_name_conflict(launcher):
    ws, cwd, run = launcher
    dataset = ws/'dataset'
    dataset.mkdir()
    alias = cwd/'looks separate'
    alias.symlink_to(dataset, target_is_directory=True)
    for target in [dataset, ws, dataset/'new'/'output', alias/'new'/'output']:
        result, calls = run('--output', target)
        assert result.returncode != 0 and not calls
    assert not (dataset/'new').exists()
    result, calls = run('--name','running', exists=True)
    assert result.returncode != 0 and 'already exists' in result.stderr
    assert calls == [['container', 'inspect', 'running']]
    assert not (ws/'output').exists()


def test_invalid_options_leave_host_unchanged(launcher):
    ws, cwd, run = launcher
    result, calls = run()  # The dataset default is an input, never created by the launcher.
    assert result.returncode != 0 and not calls and not (ws/'dataset').exists()
    (ws/'dataset').mkdir()
    (cwd/'file').touch()
    for args in [('--dataset',), ('--output','--cpu'), ('--datsaet','/tmp'), ('--output',cwd/'file'),
                 ('--output','comma,field'), ('--cpu','--gpu','1'), ('--gpu','0,1'), ('--name','bad name')]:
        result, calls = run(*args)
        assert result.returncode != 0 and not calls, args
    for args in [('--image','--cpu'), ('--cpi',)]:
        result, calls = run(*args, build=True)
        assert result.returncode != 0 and not calls, args
    assert not (ws/'output').exists()
