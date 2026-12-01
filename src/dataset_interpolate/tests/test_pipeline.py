"""Run the public commands on separate synthetic nine-IMU recordings, including ROS export."""
import json
from pathlib import Path

import numpy as np
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore

from dataset_interpolate.bagio import IMU_TYPE, POSE_TYPE, read_repaired_bag
from dataset_interpolate.cli import main
from dataset_interpolate.schema import FILLED, SEGMENTS, read_trial


def make_recording(directory, *, gaps, offset, imu_count=9):
    directory.parent.mkdir(parents=True, exist_ok=True)
    store = get_typestore(Stores.ROS2_HUMBLE)
    types = store.types
    quat = types["geometry_msgs/msg/Quaternion"](0., 0., 0., 1.)
    cov = np.zeros(9)
    vec = types["geometry_msgs/msg/Vector3"](1., 0., .2)
    zero = types["geometry_msgs/msg/Vector3"](0., 0., 0.)
    with Writer(directory, version=8) as writer:
        imu = [writer.add_connection(f"/ebimu/imu_{i}/data", IMU_TYPE, typestore=store)
               for i in range(imu_count)]
        mocap = {n:writer.add_connection(f"/Body0_dynamic_{n}/pose", POSE_TYPE, typestore=store)
                 for n in SEGMENTS}
        for i in range(78):
            ns = 1_700_000_000_000_000_000 + offset + i * 100_000_000
            sec, nano = divmod(ns - 3_000_000, 10**9)
            header = types["std_msgs/msg/Header"](types["builtin_interfaces/msg/Time"](sec, nano), "world")
            msg = types[IMU_TYPE](header, quat, cov, zero, cov, vec, cov)
            buf = store.serialize_cdr(msg, IMU_TYPE)
            for conn in imu:
                writer.write(conn, ns, buf)
            for j, name in enumerate(SEGMENTS):
                if gaps and ((name == "LFoot" and 15 < i < 45)
                             or (name == "RForearm" and 20 < i < 31)):
                    continue
                side = 150. if name[0]=="L" else -150. if name[0]=="R" else 0.
                position = types["geometry_msgs/msg/Point"](i*3.+j, side, j*40.+10*np.sin(i/3.+j))
                pose = types["geometry_msgs/msg/Pose"](position, quat)
                writer.write(mocap[name], ns, store.serialize_cdr(types[POSE_TYPE](header,pose), POSE_TYPE))


def test_convert_continues_after_bag_without_imu(tmp_path):
    raw, output = tmp_path / "raw", tmp_path / "continuous"
    make_recording(raw / "a_mocap_only", gaps=False, offset=0, imu_count=0)
    make_recording(raw / "b_eight_imus", gaps=False, offset=0, imu_count=8)
    make_recording(raw / "c_nine_imus", gaps=False, offset=0)

    assert main(["convert", str(raw), str(output)]) == 1
    report_path, = output.glob("conversion-failures-*.json")
    report = json.loads(report_path.read_text())
    assert report["converted"] == 2 and report["skipped"] == 1
    assert "No IMU messages" in report["failures"]["a_mocap_only"]
    assert not (output / "a_mocap_only").exists()
    for name in ("b_eight_imus", "c_nine_imus"):
        assert (output / name / "trial.npz").is_file()


def test_independent_cli_stages_and_outputs(tmp_path):
    raw, converted = tmp_path/"raw", tmp_path/"continuous"
    a, b = Path("athleteA/session1"), Path("athleteB/session2")
    make_recording(raw/a, gaps=False, offset=0)
    make_recording(raw/b, gaps=True, offset=10**9)
    assert main(["convert", str(raw), str(converted), "--rate", "10"]) == 0
    trial = read_trial(converted/b/"trial.npz")
    assert len(trial["time_ns"]) == 78
    run, output, bags = tmp_path/"run", tmp_path/"recovered", tmp_path/"recovered-bags"
    checkpoint = str(run/"best.pt")
    assert main(["train", "--train", str(converted/a), "--output", str(run),
                 "--val", str(converted/b), "--num-workers", "0", "--device", "cpu", "--epochs","1","--embedding-size","8","--hidden-size","8","--num-layers","1",
                 "--train-stride","3","--batch-size","16"]) == 0
    assert json.loads((run/"training.json").read_text())["train_windows"] > 0
    assert main(["restore", str(converted/b), "--output", str(output), "--checkpoint", checkpoint,
                 "--bag-output", str(bags), "--max-gap","3.1"]) == 0
    restored = read_trial(output/b/"repaired.npz")
    for name, first, last in (("LFoot", 15, 45), ("RForearm", 20, 31)):
        j = SEGMENTS.index(name)
        section = slice(first+1,last)
        assert (restored["filled_pos_source"][section,j] == FILLED).all()
        assert (restored["filled_rot_source"][section,j] == FILLED).all()
        assert np.unique(restored["pos_gap_id"][section,j]).size == 1
    original = trial["pos_source"] > 0
    np.testing.assert_array_equal(restored["filled_pos"][original], trial["mocap_pos"][original])
    assert (bags/b/"metadata.yaml").is_file()
    streams = read_repaired_bag(bags/b)
    assert (streams["/repaired/Body0_dynamic_LFoot/pose"]["pos_source"] == FILLED).sum() == 29
    other_bags = tmp_path/"exported"
    assert main(["export-bag", str(output/b/"repaired.npz"), "--output", str(other_bags)]) == 0
    np.testing.assert_equal(read_repaired_bag(other_bags/b), streams)
    result = tmp_path / "validation"
    config = tmp_path / "test.json"
    config.write_text(json.dumps({"test_dir": [str(converted/b)], "checkpoint": checkpoint,
                                  "output": str(result), "num_workers": 0, "device": "cpu",
                                  "split": "validation", "durations": [1], "patterns": ["foot", "all"]}))
    assert main(["test", "--config", str(config)]) == 0
    pose_metrics = json.loads((result / "metrics.json").read_text())
    assert pose_metrics["split"] == "validation" and pose_metrics["windows"] > 0
    report = json.loads((result / "evaluation.json").read_text())
    cases = report["cases"]
    assert len(cases)==2 and set(cases[0]["methods"]) == set("ABCD")
    assert cases[0]["methods"]["D"]["position_coverage"] == 1.
    assert (result/"trajectory.png").stat().st_size > 1000
    parallel = tmp_path / "parallel"
    assert main(["evaluate", str(converted/b), "--output", str(parallel), "--checkpoint", checkpoint,
                 "--split", "validation", "--durations", "1", "--patterns", "foot", "all",
                 "--workers", "2", "--device", "cpu"]) == 0
    assert json.loads((parallel / "evaluation.json").read_text()) == report
    assert not (parallel / "metrics.json").exists()

    for directory, split in ((converted/a, "validation"), (converted/b, "test")):
        leaked = tmp_path / f"leaked-{split}"
        assert main(["test", "--config", str(config), "--test-dir", str(directory),
                     "--output", str(leaked), "--split", split]) == 1
        assert not leaked.exists()
    windows = tmp_path / "four_imu" / b
    assert main(["export-windows", str(output/b/"repaired.npz"), "--output", str(windows),
                 "--include-filled", "--stride", "5"]) == 0
    paths = sorted(windows.glob("*.npz"))
    assert paths
    with np.load(paths[4], allow_pickle=False) as window:
        assert window["x"].shape == (10, 36)
        assert (window["pos_source"] == FILLED).any()
    rule_file = tmp_path / "policy.json"
    rule_file.write_text('[{"segments":["RForearm"],"max_seconds":2,"method":"A"}]')
    policy_dir = tmp_path / "by_rule"
    assert main(["restore", str(converted/b), "--output", str(policy_dir), "--policy", str(rule_file)]) == 0
    ruled = read_trial(policy_dir/b/"repaired.npz")
    assert (ruled["filled_pos_source"][21:31,SEGMENTS.index("RForearm")] == FILLED).all()
    assert not ruled["filled_pos_source"][16:45,SEGMENTS.index("LFoot")].any()
