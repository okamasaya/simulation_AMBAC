"""動きの受け渡しファイルの試験（ROS 不要）: python -m pytest、またはこのファイルを直接実行

合格の基準（回す前に決めた）：ファイルの中身だけから組み直した形状の中心が、MuJoCo の計算と 0.01 mm 以内（全時刻・全形状）
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[4] / "src")]
from ambac_sim import motion_file as F  # noqa: E402
from ambac_sim.core import Simulator  # noqa: E402


def record(robot, stage, sec=3.0):
    s, rng = Simulator(robot, stage), np.random.default_rng(0)
    if stage == "space":
        s.set_spin([0.4, -0.7, 0.5])
    rec, truth = F.Recording(s), []
    for k in range(int(sec * 100)):
        if k % 50 == 0:
            s.set_targets(s.joints, rng.uniform(-1.2, 1.2, len(s.joints)))
        s.step(int(round(0.01 / s.m.opt.timestep)))
        rec.add(s.d.time, s.joint_state()[0], *s.base_pose()); truth.append([x[1] for x in s.shapes()])
    with tempfile.TemporaryDirectory() as t:
        return F.load(rec.save(Path(t) / "m.json", robot)), np.array(truth), rec


def test_file_rebuilds_the_motion():
    for robot in ("space_arm1", "space_arm2", "space_arm2_elbow", "space_arm_leg"):
        data, truth, _ = record(robot, "space")
        err = max(np.linalg.norm(F.shape_positions(data, k) - truth[k], axis=1).max() for k in range(len(truth)))
        print(f"{robot}: 最大のずれ {err * 1000:.5f} mm、fixed {data['fixed']}")
        assert err < 1e-5 and data["fixed"] == [] and len(data["time"]) == len(truth) and data["time"][0] == 0


def test_check_is_on_whole_seconds():
    data, _, _ = record("space_arm2", "space")
    assert [c["time"] for c in data["check"]] == [0, 1, 2]
    for c in data["check"]:
        k = int(np.argmin(np.abs(np.array(data["time"]) - c["time"])))
        assert np.abs(F.shape_positions(data, k) - c["shape_pos"]).max() < 1e-4


def test_bad_values_are_refused():
    r = F.Recording(Simulator("space_arm2", "space")); q, p, o = [0] * 4, [0] * 3, [0, 0, 0, 1]
    r.add(0.0, q, p, o)
    for bad in ((0.0, q, p, o), (1.0, q[:3], p, o), (1.0, q, [0, 0, float("nan")], o)):
        try:
            r.add(*bad); raise AssertionError("通ってしまった")
        except ValueError:
            pass
    try:
        r.save("nai.json", "x"); raise AssertionError("通ってしまった")
    except ValueError:
        pass
    assert len(r.t) == 1


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("OK", k)
