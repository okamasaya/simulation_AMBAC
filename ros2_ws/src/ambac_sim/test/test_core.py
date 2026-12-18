"""核の試験（ROS 不要）: python -m pytest、またはこのファイルを直接実行"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[4] / "src")]
from ambac.field.space import base_angle  # noqa: E402
from ambac_sim.core import Simulator  # noqa: E402


def steps(s, sec):
    return int(round(sec / s.m.opt.timestep))


def test_loop_matches_sim02():
    s = Simulator()
    s.start_loop()
    s.step(steps(s, 12.0))
    per_cycle = np.degrees(base_angle(s.d.qpos)) / 3
    print(f"1 周あたり {per_cycle:+.4f} deg（基準 +2.9778）")
    assert abs(per_cycle - 2.9778) < 0.05


def test_joint_command_is_rate_limited_and_reached():
    s = Simulator()
    s.set_targets(["arm_pitch"], [1.0])
    s.step(steps(s, 0.25))
    assert abs(s.d.ctrl[s.act[0]] - 0.5) < 1e-6
    s.step(steps(s, 2.0))
    q, _, _ = s.joint_state()
    assert abs(q[0] - 1.0) < 0.01 and abs(q[1]) < 0.01


def test_bad_command_changes_nothing():
    s = Simulator()
    for n, p in ((["arm_pitch", "nai"], [1.0, 1.0]), (["arm_pitch"], []), (["arm_pitch"], [float("nan")])):
        try:
            s.set_targets(n, p)
        except ValueError:
            pass
        else:
            raise AssertionError("ValueError にならない")
    assert (s.target == 0).all()


def test_track_drives_forward():
    s = Simulator("tracked_arm", "practice")
    s.set_targets(["arm_pitch", "arm_elbow1"], [-1.2, 0.0])
    s.step(steps(s, 1.5))
    x0 = s.base_pose()[0][0]
    s.set_velocity(0.3)
    s.step(steps(s, 2.0))
    dx = s.base_pose()[0][0] - x0
    print(f"0.3 m/s で 2 s: {dx:.3f} m")
    assert 0.45 < dx < 0.65


def test_twin_track_turns_left_for_positive_wz():
    s = Simulator("twin_track_arm", "practice")
    s.step(steps(s, 0.5))
    s.set_velocity(0.0, 1.0)
    s.step(steps(s, 1.5))
    _, q = s.base_pose()
    yaw = np.degrees(2 * np.arctan2(q[2], q[3]))
    print(f"wz=+1 rad/s で 1.5 s: ヨー {yaw:+.1f} deg")
    assert yaw > 5


def test_shapes_finite():
    for r, st in (("space_arm_leg", "space"), ("twin_track_arm", "steps"), ("tank_arm", "slope")):
        for _, p, q, size, c in Simulator(r, st).shapes():
            assert np.isfinite(np.concatenate([p, q, size, c])).all() and (size > 0).all()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("OK", k)
