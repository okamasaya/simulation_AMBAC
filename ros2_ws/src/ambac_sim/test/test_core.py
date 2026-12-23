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


def test_trajectory_is_followed_and_reported():
    s = Simulator(max_joint_rate=4.0)
    t = np.linspace(0, 1, 101); q = 0.5 * np.sin(np.pi * t)
    assert s.set_trajectory(["arm_pitch"], t, q[:, None], "a")
    seen = []
    for _ in range(100):
        s.step(steps(s, 0.01)); seen.append(s.d.ctrl[s.act[0]])
    assert np.abs(np.array(seen) - q[1:]).max() < 0.02
    s.step(steps(s, 0.05))
    assert s.traj_end is not None and abs(s.traj_end - 1.0) < 0.02
    end = s.traj_end
    assert not s.set_trajectory(["arm_pitch"], t, q[:, None], "a") and s.traj is None and s.traj_end == end   # 送り直しは無視
    assert s.set_trajectory(["arm_pitch"], t, q[:, None], "b") and s.traj_end is None
    s.set_targets(["arm_pitch"], [0.0])
    assert s.traj is None                                                                                    # 1 点の指令で経路をやめる


def test_bad_trajectory_changes_nothing():
    s = Simulator()
    for n, t, p in ((["nai"], [0.1], [[1.0]]), (["arm_pitch"], [], []), (["arm_pitch"], [0.2, 0.1], [[0.0], [1.0]]),
                    (["arm_pitch"], [0.1], [[float("nan")]]), (["arm_pitch"], [0.1], [[1.0, 2.0]]), (["arm_pitch"] * 2, [0.1], [[1.0, 2.0]])):
        try:
            s.set_trajectory(n, t, p, "x")
        except ValueError:
            pass
        else:
            raise AssertionError("ValueError にならない")
    assert s.traj is None and s.traj_id is None and (s.target == 0).all()


def test_spin_stays_and_comes_back_after_reset():
    s = Simulator("space_arm2", "space")
    w = np.radians([0.3, -0.3, 0.2]); s.set_spin(w)
    s.step(steps(s, 2.0))
    assert np.linalg.norm(s.base_twist()[1] - w) < np.radians(0.02)
    s.reset()
    assert np.allclose(s.base_twist()[1], w)
    t = Simulator("tracked_arm", "practice")
    try:
        t.set_spin(w)
    except ValueError:
        pass
    else:
        raise AssertionError("ValueError にならない")
    assert not t.spin.any()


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
