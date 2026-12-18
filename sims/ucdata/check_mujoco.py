"""numpy の 2 リンクアーム (physics.py) を MuJoCo 4.1.0 の同じモデルと突き合わせる検算.

摩擦なし・同じトルク列（多正弦）で 3 秒間動かし、関節角の差の最大値を出す。
使い方: python sims/ucdata/check_mujoco.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physics as ph  # noqa: E402


def mjcf(p: ph.ArmParams) -> str:
    m2, lc2, I2 = p.link2()
    I1 = p.m1 * p.l1**2 / 12
    return f"""
<mujoco>
  <option gravity="0 {-p.g} 0" timestep="0.0005" integrator="RK4"/>
  <worldbody>
    <body name="l1">
      <joint name="j1" type="hinge" axis="0 0 1" damping="0"/>
      <inertial pos="{p.l1/2} 0 0" mass="{p.m1}" diaginertia="{I1/2+1e-6} {I1/2+1e-6} {I1}"/>
      <body name="l2" pos="{p.l1} 0 0">
        <joint name="j2" type="hinge" axis="0 0 1" damping="0"/>
        <inertial pos="{lc2} 0 0" mass="{m2}" diaginertia="{I2/2+1e-6} {I2/2+1e-6} {I2}"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="j1" gear="1" ctrllimited="false"/>
    <motor joint="j2" gear="1" ctrllimited="false"/>
  </actuator>
</mujoco>"""


def main():
    import mujoco

    p = ph.ArmParams(b1=0, b2=0, fc1=0, fc2=0, payload=0.5, tau_max=1e9)
    m = mujoco.MjModel.from_xml_string(mjcf(p))
    d = mujoco.MjData(m)
    q0 = np.array([-0.4, 0.9])
    d.qpos[:] = q0
    q, dq = q0.copy(), np.zeros(2)
    dt, T = 0.01, 3.0
    nsub = int(round(dt / m.opt.timestep))
    worst = 0.0
    for k in range(int(T / dt)):
        t = k * dt
        tau = ph.gravity(p, q) * 0.9 + np.array([1.5 * np.sin(3.1 * t), 0.8 * np.sin(5.3 * t + 0.4)])
        d.ctrl[:] = tau
        for _ in range(nsub):
            mujoco.mj_step(m, d)
        q, dq = ph.step(p, q, dq, tau, dt, substeps=20)
        worst = max(worst, float(np.max(np.abs(q - d.qpos))))
    print(f"MuJoCo {mujoco.__version__}: max |q_numpy - q_mujoco| over {T} s = {worst:.2e} rad")
    return worst


if __name__ == "__main__":
    main()
