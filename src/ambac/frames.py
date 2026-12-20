"""座標系の約束と、四元数の薄い変換層（計算そのものは SciPy の Rotation に任せる）.

座標系（どれも x 前・y 左・z 上の右手系）
  W: 世界座標。全角運動量が保存するのはこの座標
  B: 機体座標。胴体と一緒に動き、一緒に傾く。角速度（IMU、自由関節の qvel[3:6]）と関節の取り付けはこの座標
  H: 水平な機体座標。胴体と一緒に動くが、ヨーだけ合わせて水平を保つ
姿勢は q_WB（B の成分を W の成分に直す回転）。v_W = R_WB.apply(v_B)
四元数の並び: このリポジトリと MuJoCo は w, x, y, z。ROS と SciPy の既定は x, y, z, w
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def rot(q_wxyz):
    """四元数（w, x, y, z。MuJoCo の qpos[3:7] や xquat）→ Rotation"""
    return Rotation.from_quat(q_wxyz, scalar_first=True)


def quat(R):
    """Rotation → 四元数（w, x, y, z）。q と −q のうち w ≥ 0 の側"""
    return R.as_quat(canonical=True, scalar_first=True)


def to_ros(q_wxyz):
    """w, x, y, z → x, y, z, w"""
    return np.roll(q_wxyz, -1, axis=-1)


def from_ros(q_xyzw):
    """x, y, z, w → w, x, y, z"""
    return np.roll(q_xyzw, 1, axis=-1)


def error_body(R_WB, R_WT):
    """いまの姿勢 B から目標 T までに要る回転。機体座標の回転ベクトル [rad]、大きさは π 以下（近い側）"""
    return (R_WB.inv() * R_WT).as_rotvec()


def heading(R_WB, previous=None, eps=1e-3):
    """水平な機体座標 H（Rotation）。機首が真上・真下に近く向きが定まらないときは previous（なければ単位回転）"""
    x = R_WB.apply([1.0, 0.0, 0.0])
    if np.hypot(x[0], x[1]) < eps:
        return Rotation.identity() if previous is None else previous
    return Rotation.from_rotvec([0.0, 0.0, np.arctan2(x[1], x[0])])
