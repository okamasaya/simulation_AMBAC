"""段階 42: 目標までの道筋から外れない周回の計画.

段階 41 の「振れの制限」は 1 周の中だけに効き、何周かを合わせた道筋は、目標へまっすぐ回る道筋から 10° 以上外れた。
ここでは、始めの姿勢 R0 から目標 Rt へまっすぐ回る道筋（回転軸 n の 1 パラメータの回転）からの角度を「外れ」とし、
候補の 1 周の途中の姿勢がすべて上限 corridor の中に入るものを選ぶ。

    外れ(X) = 2 arccos √(w² + (v·n)²)    （Y = R0⁻¹ X = (w, v)。道筋の上の一番近い姿勢との角度。道筋は始めと目標の外へも延ばしたもの）

上限を超える候補は捨てずに、超えた角度に比例して点数を悪くする。外へ出た後でも、道筋へ戻る動きを選べるようにするため。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .attitude_plan import Planner

PENALTY = 1e4         # 上限を 1 rad 超えるごとに点数に足す値 [s]。200 では軽すぎて、超える周を選んだ（練習用の目標で調整）


def off_path(Y, n):
    """Y: R0 から見た姿勢の四元数（xyzw、… × 4）、n: 道筋の回転軸（単位ベクトル）。道筋からの角度 [rad]"""
    c = np.sqrt(Y[..., 3] ** 2 + (Y[..., :3] @ n) ** 2)
    return 2 * np.arccos(np.clip(c, 0, 1))


def left(q):
    """四元数 q（xyzw）を左から掛ける 4×4 の行列（xyzw の並び）"""
    x, y, z, w = q
    return np.array([[w, -z, y, x], [z, w, -x, y], [-y, x, w, z], [-x, -y, -z, w]])


class Corridor(Planner):
    def __init__(self, body, corridor, n_mid=25, cache=None, **kw):
        """corridor: 道筋からの外れの上限 [rad]。n_mid: 1 周の途中の姿勢を何点で調べるか"""
        super().__init__(body, cache=cache, **kw)
        self.corridor = corridor
        arr = np.array([[(np.nan,) * 4 if p is None else p for p in m] for m in self.moves])
        key = hashlib.sha1(arr.tobytes() + str(n_mid).encode()).hexdigest()[:12]
        f = Path(cache) / f"mid_{key}.npy" if cache else None
        if f and f.exists():
            self.mid = np.load(f)
        else:
            mids = []
            for m in self.moves:
                Rs = self.turn_all(self.path(m)); mids.append(Rs[np.linspace(0, len(Rs) - 1, n_mid).round().astype(int)].as_quat())
            self.mid = np.stack(mids)
            if f:
                np.save(f, self.mid)
        self.R0 = self.Rt = self.n = None

    def begin(self, R0, Rt):
        """slew が始めに呼ぶ。道筋 = R0 から Rt へまっすぐ回る道"""
        self.R0, self.Rt = R0, Rt; v = (R0.inv() * Rt).as_rotvec(); self.n = v / max(np.linalg.norm(v), 1e-12)

    def now(self, e):
        """機体座標の誤差 e（= R⁻¹ Rt の回転ベクトル）から、R0 から見た今の姿勢"""
        return self.R0.inv() * self.Rt * Rotation.from_rotvec(e).inv()

    def offsets(self, e):
        """候補ごとの、1 周の途中の外れの最大 [rad]"""
        return off_path(self.mid @ left(self.now(e).as_quat()).T, self.n).max(1)

    def penalty(self, e):
        if self.R0 is None:
            return 0.0
        return PENALTY * np.maximum(self.offsets(e) - self.corridor, 0.0)

    def path_ok(self, e, path):
        """微調整した経路の外れが上限（今すでに外れているなら、今の外れ）以下か"""
        if self.R0 is None:
            return True
        X = (self.now(e) * self.turn_all(path)).as_quat()
        return off_path(X, self.n).max() <= max(self.corridor * 1.05, off_path(self.now(e).as_quat(), self.n))
