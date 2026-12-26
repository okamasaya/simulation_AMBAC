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

from .attitude import smooth
from .attitude_hold import expq, qmul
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
        self._frac_file = f and f.with_name("frac_" + f.name)
        self.R0 = self.Rt = self.n = None

    def begin(self, R0, Rt):
        """slew が始めに呼ぶ。道筋 = R0 から Rt へまっすぐ回る道"""
        self.R0, self.Rt = R0, Rt; v = (R0.inv() * Rt).as_rotvec(); self.n = v / max(np.linalg.norm(v), 1e-12)

    def now(self, e):
        """機体座標の誤差 e（= R⁻¹ Rt の回転ベクトル）から、R0 から見た今の姿勢"""
        return self.R0.inv() * self.Rt * Rotation.from_rotvec(e).inv()

    def fractions(self):
        """候補ごとの、mid の各点に来る時刻（1 周の時間に対する割合）。初めの 1 回だけ計算し、mid と並べて保存する"""
        if getattr(self, "_frac", None) is None:
            f = self._frac_file
            if f and f.exists():
                self._frac = np.load(f)
            else:
                U = np.linspace(0, 1, 2001); S = smooth(U); out = []
                for m in self.moves:
                    s = np.r_[0, np.cumsum(np.abs(np.diff(self.path(m), axis=0)).max(1))]
                    out.append(np.interp(s[np.linspace(0, len(s) - 1, self.mid.shape[1]).round().astype(int)] / s[-1], S, U))
                self._frac = np.stack(out)
                if f:
                    np.save(f, self._frac)
        return self._frac

    def offsets(self, e, w=None, rate=3.0):
        """候補ごとの、1 周の途中の外れの最大 [rad]。exact を使うときは、残っている回転 w で流れる分も入れる（段階 52、docs/53）"""
        X = self.mid
        if self.exact is not None and w is not None and np.any(w):
            X = qmul(X, expq(w, self.fractions() * (self.travel / rate)[:, None]))
        return off_path(X @ left(self.now(e).as_quat()).T, self.n).max(1)

    def pick(self, order, score, pen, step, e, w):
        """上位 n_check 個の経路を exact で確かめ、道筋からの外れの罰を付け直して選ぶ（段階 52）。
        今すでに上限の外にいるときは、終わりの外れにも罰を付ける。途中の最大だけでは今の外れが必ず入り、戻る周も戻らない周も同じ点数になるため"""
        if self.exact is None or self.R0 is None:
            return order[0], step[order[0]]
        q0 = self.now(e).as_quat(); best = (np.inf, None, None)
        for k in order[:self.n_check]:
            X = self.exact(self.path(self.moves[k]), w); off = off_path(qmul(q0, X), self.n)
            s = score[k] - pen[k] + PENALTY * (max(off.max() - self.corridor, 0.0) + max(off[-1] - self.corridor, 0.0))
            if s < best[0]:
                best = s, k, X[-1]
        return best[1], Rotation.from_quat(best[2])

    def penalty(self, e, w=None, rate=3.0):
        if self.R0 is None:
            return 0.0
        return PENALTY * np.maximum(self.offsets(e, w, rate) - self.corridor, 0.0)

    def path_ok(self, e, path):
        """微調整した経路の外れが上限（今すでに外れているなら、今の外れ）以下か"""
        if self.R0 is None:
            return True
        X = (self.now(e) * self.turn_all(path)).as_quat()
        return off_path(X, self.n).max() <= max(self.corridor * 1.05, off_path(self.now(e).as_quat(), self.n))
