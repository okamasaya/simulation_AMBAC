"""段階 41: 周回で姿勢を変える計画の改良（段階 40 の attitude.Cyclic は変えずに残す）.

1. 時間で選ぶ  : 1 周の回転の大きさではなく、「かかる時間 ＋ 残りを回すのに要る時間の見積もり」を小さくする
2. 2 周先を読む: 候補の 1 周のあと、一番良い次の 1 周まで調べて選ぶ（四元数の内積の行列で、全部の組を一度に比べる）
3. 両腕を同時に: 左右の円錐の組も候補に入れる（腕 2 本の機体）
4. 振れの制限  : 周の途中で胴体が振れる角度が limit を超える候補を使わない
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import OptimizeResult, minimize
from scipy.spatial.transform import Rotation

from .attitude import Body, Cyclic, cone_path, duration


def swing_of(Rs):
    """周の途中の振れ [rad]: 各時刻の姿勢と、周の始め・終わりの姿勢のうち近い方との角度の最大"""
    return float(np.minimum(Rs.magnitude(), (Rs[-1].inv() * Rs).magnitude()).max())


def gauss_newton(resid, x0, tol=np.radians(0.02), iters=6, h=1e-4, step=0.12):
    """残りの回転ベクトル resid(x)（3 つ。形にならない x では None）を 0 にする x を、傾きを使って探す（段階 47）。
    未知数が残りの数 3 より多いので、x の動きが一番小さい解（擬似逆行列）を選ぶ。1 回の動きは step まで。戻り値: (x, 残りの大きさ)"""
    x = np.array(x0, float); r = resid(x)
    if r is None:
        return x, 10.0
    f = np.linalg.norm(r)
    for _ in range(iters):
        if f < tol:
            break
        J = np.zeros((3, len(x)))
        for i in range(len(x)):
            d = np.zeros(len(x)); d[i] = h; ri = resid(x + d)
            if ri is not None:
                J[:, i] = (ri - r) / h
        dx = -np.linalg.pinv(J, rcond=1e-3) @ r; dx *= min(1.0, step / max(np.abs(dx).max(), 1e-12))
        for a in (1.0, 0.5, 0.25):          # 減らなければ、動きを半分にする
            rn = resid(x + a * dx)
            if rn is not None and np.linalg.norm(rn) < f:
                x, r, f = x + a * dx, rn, np.linalg.norm(rn); break
        else:
            break
    return x, float(f)


class Planner:
    def __init__(self, body, pairs=True, swing=None, look=2, n_random=2500, seed=0, cache=None):
        """swing: 途中の振れの上限 [rad]。look: 何周先まで読むか（1 か 2）"""
        self.b = body; self.swing = np.inf if swing is None else swing; self.look = look
        sides = [np.sign(a["mount"][1]) for a in body.robot["arms"]]; self.k = body.n_arm
        self.home = np.ravel([[s * np.radians(50), 0.0] for s in sides])
        self.moves, Q, self.travel, self.sw = self._library(sides, pairs and self.k == 2, n_random, seed, cache)
        keep = self.sw <= self.swing
        self.moves = [m for m, ok in zip(self.moves, keep) if ok]; self.turns = Rotation.from_quat(Q[keep]); self.travel = self.travel[keep]; self.sw = self.sw[keep]

    fast = False    # 届く直前の形の微調整を、Nelder–Mead ではなく gauss_newton で行う（段階 47。既定は今までどおり）
    lag = None      # 段階 45 の追記 6: 候補ごとのサーボの遅れの補正（Rotation の列。attitude_lag.apply_lag が入れる）

    def fixed(self, R, k):
        """模型で回した向き R に、候補 k のサーボの遅れの補正を掛ける（lag が None なら R のまま）"""
        return R if self.lag is None else R * self.lag[k]

    exact = None    # 段階 52: 経路と角速度から、流れの変化とサーボの遅れも入れた姿勢の列を返す関数（Keeper._exact）。None なら使わない
    n_check = 5     # exact で確かめる候補の数（20 でも結果は同じだった。docs/53）

    def pick(self, order, score, pen, step, e, w):
        """点数の良い順の候補 order から 1 つ選ぶ。戻り値: (候補の番号, 予測の回転)。道筋の上限があるときは Corridor.pick"""
        return order[0], step[order[0]]

    def penalty(self, e, w=None, rate=3.0):
        """候補ごとに点数へ足す値 [s]（段階 42 の Corridor が使う。ここでは 0）"""
        return 0.0

    def path_ok(self, e, path):
        """形を微調整した経路を使ってよいか（段階 42 の Corridor が使う）"""
        return True

    def path(self, move):
        """move: 腕ごとの円錐 (軸の方位角, 仰角, 半頂角, 向き) か None（home のまま）。腕は同時に動く"""
        q = None
        for i, p in enumerate(move):
            if p is None:
                continue
            c = cone_path(self.home[2 * i:2 * i + 2], p)
            if c is None:
                return None
            if q is None:
                q = np.tile(self.home, (len(c), 1))
            q[:, 2 * i:2 * i + 2] = c
        return q

    def turn_all(self, path):
        """経路の各点での胴体の姿勢（始めの機体座標から見た Rotation の列）"""
        return Rotation.from_quat(self.b.turn_quats(path))

    def _through_home(self, arm, side):
        """home の腕の向きをそのまま通る円錐（入口まで運ぶ動きがないので、途中の振れが小さい）"""
        yaw, pitch = self.home[2 * arm:2 * arm + 2]; u = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
        e1 = side * np.array([-np.sin(yaw), np.cos(yaw), 0.0]); e2 = np.array([0.0, 0.0, 1.0]); out = []
        for beta in np.radians([4, 7, 10, 14, 19, 25, 32, 40]):
            for ch in np.radians(np.arange(0, 360, 20)):
                a = np.cos(beta) * u + np.sin(beta) * (np.cos(ch) * e1 + np.sin(ch) * e2)
                out.append((float(np.arctan2(a[1], a[0])), float(np.arcsin(a[2])), float(beta)))
        return out

    def _library(self, sides, pairs, n_random, seed, cache):
        key = hashlib.sha1(json.dumps([self.b.robot, pairs, n_random, seed, "v2"], sort_keys=True).encode()).hexdigest()[:12]
        f = Path(cache) / f"lib_{key}.npz" if cache else None
        if f and f.exists():
            z = np.load(f); mv = [tuple(None if np.isnan(p[0]) else tuple(p) for p in m) for m in z["moves"]]
            return mv, z["Q"], z["travel"], z["sw"]
        shapes = []
        for arm in range(self.k):
            S = []
            for az in np.radians(np.arange(0, 181, 15)) * sides[arm]:
                for el in np.radians(np.arange(-75, 76, 15)):
                    for beta in np.radians(np.arange(10, 71, 10)):
                        m = [None] * self.k; m[arm] = (az, el, beta, 1); path = self.path(m)
                        if path is not None and self.b.allowed(path):
                            S.append((az, el, beta))
            for p in self._through_home(arm, sides[arm]):
                m = [None] * self.k; m[arm] = (*p, 1); path = self.path(m)
                if path is not None and self.b.allowed(path):
                    S.append(p)
            shapes.append(S)
        cand = [tuple((*p, s) if i == arm else None for i in range(self.k)) for arm in range(self.k) for p in shapes[arm] for s in (1, -1)]
        if pairs:
            rng = np.random.default_rng(seed); other = {(round(-a, 6), round(e, 6), round(b, 6)) for a, e, b in shapes[0]}
            for p in shapes[1]:            # 左右対称の形
                if (round(p[0], 6), round(p[1], 6), round(p[2], 6)) in other:
                    cand += [((-p[0], p[1], p[2], s), (*p, t)) for s in (1, -1) for t in (1, -1)]
            for _ in range(n_random):
                cand.append(tuple((*S[rng.integers(len(S))], int(rng.choice([1, -1]))) for S in shapes))
        moves, Q, T, W = [], [], [], []
        for m in cand:
            path = self.path(m)
            if sum(p is not None for p in m) > 1 and not self.b.allowed(path):
                continue
            Rs = self.turn_all(path); moves.append(m); Q.append(Rs[-1].as_quat()); T.append(duration(path, 1.0, 0.0)); W.append(swing_of(Rs))
        out = np.array(Q), np.array(T), np.array(W)
        if f:
            arr = np.array([[(np.nan,) * 4 if p is None else p for p in m] for m in moves])
            f.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(f, moves=arr, Q=out[0], travel=out[1], sw=out[2])
        return (moves, *out)

    @staticmethod
    def _look2(step, rest, r1, t, pen, v, chunk=512):
        """2 周先まで読んだ点数（罰を除く）。2 周目の制限は、今の姿勢で測った値で近似する。
        全部の組（候補の数の 2 乗）を比べると重いので、下限で勝てないと分かる候補は計算を飛ばす（段階 43。選ぶ候補は変わらない）：
        角度は距離の公理を満たすので、2 周目の残り ang_ij ≥ |r1_i − s_j|（s_j は 2 周目の候補 j の回転の大きさ）。"""
        n = len(t); c = t + pen; s = step.magnitude(); o = np.argsort(s); ss = s[o]
        pre = np.minimum.accumulate((c - s / v)[o]); suf = np.minimum.accumulate((c + s / v)[o][::-1])[::-1]
        k = np.searchsorted(ss, r1); g = np.full(n, np.inf)
        lo = k > 0; g[lo] = r1[lo] / v + pre[k[lo] - 1]
        hi = k < n; g[hi] = np.minimum(g[hi], -r1[hi] / v + suf[k[hi]])
        bound = t + pen + np.minimum(r1 / v, g) - 1e-9          # 点数の下限
        S = step.as_quat(); E = rest.as_quat(); score = np.full(n, np.inf); best = np.inf; rows = np.argsort(bound)
        for a in range(0, n, chunk):
            r = rows[a:a + chunk]
            if bound[r[0]] > best:
                break
            ang = 2 * np.arccos(np.clip(np.abs(E[r] @ S.T), 0, 1)); best2 = (ang / v + c).min(1)
            score[r] = t[r] + np.minimum(r1[r] / v, best2); best = min(best, (score[r] + pen[r]).min())
        return score

    def choose(self, e, w=None, rate=3.0, settle=0.3, good=np.radians(0.35), near=np.radians(6)):
        """次の 1 周。戻り値は Cyclic.choose と同じ形。w: 腕を止めているときの胴体の角速度（1 周の間の流れを見込む）"""
        T = Rotation.from_rotvec(e); w = np.zeros(3) if w is None else np.asarray(w); now = np.linalg.norm(e)
        drift = lambda sec: Rotation.from_rotvec(np.multiply.outer(sec, w)); t = self.travel / rate + settle
        step = self.turns * drift(t); rest = step.inv() * T; r1 = rest.magnitude()
        # 残りを回す速さ = 今の向きに 1 周で実際に出せる一番の速さ。楽観的すぎると、動かないのが一番得に見えてしまう（F252）
        pen = self.penalty(e, w, rate) + np.zeros(len(t)); free = pen == 0     # 制限を超える候補は、速さの見積もりと 2 周目にも入れない（F253）
        v = max(((now - r1) / t)[free].max(initial=0.0), np.radians(0.2)); score = t + r1 / v
        if self.look == 2:
            score = self._look2(step, rest, r1, t, pen, v)
        score = score + pen
        order = np.argsort(score); k0, pred = self.pick(order, score, pen, step, e, w); mv = self.moves[k0]
        if r1.min() < near:      # 1 周で届くかもしれないときは、円錐の形を連続に調整して試す
            best, found = good, None
            for k in np.argsort(r1)[:5]:
                m0 = self.moves[k]; idx = [(i, j) for i, p in enumerate(m0) if p is not None for j in range(3)]

                def move(x):
                    m = [None if p is None else list(p) for p in m0]
                    for (i, j), a in zip(idx, x):
                        m[i][j] = a
                    return tuple(None if p is None else tuple(p) for p in m)

                def resid(x):
                    path = self.path(move(x))
                    if path is None or any(not 0.02 < a < 1.3 for a in x[2::3]):
                        return None
                    return ((self.fixed(self.b.turn(path), k) * drift(duration(path, rate, settle))).inv() * T).as_rotvec()

                def cost(x):
                    r = resid(x); return 10.0 if r is None else np.linalg.norm(r)
                x0 = np.array([m0[i][j] for i, j in idx])
                s = OptimizeResult(zip("x fun".split(), gauss_newton(resid, x0))) if self.fast else minimize(cost, x0, method="Nelder-Mead", options=dict(maxfev=45 * len(x0) // 3 * 2, fatol=np.radians(0.02), xatol=1e-3,
                             initial_simplex=x0 + np.vstack([np.zeros(len(x0)), 0.12 * np.eye(len(x0))])))
                if s.fun < best:
                    path = self.path(move(s.x))
                    if self.b.allowed(path) and swing_of(self.turn_all(path)) <= self.swing * 1.05 and self.path_ok(e, path):
                        best, found, fk = s.fun, move(s.x), k
                        if best < np.radians(0.1):
                            break
            if found:
                path = self.path(found); return path, self.fixed(self.b.turn(path), fk) * drift(duration(path, rate, settle)), found
        return self.path(mv), pred, mv
