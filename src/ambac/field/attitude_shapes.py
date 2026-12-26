"""段階 45: 円錐以外の腕の動かし方と、肘を加えた腕（段階 41 の attitude_plan.Planner は変えずに残す）.

腕 1 本の 1 周を、関節の空間の閉じた道として、次の 2 つの種類から選ぶ。

- 円錐 "c"：段階 40・41 と同じ（腕の向きで円錐を描く）。肘のある腕では、肘を角度 e0 に曲げたまま描く
- 関節の輪 "l"：関節を 2 つ選び、その 2 つの角度の平面で、ひし形か楕円を描く（残りの関節は休みの角度のまま）
  ひし形は 2 つの関節を同時に最高の速さで動かす。関節の速さの上限が関節ごとに決まっているとき（いまの Plant.follow）、
  同じ時間で囲める面積が一番広い形（L∞ の長さで測った等周問題の答え。小さな輪では、1 周の回転は囲んだ面積に比例する）

1 周の手順は円錐と同じ：休みの姿勢 → 輪の上の一番近い点 → 1 周 → 休みの姿勢。
腕の動き（move）は、腕ごとに None（休みのまま）か (種類, 札, 値)。札は形を微調整しても変えないもの（向き ±1 など）、値は微調整するもの。
"""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.optimize import OptimizeResult, minimize
from scipy.spatial.transform import Rotation

from .attitude import N_PATH, PITCH_MAX, YAW_MAX, Body, cone_path, duration
from .attitude_corridor import Corridor, off_path
from .attitude_plan import Planner, gauss_newton, swing_of

ELBOW_MAX = np.radians(150)


class LimbBody(Body):
    """関節の数が腕ごとに 2 か 3（肘あり）の機体。範囲の確かめを、関節の名前から決める"""

    def __init__(self, robot):
        super().__init__(robot)
        self.per_arm = self.nj // len(self.robot["arms"])
        lim = {"yaw": YAW_MAX, "pitch": PITCH_MAX}
        self.limit = np.array([lim.get(j.rsplit("_", 1)[1], ELBOW_MAX) for j in self.joints])

    def allowed(self, path):
        if (np.abs(path).max(0) > self.limit).any():
            return False
        return all(self.clearance(q) >= 0.02 for q in path)


def _ring(form, n):
    """単位の輪の点（始めは角度 0 の点、反時計回り、n 等分＋頂点）"""
    if form == "e":
        ph = np.linspace(0, 2 * np.pi, n + 1); return np.c_[np.cos(ph), np.sin(ph)]
    s = np.linspace(0, 4, n + 1); k = np.minimum(np.floor(s).astype(int), 3); f = (s - k)[:, None]
    V = np.array([[1, 0], [0, 1], [-1, 0], [0, -1], [1, 0]], float)
    return V[k] * (1 - f) + V[k + 1] * f


def loop_path(home, tags, x, n=N_PATH):
    """関節の輪。tags = (関節 i, 関節 j, 形 "d"|"e", 向き ±1)、x = (中心 i, 中心 j, 半径 i, 半径 j)（角度は絶対値 [rad]）"""
    i, j, form, sgn = tags; ci, cj, ri, rj = x
    u = _ring(form, n) * [1, sgn]
    rel = np.array([(home[i] - ci) / max(ri, 1e-9), (home[j] - cj) / max(rj, 1e-9)])     # 休みの姿勢に一番近い輪の点から始める
    k = int(np.argmin(((u - rel) ** 2).sum(1))); u = np.r_[u[k:-1], u[:k + 1]]
    loop = np.tile(home, (len(u), 1)); loop[:, i] = ci + ri * u[:, 0]; loop[:, j] = cj + rj * u[:, 1]
    s = np.linspace(0, 1, n // 6 + 1)[:, None]; go = home + s * (loop[0] - home)
    return np.vstack([go[:-1], loop, go[::-1][1:]])


def cone3(home, tags, x, n=N_PATH):
    """円錐。tags = (向き ±1, 肘の角度 e0)、x = (軸の方位角, 仰角, 半頂角)。肘は入口で e0 へ曲げ、出口で戻す"""
    sgn, e0 = tags; c = cone_path(home[:2], (*x, sgn), n)
    if c is None:
        return None
    if len(home) == 2:
        return c
    m = n // 6; el = np.r_[np.linspace(home[2], e0, m + 1)[:-1], np.full(n + 1, e0), np.linspace(e0, home[2], m + 1)[1:]]
    return np.c_[c, el]


K_FOURIER = 2      # 自由な形の輪の、フーリエ級数の次数


def fourier_path(home, tags, x, n=N_PATH):
    """自由な形の輪（段階 45）。関節の角度を φ の三角級数で表す：q(φ) = c + Σ_k (a_k cos kφ + b_k sin kφ)、k = 1..K_FOURIER。
    tags = (向き ±1, 動かす関節の数 nj)、x = 係数（(1 + 2K) × nj を並べたもの、角度は絶対値 [rad]）。nj より後ろの関節は休みのまま"""
    sgn, nj = tags; c = np.asarray(x).reshape(1 + 2 * K_FOURIER, nj)
    ph = sgn * np.linspace(0, 2 * np.pi, n + 1)
    loop = np.tile(home, (n + 1, 1))
    loop[:, :nj] = c[0] + sum(np.outer(np.cos(k * ph), c[2 * k - 1]) + np.outer(np.sin(k * ph), c[2 * k]) for k in range(1, K_FOURIER + 1))
    s = np.linspace(0, 1, n // 6 + 1)[:, None]; go = home + s * (loop[0] - home)
    return np.vstack([go[:-1], loop, go[::-1][1:]])


def fit_fourier(loop, nj):
    """関節の輪（1 周ぶんの点の列）に一番近い三角級数の係数"""
    ph = np.linspace(0, 2 * np.pi, len(loop))
    A = np.array([np.ones_like(ph)] + [f(k * ph) for k in range(1, K_FOURIER + 1) for f in (np.cos, np.sin)]).T
    return np.linalg.lstsq(A, loop[:, :nj], rcond=None)[0].ravel()


def scale_fourier(x, nj, a):
    """形を、中心はそのままで a 倍に縮める（小さく回す候補を作るため）"""
    c = np.array(x, float).reshape(1 + 2 * K_FOURIER, nj); c[1:] *= a
    return tuple(map(float, c.ravel()))


def optimize_loop(body, home, d, nj, angle=np.radians(60), maxfev=4000, rate=3.0, settle=0.3, x0=None, swing=None, cones=None):
    """向き d（機体座標の単位ベクトル）へ回す速さ (angle − 残り) / 時間 を最大にする輪の係数を探す（腕 0 だけを動かす）。
    関節の範囲と隙間は罰で守らせ、最後に Body.allowed で確かめる。x0 を省くと、一番速い円錐の形から始める。
    swing: 周の途中の振れの上限 [rad]（段階 45 の追記）。罰で守らせ、最後に確かめる。
    cones: 始めの形を選ぶ円錐 (方位角, 仰角, 半頂角) の列（省略時は方位角 15°・仰角 15°・半頂角 10° 刻みの格子）。戻り値: (係数, 速さ [rad/s]) か None"""
    T = Rotation.from_rotvec(angle * np.asarray(d, float)); pa = body.per_arm

    def run(x):
        p = fourier_path(home[:pa], (1, nj), x); q = np.tile(home, (len(p), 1)); q[:, :pa] = p; return q

    def f(x):
        q = run(x); pen = 10 * np.maximum(np.abs(q).max(0) - body.limit, 0).sum()
        pen += 100 * max(0.021 - min(body.clearance(p) for p in q[::2]), 0)
        if swing is not None:
            pen += 5 * max(swing_of(Rotation.from_quat(body.turn_quats(q))) - 0.97 * swing, 0)
        return -(angle - (body.turn(q).inv() * T).magnitude()) / duration(q, rate, settle) + pen
    if x0 is None:
        best = None
        if cones is None:
            side = np.sign(body.robot["arms"][0]["mount"][1])
            cones = [(az * side, el, beta) for az in np.radians(np.arange(0, 181, 15)) for el in np.radians(np.arange(-75, 76, 15))
                     for beta in np.radians(np.arange(10, 71, 10))]
        for p in cones:
            for sgn in (1, -1):
                c = cone3(home[:pa], (sgn, 0.0), p)
                if c is None:
                    continue
                x = fit_fourier(c[N_PATH // 6:N_PATH // 6 + N_PATH + 1], nj); v = f(x)
                if best is None or v < best[0]:
                    best = (v, x)
        x0 = best[1]
    s = minimize(f, x0, method="Powell", options=dict(maxfev=maxfev, xtol=1e-3, ftol=1e-5))
    for a in (1.0, 0.98, 0.95, 0.92, 0.88, 0.84, 0.8, 0.75, 0.7, 0.6):     # 罰は経路の 1 点おきでしか測らないので、当たるときは少し縮める
        x = scale_fourier(s.x, nj, a)
        if body.allowed(run(x)) and (swing is None or swing_of(Rotation.from_quat(body.turn_quats(run(x)))) <= swing):
            return x, float(-f(x))
    return None


def optimize_pair(body, home, d, nj, x0, swing, angle=np.radians(60), maxfev=6000, rate=3.0, settle=0.3, off=None):
    """両腕の自由な形の輪を一緒に最適化する（段階 45 の追記 2）。x0 = (腕 0 の係数, 腕 1 の係数)。
    向き d へ回る速さを最大にし、関節の範囲・隙間（腕どうしも）・途中の振れ swing [rad]（None なら制限なし）を罰で守らせ、最後に確かめる。
    off: 1 周の途中で、向き d の軸（始めの姿勢から d まわりに回る道）から外れてよい角度 [rad]（段階 42 の道筋の上限に合わせるため。None なら制限なし）。戻り値: ((係数 0, 係数 1), 速さ) か None"""
    T = Rotation.from_rotvec(angle * np.asarray(d, float)); pa = body.per_arm; n = len(x0[0])

    def run(x):
        q = None
        for a in range(2):
            p = fourier_path(home[pa * a:pa * (a + 1)], (1, nj), x[n * a:n * (a + 1)])
            if q is None:
                q = np.tile(home, (len(p), 1))
            q[:, pa * a:pa * (a + 1)] = p
        return q

    def f(x):
        q = run(x); pen = 10 * np.maximum(np.abs(q).max(0) - body.limit, 0).sum()
        pen += 100 * max(0.021 - min(body.clearance(p) for p in q[::2]), 0)
        if swing is not None:
            pen += 5 * max(swing_of(Rotation.from_quat(body.turn_quats(q))) - 0.97 * swing, 0)
        if off is not None:
            pen += 5 * max(off_path(body.turn_quats(q), dv).max() - 0.97 * off, 0)
        return -(angle - (body.turn(q).inv() * T).magnitude()) / duration(q, rate, settle) + pen
    dv = np.asarray(d, float) / np.linalg.norm(d)
    s = minimize(f, np.r_[x0[0], x0[1]], method="Powell", options=dict(maxfev=maxfev, xtol=1e-3, ftol=1e-5))
    for a in (1.0, 0.98, 0.95, 0.92, 0.88, 0.84, 0.8, 0.75, 0.7, 0.6):
        x = np.r_[scale_fourier(s.x[:n], nj, a), scale_fourier(s.x[n:], nj, a)]; q = run(x)
        if body.allowed(q) and (swing is None or swing_of(Rotation.from_quat(body.turn_quats(q))) <= swing) \
                and (off is None or off_path(body.turn_quats(q), dv).max() <= off):
            return (tuple(map(float, x[:n])), tuple(map(float, x[n:]))), float(-f(x))
    return None


SHAPES = {"c": cone3, "l": loop_path, "f": fourier_path}


def valid(kind, x):
    """微調整した値が形として意味を持つか"""
    if kind == "c":
        return 0.02 < x[2] < 1.3
    if kind == "f":
        return True
    return 0.02 < x[2] < 1.8 and 0.02 < x[3] < 1.8


class ShapePlanner(Planner):
    """段階 41 の計画（2 周先を読む・両腕を同時に・振れの制限）を、形の種類を増やして使う。
    shapes: 使う形の種類（"cone" 円錐を肘 0 で、"cone_bent" 肘を曲げた円錐も、"loop" 関節の輪、"free" 自由な形の輪）
    free: 自由な形の輪の係数の列（腕 0 のもの。ほかの腕には鏡に映して使う）と、動かす関節の数 (nj, [係数, ...])
    n_free_pairs: 自由な形どうしを、でたらめに組んだ両腕の候補の数
    pair_moves: 両腕を一緒に最適化した組 (nj, [(腕 0 の係数, 腕 1 の係数), ...])。逆回り（両腕とも）も候補にする"""

    def __init__(self, body, shapes=("cone",), pairs=True, swing=None, look=2, n_random=2500, seed=0, cache=None, n_pair_max=4000,
                 free=None, n_free_pairs=1000, pair_moves=None):
        self.shapes = tuple(shapes); self.n_pair_max = n_pair_max; self.free = free; self.n_free_pairs = n_free_pairs; self.pair_moves = pair_moves
        sides = [np.sign(a["mount"][1]) for a in body.robot["arms"]]
        self.b = body; self.swing = np.inf if swing is None else swing; self.look = look; self.k = len(sides); self.pa = body.per_arm
        self.home = np.ravel([[s * np.radians(50), 0.0] + [0.0] * (self.pa - 2) for s in sides])
        self.moves, Q, self.travel, self.sw = self._library(sides, pairs and self.k == 2, n_random, seed, cache)
        keep = self.sw <= self.swing
        self.moves = [m for m, ok in zip(self.moves, keep) if ok]; self.turns = Rotation.from_quat(Q[keep]); self.travel = self.travel[keep]; self.sw = self.sw[keep]

    def path(self, move):
        q = None
        for a, mv in enumerate(move):
            if mv is None:
                continue
            kind, tags, x = mv; sl = slice(self.pa * a, self.pa * (a + 1))
            c = SHAPES[kind](self.home[sl], tags, x)
            if c is None:
                return None
            if q is None:
                q = np.tile(self.home, (len(c), 1))
            elif len(c) != len(q):
                return None
            q[:, sl] = c
        return q

    def _arm_shapes(self, arm, side):
        """腕 1 本の形の候補（向き ±1 の前。札の向きは 1）"""
        h = self.home[self.pa * arm:self.pa * (arm + 1)]; out = []
        bends = [0.0] + ([np.radians(60), np.radians(110)] if "cone_bent" in self.shapes and self.pa == 3 else [])
        if "cone" in self.shapes or "cone_bent" in self.shapes:
            cones = [(az * side, el, beta) for az in np.radians(np.arange(0, 181, 15)) for el in np.radians(np.arange(-75, 76, 15))
                     for beta in np.radians(np.arange(10, 71, 10))]
            cones += self._through_home(arm, side)
            out += [("c", (1, float(e0)), tuple(map(float, x))) for e0 in bends for x in cones]
        if "free" in self.shapes:
            nj, xs = self.free
            out += [("f", (1, nj), tuple(map(float, x))) if arm == 0 else self._mirror(("f", (1, nj), tuple(map(float, x)))) for x in xs]
        if "loop" in self.shapes:
            planes = [(0, 1)] + ([(0, 2), (1, 2)] if self.pa == 3 else [])
            rad = np.radians([15, 30, 45, 65, 90])
            for i, j in planes:
                for form in ("d", "e"):
                    for ri in rad:
                        for rj in rad:
                            # 中心: 休みの姿勢を通る 4 つ（入口の動きがない）と、休みの姿勢を中心にした 1 つ
                            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)):
                                out.append(("l", (i, j, form, 1), (float(h[i] + di * ri), float(h[j] + dj * rj), float(ri), float(rj))))
        return out

    def _through_home(self, arm, side):
        """段階 41 と同じ、休みの腕の向きを通る円錐（関節の数が腕ごとに違っても、旋回と俯仰の位置を正しく取る）"""
        yaw, pitch = self.home[self.pa * arm:self.pa * arm + 2]; u = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
        e1 = side * np.array([-np.sin(yaw), np.cos(yaw), 0.0]); e2 = np.array([0.0, 0.0, 1.0]); out = []
        for beta in np.radians([4, 7, 10, 14, 19, 25, 32, 40]):
            for ch in np.radians(np.arange(0, 360, 20)):
                a = np.cos(beta) * u + np.sin(beta) * (np.cos(ch) * e1 + np.sin(ch) * e2)
                out.append((float(np.arctan2(a[1], a[0])), float(np.arcsin(np.clip(a[2], -1, 1))), float(beta)))
        return out

    @staticmethod
    def _flip(mv):
        kind, tags, x = mv
        return (kind, (-tags[0], *tags[1:]), x) if kind in ("c", "f") else (kind, (*tags[:3], -tags[3]), x)

    @staticmethod
    def _mirror(mv):
        """左右の腕で鏡に映した形（旋回の角度の符号を変える）"""
        kind, tags, x = mv
        if kind == "c":
            return (kind, tags, (-x[0], *x[1:]))
        if kind == "f":          # 旋回の係数の符号を変える
            c = np.array(x).reshape(-1, tags[1]); c[:, 0] *= -1
            return (kind, tags, tuple(map(float, c.ravel())))
        i, j = tags[:2]
        return (kind, tags, (-x[0] if i == 0 else x[0], -x[1] if j == 0 else x[1], *x[2:]))

    def _library(self, sides, pairs, n_random, seed, cache):
        key = hashlib.sha1(json.dumps([self.b.robot, self.shapes, pairs, n_random, seed, self.n_pair_max, self.free, self.n_free_pairs, self.pair_moves, "s1"], sort_keys=True).encode()).hexdigest()[:12]
        f = Path(cache) / f"shapes_{key}.pkl" if cache else None
        if f and f.exists():
            return pickle.loads(f.read_bytes())
        shapes = []
        for arm in range(self.k):
            S = []
            for mv in self._arm_shapes(arm, sides[arm]):
                m = [None] * self.k; m[arm] = mv; path = self.path(m)
                if path is not None and self.b.allowed(path):
                    S.append(mv)
            shapes.append(S)
        cand = [tuple(mv if i == arm else None for i in range(self.k)) for arm in range(self.k) for s0 in shapes[arm] for mv in (s0, self._flip(s0))]
        rng = np.random.default_rng(seed)
        if pairs:
            key = lambda mv: (mv[0], tuple(round(float(v), 6) for v in mv[1]), tuple(round(v, 6) for v in mv[2]))
            right = {key(self._mirror(mv)) for mv in shapes[0]}; sym = [mv for mv in shapes[1] if key(mv) in right]
            if len(sym) > self.n_pair_max:       # 左右対称の組が多すぎるときは、でたらめに間引く（2 周先の計算が候補の数の 2 乗で重くなる）
                sym = [sym[k] for k in rng.choice(len(sym), self.n_pair_max, replace=False)]
            for mv in sym:
                L0 = self._mirror(mv)
                cand += [(a, b) for a in (L0, self._flip(L0)) for b in (mv, self._flip(mv))]
            for _ in range(n_random):
                cand.append(tuple(S[rng.integers(len(S))] if rng.random() < 0.5 else self._flip(S[rng.integers(len(S))]) for S in shapes))
            if self.pair_moves:
                nj, xs = self.pair_moves
                for xa, xb in xs:
                    m = (("f", (1, nj), tuple(map(float, xa))), ("f", (1, nj), tuple(map(float, xb))))
                    cand += [m, tuple(self._flip(p) for p in m)]
            Fs = [[mv for mv in S if mv[0] == "f"] for S in shapes]
            if all(Fs):
                for _ in range(self.n_free_pairs):
                    cand.append(tuple(F[rng.integers(len(F))] if rng.random() < 0.5 else self._flip(F[rng.integers(len(F))]) for F in Fs))
        moves, Q, T, W = [], [], [], []
        for m in cand:
            path = self.path(m)
            if path is None or (sum(p is not None for p in m) > 1 and not self.b.allowed(path)):
                continue
            Rs = self.turn_all(path); moves.append(m); Q.append(Rs[-1].as_quat()); T.append(duration(path, 1.0, 0.0)); W.append(swing_of(Rs))
        out = (moves, np.array(Q), np.array(T), np.array(W))
        if f:
            f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(pickle.dumps(out))
        return out

    def choose(self, e, w=None, rate=3.0, settle=0.3, good=np.radians(0.35), near=np.radians(6)):
        """段階 41 の Planner.choose と同じ。終わりの微調整だけ、形の種類ごとの値を動かす"""
        T = Rotation.from_rotvec(e); w = np.zeros(3) if w is None else np.asarray(w); now = np.linalg.norm(e)
        drift = lambda sec: Rotation.from_rotvec(np.multiply.outer(sec, w)); t = self.travel / rate + settle
        step = self.turns * drift(t); rest = step.inv() * T; r1 = rest.magnitude()
        pen = self.penalty(e, w, rate) + np.zeros(len(t)); free = pen == 0
        v = max(((now - r1) / t)[free].max(initial=0.0), np.radians(0.2)); score = t + r1 / v
        if self.look == 2:
            score = self._look2(step, rest, r1, t, pen, v)
        score = score + pen
        order = np.argsort(score); k0, pred = self.pick(order, score, pen, step, e, w); mv = self.moves[k0]
        if r1.min() < near:
            best, found = good, None
            for k in np.argsort(r1)[:5]:
                m0 = self.moves[k]; act = [a for a, p in enumerate(m0) if p is not None]; size = [len(m0[a][2]) for a in act]

                def move(x):
                    out = list(m0); o = 0
                    for a, n in zip(act, size):
                        out[a] = (m0[a][0], m0[a][1], tuple(float(v) for v in x[o:o + n])); o += n
                    return tuple(out)

                def resid(x):
                    m = move(x)
                    if any(not valid(m[a][0], m[a][2]) for a in act):
                        return None
                    path = self.path(m)
                    if path is None:
                        return None
                    return ((self.fixed(self.b.turn(path), k) * drift(duration(path, rate, settle))).inv() * T).as_rotvec()

                def cost(x):
                    r = resid(x); return 10.0 if r is None else np.linalg.norm(r)
                x0 = np.concatenate([m0[a][2] for a in act])
                s = OptimizeResult(zip("x fun".split(), gauss_newton(resid, x0))) if self.fast else minimize(cost, x0, method="Nelder-Mead", options=dict(maxfev=30 * len(x0), fatol=np.radians(0.02), xatol=1e-3,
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


class ShapeCorridor(ShapePlanner):
    """段階 42 の「道筋の上限」（attitude_corridor.Corridor）を、形の種類を増やした計画で使う（段階 45 の追記 4）。
    外れの測り方・罰・微調整の確かめは Corridor と同じ（同じ関数を借りる）"""

    def __init__(self, body, corridor, n_mid=25, cache=None, **kw):
        super().__init__(body, cache=cache, **kw)
        self.corridor = corridor
        key = hashlib.sha1(pickle.dumps(self.moves) + str(n_mid).encode()).hexdigest()[:12]
        f = Path(cache) / f"shape_mid_{key}.npy" if cache else None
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

    begin = Corridor.begin
    now = Corridor.now
    offsets = Corridor.offsets
    fractions = Corridor.fractions
    pick = Corridor.pick
    penalty = Corridor.penalty
    path_ok = Corridor.path_ok
