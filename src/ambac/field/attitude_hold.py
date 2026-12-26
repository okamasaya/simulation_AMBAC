"""段階 44: 回転が残ったまま、目標の向きを保つ（届いた後）.

全角運動量 L が 0 でないと、腕を止めた胴体は流れ続ける（外力がないので L は消せない）。
これまでの保ち方（slew の keep）は、ずれが合格の線を超えたら 1 周して「周の終わりの向き」を目標に合わせた。
周の途中の振れと、終わった後に流れていく先は見ていない。

Keeper は、候補の 1 周ごとに、途中の向き（流れも含めた予測）と目標の角度の最大を求め、それが一番小さい周を選ぶ。
待つ（腕を止めて idle 秒）のも候補の 1 つで、待つ間のずれの最大と比べる。
候補の表は飛び飛びで、どの向きの流れでもちょうど打ち消せる周はない（振れ 5° 以下の周では、0.5°/s を打ち消す速さの誤差が中央 0.12°/s）。
そこで点数の良い n_refine 個は、円錐の形を連続に調整してから比べる（段階 41 の choose の微調整と同じ考え）。

    途中の向き  Y(τ) = Y0 · M(τ) · exp(w τ)      Y0 = 目標から見た今の向き、M = 流れがないときの 1 周の途中の回転、
                                                  w = 腕を止めているときの胴体の角速度（機体座標、ジャイロ）、τ = 周の始めからの時間
    点数        J = 途中と落ち着いた後のずれの最大 + end_weight × 落ち着いた後のずれ
                （cap を与えたとき: J = 落ち着いた後のずれ + 途中のずれが cap を超えた分の罰。待つのは合格の線の中にいる間だけ）

流れを一定の w で見込むのは、段階 40 からの choose と同じ近似（腕の形で H_b が変わる分は入れない）。
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .attitude import smooth


def qmul(a, b):
    """四元数の積 a ⊗ b（xyzw、… × 4 で放送）"""
    ax, ay, az, aw = np.moveaxis(a, -1, 0); bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def angle(q):
    """四元数（xyzw）の回転角 [rad]"""
    return 2 * np.arccos(np.clip(np.abs(q[..., 3]), 0, 1))


def expq(w, tau):
    """exp(w τ) の四元数。w: (3,)、tau: 任意の形 → tau.shape × 4"""
    th = np.linalg.norm(w); tau = np.asarray(tau, float)
    if th < 1e-15:
        return np.broadcast_to([0.0, 0.0, 0.0, 1.0], tau.shape + (4,)).copy()
    h = 0.5 * th * tau; n = w / th
    return np.concatenate([np.sin(h)[..., None] * n, np.cos(h)[..., None]], -1)


_U = np.linspace(0, 1, 2001); _S = smooth(_U)
CAP_PENALTY = 10.0     # 途中のずれが cap を 1 rad 超えるごとに点数に足す値（終わりのずれ [rad] と比べる）


class _Stop(Exception):
    """微調整を途中でやめる合図"""


class Keeper:
    def __init__(self, plan, rate=3.0, settle=0.3, idle=0.5, n_mid=25, end_weight=0.3, n_refine=4, maxfev=120, cap=None, tol=np.radians(0.5), cache=None, budget=None, good=0.0, exact=False):
        """plan: 候補の 1 周を持つ計画（attitude_plan.Planner か、その子の Corridor）。候補の表と経路だけを使う
        budget: 1 回の計画に使う時間の目安 [s]。過ぎたら微調整をやめ、そこまでで一番良い周を使う（None なら最後まで。docs/50 の F273）
        good: 点数がこれ [rad] より小さい周が見つかったら、残りの候補は調整しない
        exact: 形の調整と予測に、腕の形で変わる流れの速さと、関節の位置サーボの遅れを入れる（段階 50、docs/51）。表の採点は今までどおり"""
        self.exact = exact
        if exact:
            b = plan.b; b._set(plan.home); mujoco.mj_crb(b.m, b.d); M = np.empty((b.m.nv, b.m.nv)); mujoco.mj_fullM(b.m, b.d, M)
            M = M[6:, 6:] - M[6:, :6] @ np.linalg.solve(M[:6, :6], M[:6, 6:]); kp = b.m.actuator_gainprm[:, 0]; tau = -b.m.actuator_biasprm[:, 2] / kp
            self._servo = tau**2 / 2 - np.diag(M) / kp      # 関節の動き ≈ 指令 ＋ これ × 指令の加速度（時間が一様に遅れる分は、向きに効かないので省く）
        self.budget, self.good = budget, good
        self.p = plan; self.rate = rate; self.settle = settle; self.idle = idle; self.end_weight = end_weight
        self.n_refine = n_refine; self.maxfev = maxfev; self.cap = cap; self.tol = tol
        self.moves = plan.moves; self.travel = plan.travel; self.T_end = plan.turns.as_quat()
        arr = np.array([[(np.nan,) * 4 if p is None else p for p in m] for m in self.moves])
        key = hashlib.sha1(arr.tobytes() + f"hold{n_mid}".encode()).hexdigest()[:12]
        f = Path(cache) / f"hold_{key}.npz" if cache else None
        if f and f.exists():
            z = np.load(f); self.mid, self.frac = z["mid"], z["frac"]
        else:
            mids, fracs = [], []
            for m in self.moves:
                path = plan.path(m); Rs = plan.turn_all(path); k = np.linspace(0, len(path) - 1, n_mid).round().astype(int)
                s = np.r_[0, np.cumsum(np.abs(np.diff(path, axis=0)).max(1))]
                mids.append(Rs[k].as_quat()); fracs.append(np.interp(s[k] / s[-1], _S, _U))     # 経路の点 → 時間の割合（Plant.follow と同じ最小ジャーク）
            self.mid, self.frac = np.stack(mids), np.stack(fracs)
            if f:
                f.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(f, mid=self.mid, frac=self.frac)

    def score(self, Y0, w):
        """候補ごとの (途中のずれの最大, 落ち着いた後のずれ) [rad]。Y0: 目標から見た今の向き（Rotation）"""
        q0 = Y0.as_quat(); move = self.travel / self.rate
        X = qmul(self.mid, expq(w, self.frac * move[:, None]))           # 1 周の途中（始めの機体座標から）
        end = qmul(self.T_end, expq(w, move + self.settle))               # 落ち着いた後
        peak = angle(qmul(q0, X)).max(1); e_end = angle(qmul(q0, end))
        return np.maximum(peak, e_end), e_end

    def top(self, Y0, w, n, chunk=256):
        """点数 J の良い順に n 個の (候補の番号, J)。score で全部を採点して並べるのと同じ結果を、少ない計算で求める（段階 50）.
        途中のずれの計算が重いので、終わりのずれの小さい候補から調べ、残りの終わりのずれが n 番目の J 以上になったらやめる（J ≥ 終わりのずれ）"""
        q0 = Y0.as_quat(); move = self.travel / self.rate; e_end = angle(qmul(q0, qmul(self.T_end, expq(w, move + self.settle))))
        rows = np.argsort(e_end); J = np.full(len(rows), np.inf)
        for a in range(0, len(rows), chunk):
            r = rows[a:a + chunk]
            if a >= n and e_end[r[0]] > np.partition(J, n - 1)[n - 1]:
                break
            J[r] = self.J(np.maximum(self._peak(q0, w, r, move), e_end[r]), e_end[r])
        k = np.argsort(J, kind="stable")[:n]
        return k, J[k]

    def _peak(self, q0, w, r, move):
        """候補 r の、1 周の途中のずれの最大 [rad]"""
        return angle(qmul(q0, qmul(self.mid[r], expq(w, self.frac[r] * move[r, None])))).max(1)

    def path_score(self, Y0, w, path):
        """1 つの経路の (点数 J, 途中のずれの最大, 予測の回転の四元数)"""
        if self.exact:
            X = self._exact(path, w); a = angle(qmul(Y0.as_quat(), X)); return self.J(a.max(), a[-1]), float(a.max()), X[-1]
        Rs = self.p.b.turn_quats(path); s = np.r_[0, np.cumsum(np.abs(np.diff(path, axis=0)).max(1))]
        move = 1.875 * s[-1] / self.rate; q0 = Y0.as_quat()
        X = qmul(Rs, expq(w, np.interp(s / s[-1], _S, _U) * move)); end = qmul(Rs[-1], expq(w, move + self.settle))
        peak = max(angle(qmul(q0, X)).max(), angle(qmul(q0, end))); e_end = angle(qmul(q0, end))
        return self.J(peak, e_end), peak, end

    def _exact(self, path, w, n=73):
        """経路をたどる間と落ち着いた後の姿勢（四元数の列）。流れの速さの変わり方と、サーボの遅れを入れる"""
        s = np.r_[0, np.cumsum(np.abs(np.diff(path, axis=0)).max(1))]; keep = np.r_[True, np.diff(s) > 1e-12]; T = 1.875 * s[-1] / self.rate
        t = np.linspace(0, T, n); h = 0.03; x = s[-1] * smooth(np.r_[t - h, t, t + h] / T)
        c = np.stack([np.interp(x, s[keep], path[keep, j]) for j in range(path.shape[1])], 1); a, c, b = c[:n], c[n:2 * n], c[2 * n:]
        q = c + self._servo * (a - 2 * c + b) / h**2; q[0] = path[0]; q[-1] = path[-1]
        return self.p.b.drift_quats(np.vstack([q, q[-1:]]), np.r_[np.diff(t), self.settle], w)

    def J(self, peak, e_end):
        """点数。cap なし: 途中のずれの最大 + end_weight × 終わりのずれ。cap あり: 終わりのずれ + 途中が cap を超えた分の罰"""
        if self.cap is None:
            return peak + self.end_weight * e_end
        return e_end + CAP_PENALTY * np.maximum(peak - self.cap, 0.0)

    def _refine(self, Y0, w, m0, until=np.inf):
        """円錐の形（腕ごとの方位角・仰角・半頂角）を連続に調整する。向き（±1）はそのまま。時刻 until を過ぎたら、そこまでで一番良い形を返す"""
        idx = [(i, j) for i, p in enumerate(m0) if p is not None for j in range(3)]

        def move(x):
            m = [None if p is None else list(p) for p in m0]
            for (i, j), a in zip(idx, x):
                m[i][j] = a
            return tuple(None if p is None else tuple(float(v) for v in p) for p in m)

        seen = [np.inf, None]

        def cost(x):
            if seen[0] < self.good or time.perf_counter() > until:
                raise _Stop
            if any(not 0.02 < a < 1.3 for a in x[2::3]):
                return 10.0
            path = self.p.path(move(x)); J = 10.0 if path is None else self.path_score(Y0, w, path)[0]
            if J < seen[0]:
                seen[:] = J, x.copy()
            return J
        x0 = np.array([m0[i][j] for i, j in idx])
        try:
            s = minimize(cost, x0, method="Nelder-Mead", options=dict(maxfev=self.maxfev, xatol=1e-3, fatol=np.radians(0.01),
                         initial_simplex=x0 + np.vstack([np.zeros(len(x0)), 0.1 * np.eye(len(x0))])))
        except _Stop:
            return (move(seen[1]), seen[0]) if seen[1] is not None else (m0, np.inf)
        return move(s.x), s.fun

    def choose(self, Y0, w, cap=None):
        """次の動き。None なら idle 秒待つ。それ以外は (経路, 予測の回転, 円錐, 予測の途中のずれの最大)
        cap: この 1 回だけ使う途中のずれの上限 [rad]（届く直前。段階 51）"""
        if cap is not None:
            old, self.cap = self.cap, cap
            try:
                return self.choose(Y0, w)
            finally:
                self.cap = old
        until = np.inf if self.budget is None else time.perf_counter() + self.budget
        w = np.asarray(w, float); order, J = self.top(Y0, w, max(self.n_refine, 1))
        tau = np.linspace(0, self.idle, 6); wait = angle(qmul(Y0.as_quat(), expq(w, tau)))
        J_wait = self.J(wait.max(), wait[-1])
        if self.cap is not None:       # cap あり: これまでの保ち方と同じく、待った後も合格の線の中なら待つ
            J_wait = -np.inf if wait.max() < self.tol else np.inf
        best, bestJ = self.moves[order[0]], J[0]
        for k in order[:self.n_refine]:       # 良い候補の形を連続に調整する（衝突しないものだけ使う）
            if bestJ < self.good or time.perf_counter() > until:
                break
            m, Jm = self._refine(Y0, w, self.moves[k], until)      # 段階 49 では until を渡し忘れ、上限が候補の間でしか効かなかった（F274）
            if Jm < bestJ and self.p.b.allowed(self.p.path(m)):
                best, bestJ = m, Jm
        if J_wait <= bestJ:
            return None
        path = self.p.path(best); _, pk, end = self.path_score(Y0, w, path)
        return path, Rotation.from_quat(end), best, float(pk)


def keep(keeper, plant, R_target, sec, sense=None):
    """sec 秒のあいだ R_target を保つ。戻り値: 記録の辞書（周の数、予測と動いた結果の差 [°]、予測した途中のずれ [°]）"""
    sense = sense or (lambda R: R); t0 = plant.d.time; pred, peaks, waits = [], [], 0
    while plant.d.time - t0 < sec - 1e-9:
        Rb = sense(plant.R); w = plant.d.qvel[3:6].copy()
        c = keeper.choose(R_target.inv() * Rb, w)
        if c is None:
            plant.hold(keeper.idle); waits += 1; continue
        path, Rp, mv, pk = c; before = plant.R
        plant.follow(path, keeper.rate); plant.hold(keeper.settle)
        pred.append(np.degrees(((before * Rp).inv() * plant.R).magnitude())); peaks.append(np.degrees(pk))
    return dict(hold_cycles=len(pred), waits=waits, hold_pred=pred, hold_peak=peaks)
