"""宇宙の姿勢制御を、測った姿勢から 1 周ずつ計画して動かす（段階 43。ROS 2 に依存しない核）.

attitude_node（ROS 2）と、ROS なしの試験（tools/attitude_rt.py）の両方から使う。
段階 40〜42 の slew と同じ流れ：測る → 1 周を選ぶ → 関節を経路どおりに動かす → 落ち着くまで待つ → 測る。
違いは、計画を別のスレッドで計算すること。計算の間もシミュレーションは止まらず、腕は止めたまま待つ。

    c = AttitudeController(robot="space_arm2", corridor_deg=5)
    c.set_target(R_target)                       # scipy の Rotation（世界座標）
    q_cmd = c.update(t, R_now, w_body, q_now)    # 毎回呼ぶ。関節の目標角（なければ None）

whole=True なら、関節角を毎回返す代わりに、1 周の経路をまとめて渡す（指令の途切れで経路の形が崩れないように。docs/44 の F267）。
    c.update(...); job = c.take_path()           # 送る経路があれば (番号, 時刻の列, 関節角の列)
    c.finished(番号, 終わった時刻)                # たどる側から知らせる。落ち着くのを待つ時間は、この時刻から数える
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ambac.field import attitude as A
from ambac.field.attitude_corridor import Corridor
from ambac.field.attitude_plan import Planner
from ambac.frames import error_body

import ambac  # noqa: E402

CACHE = Path(ambac.__file__).resolve().parents[2] / "data" / "field41" / "cache"   # 候補の表（git に入れていない。なければ作る）
# ノードは install/ に写した先から動くので、このファイルの場所ではなく、リポジトリの src/ambac から辿る


RESEND = 2.0     # 経路が終わるはずの時刻から、終わった知らせをこれだけ待って送り直す [s]


class AttitudeController:
    def __init__(self, robot="space_arm2", corridor_deg=5.0, rate=3.0, settle=0.3, tol_deg=0.5, max_cycles=150, cache=CACHE, threaded=True,
                 ahead=False, accept_deg=1.0, final_deg=3.0, whole=False):
        """corridor_deg: 道筋からの外れの上限 [deg]。0 以下なら制限なし（段階 41 の 2 周先＋両腕）。
        threaded: 計画を別スレッドで計算する（False なら update の中で計算し終えるまで戻らない。試験用）
        ahead: 1 周を動かしている間に、予測した終わりの姿勢から次の 1 周を計画しておく（段階 44、F255 の対策。threaded のときだけ）。
        accept_deg: 測った姿勢が予測からこれ以内なら、先に計画しておいた 1 周を使う。超えたら測った姿勢から計画し直す。
        final_deg: 先に計画しておいた 1 周の後の残りがこれ未満（届かせる最後の 1 周）なら、測った姿勢から計画し直す。
        1 周の予測は 0.2〜0.5° ずれる（合格の線 0.5° と同じくらい）ので、最後の 1 周だけは測ってから選ぶ"""
        b = A.Body(robot)
        self.plan = Corridor(b, np.radians(corridor_deg), cache=cache) if corridor_deg > 0 else Planner(b, cache=cache)
        self.joints, self.home = b.joints, self.plan.home
        self.rate, self.settle, self.tol, self.max_cycles, self.threaded = rate, settle, np.radians(tol_deg), max_cycles, threaded
        self.ahead, self.accept, self.final = ahead and threaded, np.radians(accept_deg), np.radians(final_deg)
        self.pred_err = []; self.used_ahead = 0; self._pred = None; self._next = None; self._busy = None
        self.target = None; self.state = "idle"; self.cycles = 0; self.plan_times = []
        self.whole, self._key, self._out, self._fin, self.resent = whole, 0, None, None, 0
        self._job = None; self._path = None; self._t0 = 0.0; self._T = 0.0; self._q_hold = None; self.message = "目標なし"

    # ---- 外から ----
    def set_target(self, R_target):
        """新しい目標。動いている 1 周は最後までたどり、その後に新しい目標で計画し直す"""
        self.target = R_target; self.cycles = 0; self._begun = False; self._next = None; self._pred = None
        if self.state in ("idle", "done", "failed"):
            self.state = "home"

    def error_deg(self, R_now):
        return float(np.degrees(np.linalg.norm(error_body(R_now, self.target)))) if self.target is not None else float("nan")

    def update(self, t, R_now, w_body, q_now):
        """t: シミュレーションの時刻 [s]、R_now: 胴体の姿勢（世界座標の Rotation）、w_body: 胴体の角速度（胴体座標）、q_now: 関節角。
        戻り値: 関節の目標角（関節の並びは self.joints）か None（指令を変えない）"""
        q_now = np.asarray(q_now, float)
        if self.state == "home":          # 計画は home から始まるので、まず腕を home へ運ぶ
            self._start_path(t, np.linspace(q_now, self.home, 25)); self.state = "to_home"
        if self.whole and self.state in ("to_home", "follow"):
            if self._fin is None:
                if t - self._t0 > self._T + RESEND or t < self._t0 - 0.5:      # 届いていないか、シミュレーションが始めに戻った。同じ番号で送り直す
                    self._out = self._sampled(); self._t0 = t; self.resent += 1
                return self._q_hold
            self.state, self._t0 = "settle", self._fin
        elif self.state in ("to_home", "follow"):
            q = self._along(t)
            if q is not None:
                return q
            self.state, self._t0 = "settle", t
            return self._q_hold
        if self.state == "settle":
            if t - self._t0 < self.settle - 1e-9:
                return self._q_hold
            self.state = "measure"
        if self.state == "measure":
            e = error_body(R_now, self.target)
            if np.linalg.norm(e) < self.tol:
                self.state = "done"; self.message = f"届いた（{self.cycles} 周、残り {np.degrees(np.linalg.norm(e)):.2f}°）"
                return None
            if self.cycles >= self.max_cycles:
                self.state = "failed"; self.message = f"周の上限（{self.max_cycles}）"
                return None
            if not self._begun and hasattr(self.plan, "begin"):
                self.plan.begin(R_now, self.target); self._begun = True
            miss = (self._pred.inv() * R_now).magnitude() if self._pred is not None else np.inf
            if self._pred is not None:
                self.pred_err.append(float(np.degrees(miss)))
            if self._next is not None and miss < self.accept and not self._next["done"].is_set():
                self._job = self._next; self._job["check"] = True      # 計算が終わってから、最後の 1 周かどうかを見る
                self._job["R"] = R_now
            elif self._next is not None and miss < self.accept and self._ahead_ok(self._next, R_now):
                self._job = self._next; self._job["R"] = R_now; self.used_ahead += 1     # 予測どおり。次の予測は、測った姿勢から
            else:
                w = np.asarray(w_body, float)
                self._job = self._new_job(e, w if np.linalg.norm(w) > np.radians(0.02) else None, R_now)
            self._next = None; self.state = "planning"
        if self.state == "planning":
            if not self._job["started"]:
                if self._busy is not None and not self._busy["done"].is_set():     # 計画の部品は 1 つのスレッドでしか使えない
                    return self._q_hold
                self._start(self._job)
            if not self._job["done"].is_set():
                return self._q_hold
            if self._job.pop("check", False):
                if self._ahead_ok(self._job, self._job["R"]):
                    self.used_ahead += 1
                else:          # 最後の 1 周なので、測った姿勢から計画し直す（計画の部品は空いている）
                    self._job = self._new_job(error_body(self._job["R"], self.target), None, self._job["R"]); self._start(self._job)
                    if not self._job["done"].is_set():
                        return self._q_hold
            out = self._job["out"]
            if out is None:
                self.state = "failed"; self.message = "これ以上減らせない"
                return None
            self.cycles += 1; self._start_path(t, out[0]); self.state = "follow"
            self._pred = self._job["R"] * out[1]          # この 1 周の後の姿勢の予測（世界座標）
            if self.ahead:
                e2 = error_body(self._pred, self.target)
                if np.linalg.norm(e2) >= self.tol:
                    self._next = self._new_job(e2, None, self._pred); self._start(self._next)
            return self._along(t)
        return None

    def take_path(self):
        """まだ送っていない経路 (番号, 時刻 [s] の列, 関節角の列)。なければ None"""
        out, self._out = self._out, None
        return out

    def finished(self, key, t):
        """番号 key の経路を、時刻 t に終えた（何度知らせてもよい）"""
        if self.whole and key == self._key and self.state in ("to_home", "follow"):
            self._fin = t

    # ---- 中 ----
    def _sampled(self):
        """今の経路を 10 ms ごとの点にする（毎回 1 点ずつ送る場合と同じ時間の付け方）"""
        n = max(int(np.ceil(self._T / 0.01)), 1); tt = np.linspace(0.0, max(self._T, 0.01), n + 1)
        q = np.array([self._along(self._t0 + x) if x < self._T else None for x in tt[:-1]] + [None], dtype=object)
        return self._key, tt, np.array([self._q_hold if x is None else x for x in q], float)

    def _ahead_ok(self, job, R_now):
        """先に計画しておいた 1 周を使ってよいか（計算が終わっていること。最後の 1 周ではないこと）"""
        out = job["out"]
        return out is not None and np.linalg.norm(error_body(R_now * out[1], self.target)) >= self.final

    def _new_job(self, e, w, R):
        return dict(e=e, w=w, R=R, out=None, started=False, done=threading.Event())

    def _start(self, job):
        job["started"] = True; self._busy = job
        if self.threaded:
            threading.Thread(target=self._compute, args=(job,), daemon=True).start()
        else:
            self._compute(job)

    def _compute(self, job):
        t = time.perf_counter()
        try:
            job["out"] = self.plan.choose(job["e"], job["w"], self.rate, self.settle)
        finally:
            self.plan_times.append(time.perf_counter() - t); job["done"].set()

    def _start_path(self, t, path):
        """Plant.follow と同じ時間の付け方（関節の速さの最大が rate、始めと終わりは止まる）"""
        s = np.r_[0, np.cumsum(np.abs(np.diff(path, axis=0)).max(1))]; keep = np.r_[True, np.diff(s) > 1e-12]
        self._path, self._s, self._keep = path, s, keep; self._t0, self._T = t, 1.875 * s[-1] / self.rate; self._q_hold = path[-1].copy()
        if self.whole:
            self._key += 1; self._fin = None; self._out = self._sampled()

    def _along(self, t):
        if t - self._t0 >= self._T:
            return None
        x = self._s[-1] * A.smooth((t - self._t0) / self._T); p, s, k = self._path, self._s, self._keep
        return np.array([np.interp(x, s[k], p[k, j]) for j in range(p.shape[1])])
