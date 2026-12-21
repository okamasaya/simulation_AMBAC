"""宇宙の姿勢制御を、測った姿勢から 1 周ずつ計画して動かす（段階 43。ROS 2 に依存しない核）.

attitude_node（ROS 2）と、ROS なしの試験（tools/attitude_rt.py）の両方から使う。
段階 40〜42 の slew と同じ流れ：測る → 1 周を選ぶ → 関節を経路どおりに動かす → 落ち着くまで待つ → 測る。
違いは、計画を別のスレッドで計算すること。計算の間もシミュレーションは止まらず、腕は止めたまま待つ。

    c = AttitudeController(robot="space_arm2", corridor_deg=5)
    c.set_target(R_target)                       # scipy の Rotation（世界座標）
    q_cmd = c.update(t, R_now, w_body, q_now)    # 毎回呼ぶ。関節の目標角（なければ None）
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


class AttitudeController:
    def __init__(self, robot="space_arm2", corridor_deg=5.0, rate=3.0, settle=0.3, tol_deg=0.5, max_cycles=150, cache=CACHE, threaded=True):
        """corridor_deg: 道筋からの外れの上限 [deg]。0 以下なら制限なし（段階 41 の 2 周先＋両腕）。
        threaded: 計画を別スレッドで計算する（False なら update の中で計算し終えるまで戻らない。試験用）"""
        b = A.Body(robot)
        self.plan = Corridor(b, np.radians(corridor_deg), cache=cache) if corridor_deg > 0 else Planner(b, cache=cache)
        self.joints, self.home = b.joints, self.plan.home
        self.rate, self.settle, self.tol, self.max_cycles, self.threaded = rate, settle, np.radians(tol_deg), max_cycles, threaded
        self.target = None; self.state = "idle"; self.cycles = 0; self.plan_times = []
        self._job = None; self._path = None; self._t0 = 0.0; self._T = 0.0; self._q_hold = None; self.message = "目標なし"

    # ---- 外から ----
    def set_target(self, R_target):
        """新しい目標。動いている 1 周は最後までたどり、その後に新しい目標で計画し直す"""
        self.target = R_target; self.cycles = 0; self._begun = False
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
        if self.state in ("to_home", "follow"):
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
            w = np.asarray(w_body, float)
            self._job = dict(e=e, w=w if np.linalg.norm(w) > np.radians(0.02) else None, out=None, done=threading.Event())
            if self.threaded:
                threading.Thread(target=self._compute, args=(self._job,), daemon=True).start()
            else:
                self._compute(self._job)
            self.state = "planning"
        if self.state == "planning":
            if not self._job["done"].is_set():
                return self._q_hold
            out = self._job["out"]
            if out is None:
                self.state = "failed"; self.message = "これ以上減らせない"
                return None
            self.cycles += 1; self._start_path(t, out[0]); self.state = "follow"
            return self._along(t)
        return None

    # ---- 中 ----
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

    def _along(self, t):
        if t - self._t0 >= self._T:
            return None
        x = self._s[-1] * A.smooth((t - self._t0) / self._T); p, s, k = self._path, self._s, self._keep
        return np.array([np.interp(x, s[k], p[k, j]) for j in range(p.shape[1])])
