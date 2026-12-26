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

import json
import threading
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ambac.field import attitude as A
from ambac.field.attitude_corridor import Corridor
from ambac.field.attitude_hold import Keeper, angle, expq, qmul
from ambac.field.attitude_plan import Planner
from ambac.field.attitude_shapes import LimbBody, ShapeCorridor, scale_fourier
from ambac.frames import error_body

import ambac  # noqa: E402

CACHE = Path(ambac.__file__).resolve().parents[2] / "data" / "field41" / "cache"   # 候補の表（git に入れていない。なければ作る）
# ノードは install/ に写した先から動くので、このファイルの場所ではなく、リポジトリの src/ambac から辿る


SPIN = np.radians(0.02)     # これより遅い回転は、残っていないとみなす [rad/s]
MOVING = ("to_home", "follow", "hold_follow")


def shape_plan(corridor, cache=CACHE):
    """段階 45 の KC：円錐に、最適化した自由な形と両腕の組を足した計画（肘なし、道筋の上限つき）。sims/field45_arm_shapes.py の plan_of("KC") と同じ候補"""
    d = Path(cache).parents[1] / "field45"; robot, nj = "space_arm2", 2
    get = lambda name, tails: [r["x"] for t in tails for r in json.loads((d / f"{name}{t}.json").read_text(encoding="utf-8")) if r["robot"] == robot and r["x"]]
    xs, ps = get("loops", ("", "_swing5")), get("pairs", ("", "_swing5", "_path4")); scales = (1.0, 0.7, 0.45, 0.25)
    return ShapeCorridor(LimbBody(robot), corridor, cache=d / "cache", shapes=("cone", "free"), free=(nj, [scale_fourier(x, nj, a) for x in xs for a in scales]),
                         pair_moves=(nj, [(scale_fourier(a, nj, k), scale_fourier(b, nj, k)) for a, b in ps for k in scales]))


RESEND = 2.0     # 経路が終わるはずの時刻から、終わった知らせをこれだけ待って送り直す [s]


class BiasFilter:
    """姿勢とジャイロから、姿勢・ジャイロの一定の偏りを推定する（誤差を回転ベクトルで持つカルマンフィルタ）.

    3 軸の雑音は同じ大きさとみなし、分散は 1 軸分の 2×2 だけを持つ。姿勢の測定には偏りがないとする。
    att・gyro: 姿勢と角速度の雑音（標準偏差、度と度/秒）、walk: 偏りのゆっくりした変化（度/秒/√秒）、bias0: 始めの偏りの見当（度/秒）
    """
    def __init__(self, att=0.2, gyro=0.02, walk=0.001, bias0=0.5):
        self.r, self.g, self.k, self.b0 = np.radians([att, gyro, walk, bias0]) ** 2; self.reset()

    def reset(self):
        self.t = None; self.b = np.zeros(3); self.P = np.diag([self.r, self.b0])

    def update(self, t, R, w):
        w = np.asarray(w, float)
        if self.t is not None and t == self.t:
            return self.R, self.w - self.b
        if self.t is None or not 0 < t - self.t <= 0.1:       # 間が空いたとき・時刻が戻ったときは、測った姿勢から始め直す（偏りは残す）
            self.t, self.R, self.w = t, R, w; self.P = np.diag([self.r, self.P[1, 1]])
            return R, w - self.b
        dt = t - self.t; F = np.array([[1.0, -dt], [0.0, 1.0]])
        pred = self.R * Rotation.from_rotvec(((self.w + w) / 2 - self.b) * dt)
        P = F @ self.P @ F.T + np.diag([self.g * dt * dt, self.k * dt]); K = P[:, 0] / (P[0, 0] + self.r)
        e = (pred.inv() * R).as_rotvec()
        self.R = pred * Rotation.from_rotvec(K[0] * e); self.b = self.b + K[1] * e
        self.P = P - np.outer(K, P[0]); self.t, self.w = t, w
        return self.R, w - self.b


class AttitudeController:
    def __init__(self, robot="space_arm2", corridor_deg=5.0, rate=3.0, settle=0.3, tol_deg=0.5, max_cycles=150, cache=CACHE, threaded=True,
                 ahead=False, accept_deg=1.0, final_deg=3.0, whole=False,
                 shapes=False, fast=False, blend=1.0, hold=False, cap_deg=3.5, hold_accept_deg=0.4, virtual=False, gyro_bias=False, hold_budget=None, hold_good_deg=0.1, hold_exact=False, close_deg=0.0, reach_exact=False):
        """corridor_deg: 道筋からの外れの上限 [deg]。0 以下なら制限なし（段階 41 の 2 周先＋両腕）。
        threaded: 計画を別スレッドで計算する（False なら update の中で計算し終えるまで戻らない。試験用）
        ahead: 1 周を動かしている間に、予測した終わりの姿勢から次の 1 周を計画しておく（段階 44、F255 の対策。threaded のときだけ）。
        accept_deg: 測った姿勢が予測からこれ以内なら、先に計画しておいた 1 周を使う。超えたら測った姿勢から計画し直す。
        final_deg: 先に計画しておいた 1 周の後の残りがこれ未満（届かせる最後の 1 周）なら、測った姿勢から計画し直す。
        1 周の予測は 0.2〜0.5° ずれる（合格の線 0.5° と同じくらい）ので、最後の 1 周だけは測ってから選ぶ
        shapes: 段階 45 の新しい腕の動かし方も候補に入れる（docs/46 の KC）
        fast: 届く直前の形の微調整を、傾きを使う速い方法で行う（段階 47、docs/48）
        blend: 姿勢の雑音をならす強さ。前の姿勢をジャイロで進め、測った姿勢との差の blend 倍だけ直す（1 なら測った姿勢をそのまま使う。docs/48 の F270）
        hold: 届いた後、回転が残っていても向きを保つ（段階 44 の Keeper、docs/45）。cap_deg: 保つ 1 周の途中のずれの上限。
        hold_accept_deg: 先に計画しておいた保つ 1 周を、測った姿勢が予測からこれ以内なら使う
        gyro_bias: 姿勢のならしに、ジャイロの一定の偏りも推定するカルマンフィルタを使う（段階 49、docs/50）。blend の代わりになり、角速度からも偏りを引く
        hold_budget: 保つ 1 周の計画に使う時間の上限の目安 [s]。過ぎたら、そこまでで一番良い周を使う（段階 49、docs/50 の F273）。None なら上限なし
        hold_good_deg: 上限があるとき、終わりのずれがこれより小さい周が見つかれば、そこでやめる
        hold_exact: 保つ 1 周の予測に、腕の形で変わる流れの速さと、関節のサーボの遅れを入れる（段階 50、docs/51 の F275）
        close_deg: 残りがこれより小さくなったら、届くまでの残りも保つ計画（Keeper）に任せる（段階 51、docs/52 の F276）。0 なら使わない。hold のときだけ。
        使うときは、届くまでの 1 周も「動き出す時刻」を先に決めて計画し、その時刻まで待つ。形の微調整はしない（最後は保つ計画が合わせる）
        reach_exact: 届くまでの 1 周を選ぶとき、残っている回転で流れる分とサーボの遅れを、道筋からの外れの見積もりに入れる（段階 52、docs/53 の F277）。close_deg と hold_exact も使うときだけ
        virtual: 試験用。計画はその場で計算し、かかった時間の virtual 倍だけシミュレーションの時刻で待つ（実時間より速く回せる。1 = 実際と同じ、2 = 2 倍遅い PC）"""
        b = A.Body(robot)
        cone = Corridor(b, np.radians(corridor_deg), cache=cache) if corridor_deg > 0 else Planner(b, cache=cache)
        if shapes and (robot != "space_arm2" or corridor_deg <= 0):
            raise ValueError("新しい腕の動かし方（shapes）は、space_arm2 で道筋の上限があるときだけ使える")
        self.plan = shape_plan(np.radians(corridor_deg), cache) if shapes else cone
        self.plan.fast = fast; self.blend = blend; self._est = None; self.kf = BiasFilter() if gyro_bias else None
        self.keeper = Keeper(cone, rate=rate, settle=settle, cap=np.radians(cap_deg), tol=np.radians(tol_deg), cache=cache,
                             budget=hold_budget / (float(virtual) or 1.0) if hold_budget else None, good=np.radians(hold_good_deg) if hold_budget else 0.0, exact=hold_exact) if hold else None     # 保つ候補は段階 44 と同じ円錐
        self.hold_accept, self.virtual, self._now = np.radians(hold_accept_deg), virtual, 0.0
        if reach_exact and hold and hold_exact and close_deg:
            self.plan.exact = self.keeper._exact
            if hasattr(self.plan, "fractions"):
                self.plan.fractions()          # 初回は 2 秒かかるので、動き出す前に作っておく
        self.close = np.radians(close_deg) if hold else 0.0; self._closing = False
        self._hjob = None; self._retry = 0; self._new = False; self.hold_cycles = 0; self.hold_times = []; self.hold_miss = []; self._lat = 0.2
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
        self.target = R_target; self.cycles = 0; self._begun = False; self._next = None; self._pred = None; self._hjob = None; self._retry = 0; self._closing = False
        if self.state in ("idle", "done", "failed", "hold", "closing"):
            self.state = "home"
        elif self.state in ("hold_follow", "hold_settle"):
            self._new = True          # 保つ 1 周を最後までたどってから

    def error_deg(self, R_now):
        return float(np.degrees(np.linalg.norm(error_body(R_now, self.target)))) if self.target is not None else float("nan")

    def update(self, t, R_now, w_body, q_now):
        """t: シミュレーションの時刻 [s]、R_now: 胴体の姿勢（世界座標の Rotation）、w_body: 胴体の角速度（胴体座標）、q_now: 関節角。
        戻り値: 関節の目標角（関節の並びは self.joints）か None（指令を変えない）"""
        q_now = np.asarray(q_now, float); self._now = t; R_now, w_body = self._smooth(t, R_now, np.asarray(w_body, float))
        if self.state == "home":          # 計画は home から始まるので、まず腕を home へ運ぶ
            self._start_path(t, np.linspace(q_now, self.home, 25)); self.state = "to_home"
        ended = "hold_settle" if self.state == "hold_follow" or (self._closing and self.state == "follow") else "settle"
        if self.whole and self.state in MOVING:
            if self._fin is None:
                if t - self._t0 > self._T + RESEND or t < self._t0 - 0.5:      # 届いていないか、シミュレーションが始めに戻った。同じ番号で送り直す
                    self._out = self._sampled(); self._t0 = t; self.resent += 1
                return self._q_hold
            self.state, self._t0 = ended, self._fin
        elif self.state in MOVING:
            q = self._along(t)
            if q is not None:
                return q
            self.state, self._t0 = ended, t
            return self._q_hold
        if self.state in ("done", "hold", "hold_settle", "closing") and self.keeper is not None:
            return self._hold(t, R_now, np.asarray(w_body, float))
        if self.close and self.state in ("settle", "measure", "planning"):
            return self._reach(t, R_now, np.asarray(w_body, float))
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
            if self._next is not None and miss < self.accept and not self._ready(self._next):
                self._job = self._next; self._job["check"] = True      # 計算が終わってから、最後の 1 周かどうかを見る
                self._job["R"] = R_now
            elif self._next is not None and miss < self.accept and self._ahead_ok(self._next, R_now):
                self._job = self._next; self._job["R"] = R_now; self.used_ahead += 1     # 予測どおり。次の予測は、測った姿勢から
            else:
                w = np.asarray(w_body, float); w = w if np.linalg.norm(w) > SPIN else None; R = R_now
                if w is not None and self.threaded:          # 計画している間に流れる分を見込む
                    R = R_now * Rotation.from_rotvec(w * self._lat); e = error_body(R, self.target)
                self._job = self._new_job(e, w, R); self._job["fresh"] = True
            self._next = None; self.state = "planning"
        if self.state == "planning":
            if not self._job["started"]:
                if self._busy is not None and not self._ready(self._busy):     # 計画の部品は 1 つのスレッドでしか使えない
                    return self._q_hold
                self._start(self._job)
            if not self._ready(self._job):
                return self._q_hold
            if self._job.pop("check", False):
                if self._ahead_ok(self._job, self._job["R"]):
                    self.used_ahead += 1
                else:          # 最後の 1 周なので、測った姿勢から計画し直す（計画の部品は空いている）
                    self._job = self._new_job(error_body(self._job["R"], self.target), self._job["w"], self._job["R"]); self._start(self._job)
                    if not self._ready(self._job):
                        return self._q_hold
            out = self._job["out"]
            if out is None:
                self.state = "failed"; self.message = "これ以上減らせない"
                return None
            if self._job.get("fresh"):
                self._lat = 0.5 * (self._lat + self._job["took"])
            self.cycles += 1; self._start_path(t, out[0]); self.state = "follow"
            self._pred = self._job["R"] * out[1]          # この 1 周の後の姿勢の予測（世界座標）
            if self.ahead:
                e2 = error_body(self._pred, self.target)
                if np.linalg.norm(e2) >= self.tol:
                    w = self._job["w"]; self._next = self._new_job(e2, None if w is None else out[1].inv().apply(w), self._pred); self._start(self._next)
            return self._along(t)
        return None

    def take_path(self):
        """まだ送っていない経路 (番号, 時刻 [s] の列, 関節角の列)。なければ None"""
        out, self._out = self._out, None
        return out

    def finished(self, key, t):
        """番号 key の経路を、時刻 t に終えた（何度知らせてもよい）"""
        if self.whole and key == self._key and self.state in MOVING:
            self._fin = t

    # ---- 届くまで（段階 51。close_deg を使うとき） ----
    def _reach_job(self, t_start, R, w):
        """時刻 t_start に姿勢 R・角速度 w のはずのときの、届くまでの 1 周"""
        e = error_body(R, self.target); w1 = w if np.linalg.norm(w) > SPIN else None
        self._next = dict(t=t_start, R=R, w=w, out=None, started=False, done=threading.Event(), fn=lambda: self.plan.choose(e, w1, self.rate, self.settle, near=0.0), reach=True)

    def _reach(self, t, R, w):
        if self.state == "settle" and t - self._t0 < self.settle - 1e-9:
            return self._q_hold
        self.state = "planning"; lat = 1.1 * max(self.plan_times[-3:] or [0.2])
        if not self._begun and hasattr(self.plan, "begin"):
            self.plan.begin(R, self.target); self._begun = True
        if self._next is None:
            if np.linalg.norm(error_body(R, self.target)) < self.close:
                self._closing = True; self.state = "closing"; return self._hold(t, R, w)
            if self.cycles >= self.max_cycles:
                self.state = "failed"; self.message = f"周の上限（{self.max_cycles}）"; return None
            self._reach_job(t + lat, R * Rotation.from_rotvec(w * lat), w)
        j = self._next
        if not j["started"]:
            if self._busy is not None and not self._ready(self._busy):
                return self._q_hold
            self._start(j)
        if not self._ready(j) or t < j["t"] - 1e-9:
            return self._q_hold
        self._next = None; miss = (j["R"].inv() * R).magnitude(); self.pred_err.append(float(np.degrees(miss)))
        if miss > self.accept and self._retry < 2:       # 予測と違うので、測った姿勢から計画し直す
            self._retry += 1; return self._q_hold
        self._retry = 0; path, turn = j["out"][:2]; self.cycles += 1; self._start_path(t, path); self.state = "follow"
        R2, w2, t2 = R * turn, turn.inv().apply(w), t + self._T + self.settle       # 動いている間に、次の 1 周を計画しておく
        if np.linalg.norm(error_body(R2, self.target)) < self.close:
            self._closing = True; self._hold_job(t2, R2, w2); self._start(self._hjob)
        else:
            wait = max(lat - self._T - self.settle, 0.0); self._reach_job(t2 + wait, R2 * Rotation.from_rotvec(w2 * wait), w2); self._start(self._next)
        return self._along(t)

    # ---- 保つ（段階 44 の Keeper を、計画の時間を先回りして使う） ----
    def _cross(self, R, w, horizon=5.0):
        """腕を止めたままで、目標とのずれが合格の線を超えるまでの時間 [s]。horizon までに超えなければ inf"""
        tau = np.arange(0.0, horizon, 0.05); a = angle(qmul((self.target.inv() * R).as_quat(), expq(w, tau))); k = np.nonzero(a > self.tol)[0]
        return float(tau[k[0]]) if len(k) else np.inf

    def _hold_job(self, t_start, R, w):
        """時刻 t_start に姿勢 R・角速度 w のはずのときの 1 周を計画し始める"""
        Y = self.target.inv() * R; cap = max(self.keeper.cap, Y.magnitude() + np.radians(0.5)) if self._closing else None      # 届く前は、今のずれより外へ行かなければよい
        self._hjob = dict(t=t_start, R=R, w=w, out=None, started=False, done=threading.Event(), fn=lambda: self.keeper.choose(Y, w, cap))

    def _hold(self, t, R, w):
        if self.state == "hold_settle":
            if t - self._t0 < self.settle - 1e-9:
                return self._q_hold
            if self._new:
                self._new = False; self.state = "home"; return self._q_hold
        if self._closing:
            e = np.linalg.norm(error_body(R, self.target))
            if e < self.tol:
                self._closing = False; self.message = f"届いた（{self.cycles} 周、残り {np.degrees(e):.2f}°）"
            elif self.cycles >= self.max_cycles:
                self.state = "failed"; self.message = f"周の上限（{self.max_cycles}）"; return None
            elif e > 1.5 * self.close:       # 流されて遠くなった。届くまでの動きへ戻る
                self._closing = False; self._hjob = None; self._next = None; self.state = "measure"; return self._q_hold
        self.state = "closing" if self._closing else "hold"; w = w if np.linalg.norm(w) > SPIN else np.zeros(3); lat = np.median(self.hold_times[-5:]) if self.hold_times else 1.0
        if self._hjob is None:
            tc = self._cross(R, w)
            if tc > lat + 0.1:           # まだ待てる
                return self._q_hold
            ahead = max(tc, lat); self._hold_job(t + ahead, R * Rotation.from_rotvec(w * ahead), w)
        j = self._hjob
        if not j["started"]:
            if self._busy is not None and not self._ready(self._busy):
                return self._q_hold
            self._start(j)
        if not self._ready(j) or t < j["t"] - 1e-9:
            return self._q_hold
        self._hjob = None; miss = (j["R"].inv() * R).magnitude()
        if j["out"] is None or (miss > self.hold_accept and self._retry < 2):       # 予測と違うので、測った姿勢から計画し直す
            self._retry += 1; return self._q_hold
        self._retry = 0; self.hold_miss.append(float(np.degrees(miss))); path, turn = j["out"][:2]
        self._start_path(t, path); self.state = "hold_follow"
        if self._closing:
            self.cycles += 1
        else:
            self.hold_cycles += 1
        R2, w2, t2 = R * turn, turn.inv().apply(w), t + self._T + self.settle; tc = self._cross(R2, w2)
        if tc < 3.0:                     # 動いている間に、次に線を超えるときの 1 周を計画しておく
            self._hold_job(t2 + tc, R2 * Rotation.from_rotvec(w2 * tc), w2); self._start(self._hjob)
        return self._along(t)

    # ---- 中 ----
    def _smooth(self, t, R, w):
        if self.kf is not None:
            return self.kf.update(t, R, w)
        if self.blend >= 1.0:
            return R, w
        if self._est is not None and 0 <= t - self._est[0] <= 0.1:       # 間が空いたとき・時刻が戻ったときは、測った姿勢から始め直す
            t0, R0, w0 = self._est
            if t == t0:
                return R0, w0
            P = R0 * Rotation.from_rotvec((w0 + w) / 2 * (t - t0)); R = P * Rotation.from_rotvec(self.blend * (P.inv() * R).as_rotvec())
        self._est = (t, R, w)
        return R, w

    def _ready(self, job):
        return job["done"].is_set() and (not self.virtual or self._now >= job["t0"] + job["took"])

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
        job["started"] = True; self._busy = job; job["t0"] = self._now
        if self.threaded and not self.virtual:
            threading.Thread(target=self._compute, args=(job,), daemon=True).start()
        else:
            self._compute(job)

    def _compute(self, job):
        t = time.perf_counter()
        try:
            job["out"] = job["fn"]() if "fn" in job else self.plan.choose(job["e"], job["w"], self.rate, self.settle)
        finally:
            job["took"] = (time.perf_counter() - t) * (float(self.virtual) or 1.0); (self.hold_times if "fn" in job and "reach" not in job else self.plan_times).append(job["took"]); job["done"].set()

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
