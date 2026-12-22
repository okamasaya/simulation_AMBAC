"""サーボの遅れを、1 周ごとの予測に入れる（段階 45 の追記 6、docs/46.13）.

46.12 で、1 周ごとの予測の誤差はほぼすべて関節の位置サーボの遅れだと分かった（関節は経路から少し遅れてついていく）。
遅れは決まった向きに出るので、候補の 1 周ごとに一度、休みの姿勢・回転なしから MuJoCo で動かし、
模型で回した向きとの差 C = R_模型⁻¹ R_MuJoCo を表にしておく。計画は R_模型 · C を予測に使う。
終わりの微調整で形を少し変えた 1 周には、元にした候補の C をそのまま使う。
表は関節の速さ（rate）と静止の時間（settle）ごとに作り直す。
"""
from __future__ import annotations

import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import attitude as A


def _one(args):
    robot, home, path, rate, settle = args
    pl = A.Plant(robot, home); pl.follow(path, rate); pl.hold(settle)
    return pl.R.as_quat()


def lag_table(plan, rate=3.0, settle=0.3, cache=None, procs=6, log=None):
    """候補ごとの補正（四元数 xyzw の配列、候補の順）。cache があれば lag_<key>.npy に残す"""
    robot = plan.b.robot; paths = [plan.path(m) for m in plan.moves]
    key = hashlib.sha1(json.dumps([robot, list(map(float, plan.home)), rate, settle], sort_keys=True).encode()
                       + np.concatenate([p.ravel() for p in paths]).round(9).tobytes()).hexdigest()[:12]
    f = Path(cache) / f"lag_{key}.npy" if cache else None
    if f and f.exists():
        return np.load(f)
    jobs = [(robot, np.asarray(plan.home), p, rate, settle) for p in paths]; out = []
    with Pool(procs) as pool:
        for n, q in enumerate(pool.imap(_one, jobs, chunksize=8)):
            out.append(q)
            if log and n % 500 == 0:
                log(f"{n}/{len(jobs)}")
    C = (plan.turns.inv() * Rotation.from_quat(np.array(out))).as_quat()
    if f:
        f.parent.mkdir(parents=True, exist_ok=True); np.save(f, C)
    return C


def apply_lag(plan, C):
    """計画の候補の回転に補正を掛ける（2 周先の読みも、終わりの微調整も、補正した予測を使う）"""
    plan.lag = Rotation.from_quat(C); plan.turns = plan.turns * plan.lag
    return plan
