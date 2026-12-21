"""Field43: 姿勢の計画を軽くする（段階 43）. 段階 42 と同じ 7 つの計画・24 通りの目標を回し直し、結果が変わらず速くなったかを見る.

変えたのは計算の仕方だけ（docs/44）：胴体の回転を四元数のまま掛ける、M をまとめて解く、2 周先の比較で勝てない候補を飛ばす。
合格の基準（回す前に決めた）：
  1. 7 つの計画とも届いた数が段階 42 と同じ。168 本すべてで周の数と時間が同じになるはず。
     違うものは理由を調べ、丸め誤差で選ぶ候補が入れ替わっただけで、1 つの計画につき 2 本以下、時間の中央値の差が 2 % 以内なら合格。
  2. 道筋 5° の 1 本の計算時間（シミュレーションを含む）の中央値が、段階 42（95 s）の 1/3 以下。
1 回の計画の計算時間（choose）は測って記録する（基準はなし。ROS 2 のノードにするときの目安）。
実行: python field43_plan_speed.py [main|summary]
"""
import json
import sys
import time

import numpy as np

import field42_attitude_corridor as f42

OUT = f42.DATA / "field43"; BEFORE = f42.DATA / "field42" / "main.json"; BASE = f42.run


def run(job):
    plan = f42.plan_of(job["robot"], job["cfg"])
    if not hasattr(plan, "_times"):
        orig = plan.choose; plan._times = []

        def timed(*a, **k):
            t = time.perf_counter(); r = orig(*a, **k); plan._times.append(time.perf_counter() - t); return r
        plan.choose = timed
    plan._times.clear(); r = BASE(job)
    return dict(r, choose=list(plan._times))


def summary():
    old = {(r["cfg"], r["i"]): r for r in json.loads(BEFORE.read_text(encoding="utf-8"))}
    new = json.loads((OUT / "main.json").read_text(encoding="utf-8")); rows = {}
    for r in new:
        rows.setdefault(r["cfg"], []).append(r)
    for c, rs in rows.items():
        ok = [r for r in rs if r["result"] == "OK"]; ok0 = [old[c, r["i"]] for r in rs if old[c, r["i"]]["result"] == "OK"]
        diff = [r["i"] for r in rs if r["result"] != old[c, r["i"]]["result"] or r["cycles"] != old[c, r["i"]]["cycles"]
                or abs((r["t_ok"] or 0) - (old[c, r["i"]]["t_ok"] or 0)) > 1e-6]
        med = lambda x: float(np.median(x)) if len(x) else float("nan")
        t1, t0 = med([r["t_ok"] for r in ok]), med([r["t_ok"] for r in ok0])
        w1, w0 = med([r["wall"] for r in rs]), med([r["wall"] for r in old.values() if r["cfg"] == c])
        ch = np.concatenate([r["choose"] for r in rs if r.get("choose")])
        print(f"{c} : 届いた {len(ok)}/{len(rs)}（前 {len(ok0)}）| 違う走行 {len(diff)} {diff} | 時間の中央値 {t1:.1f} s（前 {t0:.1f}）"
              f" | 外れ 最大 {max(r['off'] for r in ok):.1f}° | 1 本の計算 中央 {w1:.0f} s（前 {w0:.0f}）最大 {max(r['wall'] for r in rs):.0f} s"
              f" | 1 回の計画 中央 {np.median(ch):.2f} s・95% {np.percentile(ch, 95):.2f} s・最大 {ch.max():.2f} s")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    if cmd == "main":
        f42.OUT = OUT; f42.run = run       # 段階 42 の campaign を、出力先と 1 本の走らせ方だけ替えて使う
        f42.campaign("main", [dict(robot="space_arm2", cfg=c, seed=40, i=i) for c in f42.CFG for i in range(24)])
    summary()
