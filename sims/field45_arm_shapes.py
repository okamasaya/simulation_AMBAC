"""Field45: 円錐以外の腕の動かし方と、肘を加えた腕（段階 45、docs/46）.

段階 41 の「2 周先＋両腕」と同じ計画・機体の大きさ・関節の速さ（最大 3 rad/s）・周の後の静止 0.3 秒・合格の線 0.5° で、
1 周の形の候補だけを増やす。

- 自由な形の輪：関節の角度を 2 次までの三角級数で表し、26 の向きごとに「その向きへ回る速さ」を最大にする係数を探す（loops）。
  見つけた形を 1・0.7・0.45・0.25 倍に縮めたものも候補にする
- 肘のある腕（space_arm2_elbow）：腕を 0.35 m＋0.35 m（2 kg ずつ）に分け、肘でつないだもの。肘を伸ばすと space_arm2 と同じ

構成（すべて 2 周先を読み、両腕を同時に動かす）:
  A 円錐（段階 41）     space_arm2、段階 41 の Planner そのもの
  A' 円錐（新しい部品）  space_arm2、ShapePlanner で円錐だけ（両腕の組をでたらめに選ぶ手順が A と違う）
  B 自由な形（肘なし）   space_arm2、円錐＋自由な形の輪（肩の 2 軸）
  C 肘あり・円錐だけ     space_arm2_elbow、肘を伸ばしたままの円錐（A と同じ動きのはず）
  E 自由な形（肘あり）   space_arm2_elbow、円錐＋自由な形の輪（肩の 2 軸＋肘）
  A5・B5・E5          上の 3 つに、段階 41 の「途中の振れ 5° まで」を付けたもの

合格の基準（走らせる前に決めた。比べるのは段階 41 と同じ種 40 の 24 通り）:
  1. A は段階 41 の「2 周先＋両腕」の結果（data/field41/main.json）と、24 本の届いた時刻がすべて一致する（計算の道筋を変えていないことの確認）
  2. C は A' と同じ候補の作り方なので、24 本の時間がすべて 2 % 以内で A' と一致する（肘を伸ばした腕は同じ機体であることの確認）
     ※ 始めは 1 % にしていた。練習で最大 1.01 % 違った（肘の関節は位置サーボで、わずかにしなる）ので、本番の前に 2 % に直した
  3. B は 24/24 届き、目標ごとの A との比の中央値が 0.92 以下（肘なしでも、形を変えると 8 % 以上速い）
  4. E は 24/24 届き、目標ごとの A との比の中央値が 0.85 以下（肘を加えると 15 % 以上速い）
  5. どの走行も、腕と胴体・腕どうしの隙間が 1.9 cm 以上（計画の条件は 2 cm。腕の遅れの分を見込む）、角運動量の誤差 1e-3 未満、
     B と E の 1 周ごとの予測の誤差の中央値が、A の中央値＋0.05° 以下
     ※ 始めは 0.3° 以下にしていた。練習で A（段階 41 そのもの）でも 0.36° だったので、本番の前に A との比べ方に直した
  振れ 5° の 3 つ（A5・B5・E5）は、合否を決めずに結果を載せる。

追記（同日、本番の結果を見てから足した。振れ 5° の制限つきでは自由な形がほとんど効かなかったため）:
  B5o・E5o  振れ 5° の制限を入れたまま、26 の向きで形を最適化し直したもの（loops5 → data/field45/loops_swing5.json）
  基準（走らせる前に決めた。比べるのは A5、種 40 の 24 通り）:
  6. B5o と E5o は 24/24 届き、動いた記録で測った振れの最大が 5.3° 以下
  7. E5o の、目標ごとの A5 との時間の比の中央値が 0.92 以下
  8. B5o の、同じ比の中央値が 0.95 以下
  9. 隙間 1.9 cm 以上。角運動量の誤差は B5o で 1e-3 未満、E5o で 2e-3 未満（肘ありの刻みの粗さ、F261）。
     予測の誤差の中央値が、A5 の中央値＋0.05° 以下

追記 2（同日、追記の結果を見てから足した。振れ 5° では両腕の円錐の組が一番速いままだったため）:
  P5・P5e  両腕の自由な形の輪を一緒に、振れ 5° の制限つきで 26 の向きで最適化した組を、B5o・E5o の候補に足したもの
           （pairs5 → data/field45/pairs_swing5.json。始めの形は、その向きで一番速い両腕の円錐の組）
  基準（走らせる前に決めた。比べるのは A5、種 40 の 24 通り）:
  10. P5 と P5e は 24/24 届き、振れの最大が 5.3° 以下
  11. P5 の、目標ごとの A5 との時間の比の中央値が 0.92 以下
  12. P5e の同じ比の中央値が 0.92 以下
  13. 隙間 1.9 cm 以上。角運動量の誤差は P5 で 1e-3 未満、P5e で 2e-3 未満。予測の誤差の中央値が A5 の中央値＋0.05° 以下

追記 3（同日、追記 2 の結果を見てから足した）:
  W・We  振れの制限なしで、両腕の自由な形の輪を一緒に 26 の向きで最適化した組を、B・E の候補に足したもの
         （pairs → data/field45/pairs.json。始めの形は、その向きで一番速い両腕の円錐の組）
  基準（走らせる前に決めた。種 40 の 24 通り）:
  14. W と We は 24/24 届く
  15. W の、目標ごとの B との時間の比の中央値が 0.95 以下
  16. We の、目標ごとの E との時間の比の中央値が 0.95 以下
  17. 隙間 1.9 cm 以上。角運動量の誤差は W で 1e-3 未満、We で 2e-3 未満。予測の誤差の中央値が A の中央値＋0.05° 以下

追記 4（同日、追記 3 の結果を見てから足した。実際に使う設定は段階 42 の「道筋 5°」なので）:
  K0   段階 42 の「道筋 5°」そのもの（円錐、space_arm2）
  KW・KWe  道筋 5° の上限で、W・We と同じ候補（円錐＋片腕の自由な形＋制限なしの両腕の組）を使うもの（ShapeCorridor）
  KPe  KWe に、振れ 5° で最適化した片腕の形と両腕の組（loops_swing5・pairs_swing5）も足したもの（練習で KW・KWe が効かなかったので足した。練習だけで決める）
  KC・KCe  両腕の組を、1 周の途中で目標の向きの軸から 4° までしか外れない制限つきで最適化し（pairsc → pairs_path4.json）、
           KP・KPe の候補に足したもの（KP・KPe もほとんど効かなかったので足した。練習だけで決める）
  どれも段階 42 と同じく、周の上限は 150。
  基準（走らせる前に決めた。種 40 の 24 通り）:
  18. K0 は段階 42 の「道筋 5°」の結果（data/field42/main.json）と、24 本の届いた時刻がすべて一致する
  19. KW と KWe は 24/24 届き、動いた記録で測った道筋からの外れの最大が 5.3° 以下
  20. KWe の、目標ごとの K0 との時間の比の中央値が 0.85 以下。KW は 0.92 以下
  21. 隙間 1.9 cm 以上。角運動量の誤差は KW で 1e-3 未満、KWe で 2e-3 未満。予測の誤差の中央値が K0 の中央値＋0.05° 以下
  ※ 練習で KW・KWe が効かなかった（K0 との比 1.065・1.011）ので、KP・KPe（0.976・0.975）と KC・KCe（0.920・0.928）を足した。
     本番の前に、基準 19〜21 の KW・KWe を KC・KCe に読み替えた（線は変えない）。KW・KWe・KP・KPe の本番は、合否を決めずに載せる

調整は練習用の種 41 の 6 通りだけで行う（調整するのは自由な形の候補の作り方だけ）。
実行: python field45_arm_shapes.py [loops|train|main|loops5|train5|main5|pairs5|trainp|mainp|pairs|trainw|mainw|pairsc|traink|maink|summary [name]]
"""
import os
os.environ.setdefault("MUJOCO_GL", "osmesa"); os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.spatial.transform import Rotation

from common import DATA
from ambac import frames as F
from ambac.field import attitude as A
from ambac.field.attitude_corridor import off_path
from ambac.field.attitude_shapes import LimbBody, ShapeCorridor, ShapePlanner, optimize_loop, scale_fourier
from ambac.field.assembly import load
import field40_space_attitude as f40
import field41_attitude_plan as f41

OUT = DATA / "field45"; CACHE = OUT / "cache"; D = np.degrees; R = np.radians
N_PROC = 6; SCALES = (1.0, 0.7, 0.45, 0.25)
ROBOT = {"K0": "space_arm2", "KW": "space_arm2", "KWe": "space_arm2_elbow", "KP": "space_arm2", "KPe": "space_arm2_elbow", "KC": "space_arm2", "KCe": "space_arm2_elbow", "W": "space_arm2", "We": "space_arm2_elbow", "P": "space_arm2", "Pe": "space_arm2_elbow", "A": "space_arm2", "A'": "space_arm2", "B": "space_arm2", "C": "space_arm2_elbow", "E": "space_arm2_elbow"}
NAMES = {"A": "A 円錐（段階 41）", "A'": "A' 円錐（新しい部品）", "B": "B 自由な形（肘なし）", "C": "C 肘あり・円錐だけ", "E": "E 自由な形（肘あり）",
         "B5o": "B5o 振れ 5° で最適化した形（肘なし）", "E5o": "E5o 振れ 5° で最適化した形（肘あり）",
         "P5": "P5 両腕の組を最適化（肘なし）・振れ 5°", "P5e": "P5e 両腕の組を最適化（肘あり）・振れ 5°",
         "W": "W 両腕の組を最適化（肘なし）", "We": "We 両腕の組を最適化（肘あり）",
         "K0": "K0 円錐・道筋 5°（段階 42）", "KW": "KW 両腕の組・道筋 5°（肘なし）", "KWe": "KWe 両腕の組・道筋 5°（肘あり）", "KPe": "KPe 両腕の組（振れ 5° の組も）・道筋 5°（肘あり）", "KP": "KP 両腕の組（振れ 5° の組も）・道筋 5°（肘なし）", "KC": "KC 道筋向けの組も・道筋 5°（肘なし）", "KCe": "KCe 道筋向けの組も・道筋 5°（肘あり）",
         "A5": "A5 円錐・振れ 5°", "B5": "B5 自由な形（肘なし）・振れ 5°", "E5": "E5 自由な形（肘あり）・振れ 5°"}
NJ = {"space_arm2": 2, "space_arm2_elbow": 3}


def directions():
    """立方体の面・辺・角の 26 の向き"""
    v = [np.array(p, float) for p in np.ndindex(3, 3, 3)]
    return [tuple((p - 1) / np.linalg.norm(p - 1)) for p in v if np.any(p != 1)]


def base_of(cfg):
    if cfg[0] == "K":
        return cfg
    if cfg[0] in "PW":
        return cfg[0] + ("e" if cfg.endswith("e") else "")
    return cfg[0] + ("'" if "'" in cfg else "")


def _pair_job(a):
    """両腕の組を最適化する（swing: 振れの上限、None なら制限なし。始めは、その向きで一番速い両腕の円錐の組）"""
    robot, d, swing, off = a; b = LimbBody(robot); S = ShapePlanner(b, swing=swing, cache=CACHE); nj = NJ[robot]; pa = b.per_arm
    t = S.travel / 3 + 0.3; T = Rotation.from_rotvec(R(60) * np.array(d)); v = (R(60) - (S.turns.inv() * T).magnitude()) / t
    v[[any(p is None for p in m) for m in S.moves]] = -9; k = int(np.argmax(v)); path = S.path(S.moves[k])
    from ambac.field.attitude import N_PATH
    from ambac.field.attitude_shapes import fit_fourier, optimize_pair
    loop = path[N_PATH // 6:N_PATH // 6 + N_PATH + 1]
    x0 = [fit_fourier(loop[:, pa * a:pa * a + pa], nj) for a in range(2)]
    if off is not None:          # 道筋向け: 始めの形は、軸から off 以内の円錐の組のうち一番速いもの
        v[[off_path(S.turn_all(S.path(m)).as_quat(), np.array(d)).max() > off if v[n] > -9 else False for n, m in enumerate(S.moves)]] = -9
        k = int(np.argmax(v)); path = S.path(S.moves[k]); loop = path[N_PATH // 6:N_PATH // 6 + N_PATH + 1]
        x0 = [fit_fourier(loop[:, pa * a:pa * a + pa], nj) for a in range(2)]
    r = optimize_pair(b, S.home, d, nj, x0, swing, off=off)
    return dict(robot=robot, d=list(d), start=float(D(v[k])), x=None if r is None else [list(r[0][0]), list(r[0][1])], speed=None if r is None else D(r[1]))


def pairs5(swing=R(5), off=None):
    """両腕の組を 26 の向きで探す（振れ 5° つきは pairs_swing5.json、制限なしは pairs.json、軸からの外れ 4° までは pairs_path4.json）"""
    t0 = time.time(); OUT.mkdir(exist_ok=True); res = []
    for rb in NJ:
        ShapePlanner(LimbBody(rb), swing=swing, cache=CACHE)        # 候補の表を先に作っておく
    with Pool(N_PROC) as pool:
        for r in pool.imap_unordered(_pair_job, [(rb, d, swing, off) for rb in NJ for d in directions()]):
            res.append(r); print(r["robot"], np.round(r["d"], 2), f"円錐の組 {r['start']:.2f} →", "NG" if r["x"] is None else f"{r['speed']:.2f} deg/s", f"{time.time() - t0:.0f} s", flush=True)
    (OUT / ("pairs_path4.json" if off is not None else "pairs.json" if swing is None else "pairs_swing5.json")).write_text(json.dumps(res, indent=0), encoding="utf-8")


def _loop_job(a):
    robot, d, swing = a; b = LimbBody(robot); S = ShapePlanner(b, pairs=False, n_random=0)
    cones = None
    if swing is not None:        # 振れの制限つきでは、休みの姿勢を通る小さな円錐も始めの形の候補にする（段階 41 の候補の表と同じ）
        side = np.sign(b.robot["arms"][0]["mount"][1])
        cones = [(az * side, el, beta) for az in R(np.arange(0, 181, 15)) for el in R(np.arange(-75, 76, 15)) for beta in R(np.arange(10, 71, 10))]
        cones += S._through_home(0, side)
    r = optimize_loop(b, S.home, d, NJ[robot], swing=swing, cones=cones)
    return dict(robot=robot, d=list(d), x=None if r is None else list(r[0]), speed=None if r is None else D(r[1]))


def loops(swing=None):
    """自由な形の輪を、機体ごとに 26 の向きで探す（data/field45/loops.json、振れの制限つきは loops_swing5.json）"""
    t0 = time.time(); OUT.mkdir(exist_ok=True); res = []
    with Pool(N_PROC) as pool:
        for r in pool.imap_unordered(_loop_job, [(rb, d, swing) for rb in NJ for d in directions()]):
            res.append(r); print(r["robot"], np.round(r["d"], 2), "NG" if r["x"] is None else f"{r['speed']:.2f} deg/s", f"{time.time() - t0:.0f} s", flush=True)
    (OUT / ("loops.json" if swing is None else "loops_swing5.json")).write_text(json.dumps(res, indent=0), encoding="utf-8")


def plan_of(cfg, _memo={}):
    if cfg not in _memo:
        base = base_of(cfg); swing = R(5) if "5" in cfg else None
        if base == "K0":
            import field42_attitude_corridor as f42
            p = f42.plan_of("space_arm2", "道筋 5°")
        elif base in ("KW", "KWe", "KP", "KPe", "KC", "KCe"):
            robot = ROBOT[base]; b = LimbBody(robot); nj = NJ[robot]; tails = ("",) if base[1] == "W" else ("", "_swing5")
            xs = [r["x"] for t in tails for r in json.loads((OUT / f"loops{t}.json").read_text(encoding="utf-8")) if r["robot"] == robot and r["x"]]
            ps = [r["x"] for t in tails + (("_path4",) if base[1] == "C" else ()) for r in json.loads((OUT / f"pairs{t}.json").read_text(encoding="utf-8")) if r["robot"] == robot and r["x"]]
            p = ShapeCorridor(b, R(5), cache=CACHE, shapes=("cone", "free"), free=(nj, [scale_fourier(x, nj, a) for x in xs for a in SCALES]),
                              pair_moves=(nj, [(scale_fourier(xa, nj, a), scale_fourier(xb, nj, a)) for xa, xb in ps for a in SCALES]))
        elif base == "A":
            p = f41.plan_of("space_arm2", "振れ 5°" if swing else "2 周先＋両腕")
        else:
            robot = ROBOT[base]; b = LimbBody(robot); kw = {}
            if base in ("B", "E"):
                src = "loops_swing5.json" if cfg.endswith("o") else "loops.json"
                xs = [r["x"] for r in json.loads((OUT / src).read_text(encoding="utf-8")) if r["robot"] == robot and r["x"]]
                kw = dict(shapes=("cone", "free"), free=(NJ[robot], [scale_fourier(x, NJ[robot], a) for x in xs for a in SCALES]))
            if base in ("P", "Pe", "W", "We"):
                tail = "_swing5" if base[0] == "P" else ""
                xs = [r["x"] for r in json.loads((OUT / f"loops{tail}.json").read_text(encoding="utf-8")) if r["robot"] == robot and r["x"]]
                ps = [r["x"] for r in json.loads((OUT / f"pairs{tail}.json").read_text(encoding="utf-8")) if r["robot"] == robot and r["x"]]
                kw = dict(shapes=("cone", "free"), free=(NJ[robot], [scale_fourier(x, NJ[robot], a) for x in xs for a in SCALES]),
                          pair_moves=(NJ[robot], [(scale_fourier(xa, NJ[robot], a), scale_fourier(xb, NJ[robot], a)) for xa, xb in ps for a in SCALES]))
            p = ShapePlanner(b, swing=swing, cache=CACHE, **kw)
        _memo[cfg] = p
    return _memo[cfg]


def run(job):
    cfg = job["cfg"]; plan = plan_of(cfg); robot = ROBOT[base_of(cfg)]
    T = Rotation.random(f40.N_TARGET, random_state=job["seed"])[job["i"]]
    pl = A.Plant(load("robots", robot), plan.home); pl.rec_dt = 0.05; cut = [0]; follow = pl.follow

    def mark(path, rate):
        follow(path, rate); cut.append(len(pl.rec))
    pl.follow = mark; out = dict(job, robot=robot, angle=float(D(T.magnitude())), n_lib=len(plan.moves))
    t0 = time.time()
    try:
        s = A.slew(plan, pl, T, max_cycles=150 if cfg[0] == "K" else 120)
    except RuntimeError as e:
        return dict(out, result=str(e))
    Q = F.rot(np.array([q[3:7] for q in pl.rec])); sw = []
    for a, b in zip(cut[:-1], cut[1:]):
        if b - a > 2:
            sw.append(D(min((np.minimum((Q[a].inv() * Q[a:b]).magnitude(), (Q[b - 1].inv() * Q[a:b]).magnitude()).max()), np.pi)))
    clear = min(plan.b.clearance(q[7:]) for q in pl.rec[::2])
    off = float(D(off_path(Q.as_quat(), T.as_rotvec() / np.linalg.norm(T.as_rotvec()))).max())      # 道筋からの外れ（始めは単位姿勢）
    kinds = [";".join("-" if p is None else (p[0] if isinstance(p[0], str) else "c") for p in m) for m in s.pop("moves")]
    return dict(out, **s, swing=sw, off=off, clear=float(clear), L=float(np.linalg.norm(pl.momentum() - pl.L0)), kinds=kinds, cpu=time.time() - t0)


def ident(r):
    return json.dumps([r["cfg"], r["seed"], r["i"]])


def campaign(name, jobs):
    t0 = time.time(); OUT.mkdir(exist_ok=True); tmp = OUT / f"{name}.part.jsonl"
    res = [json.loads(x) for x in tmp.read_text(encoding="utf-8").splitlines()] if tmp.exists() else []
    done = {ident(r) for r in res}; todo = [j for j in jobs if ident(j) not in done]
    for c in dict.fromkeys(j["cfg"] for j in jobs):
        plan_of(c); print(c, len(plan_of(c).moves), "候補", f"{time.time() - t0:.0f} s", flush=True)       # 候補の表を先に作っておく
    with Pool(N_PROC) as pool, tmp.open("a", encoding="utf-8") as fo:
        for r in pool.imap_unordered(run, todo):
            res.append(r); fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()
            print(r["cfg"], r["i"], r["result"], r.get("t_ok"), f"{time.time() - t0:.0f} s", flush=True)
    order = {ident(j): n for n, j in enumerate(jobs)}; res.sort(key=lambda r: order[ident(r)])
    (OUT / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=0), encoding="utf-8"); tmp.unlink()
    print(f"{time.time() - t0:.0f} s"); summary(name)


def summary(name):
    res = json.loads((OUT / f"{name}.json").read_text(encoding="utf-8")); by = {}
    for r in res:
        by.setdefault(r["cfg"], {})[r["i"]] = r
    for c, rs in by.items():
        ok = [r for r in rs.values() if r["result"] == "OK"]; t = np.array([r["t_ok"] for r in ok])
        ref = by.get("K0" if c[0] == "K" else "A5" if "5" in c else "A", {})
        ratio = [r["t_ok"] / ref[i]["t_ok"] for i, r in rs.items() if r["result"] == "OK" and i in ref and ref[i]["result"] == "OK"]
        pe = [x for r in ok for x in r["predict_error"]]; kinds = [k for r in ok for k in r["kinds"]]
        free = np.mean(["f" in k for k in kinds]) if kinds else 0
        print(f"{NAMES[c]}: {len(ok)}/{len(rs)}", end="")
        if ok:
            print(f" | 時間 中央 {np.median(t):.1f} 最大 {t.max():.1f} s | A との比 中央 {np.median(ratio):.3f} 最大 {max(ratio):.3f} | 周 中央 {np.median([r['cycles'] for r in ok]):.0f}"
                  f" | 振れ 最大 {max(x for r in ok for x in r['swing']):.1f}°" + (f" | 道筋の外れ 最大 {max(r['off'] for r in ok):.2f}°" if "off" in ok[0] else "") + f" | 隙間 最小 {min(r['clear'] for r in ok) * 100:.2f} cm | L {max(r['L'] for r in ok):.0e}"
                  f" | 予測 中央 {np.median(pe):.2f} 最大 {max(pe):.2f}° | トルク 最大 {max(r['tau'] for r in ok):.0f} N·m | 自由な形の周 {free * 100:.0f} %"
                  f" | 計算 中央 {np.median([r['cpu'] for r in ok]):.0f} s | 候補 {ok[0]['n_lib']}", end="")
        print("" if len(ok) == len(rs) else "  失敗 " + " ".join(f"#{r['i']}:{r['result']}" for r in rs.values() if r["result"] != "OK"))
    if name == "main" and "A" in by:          # 基準 1: 段階 41 の結果との一致
        old = {r["i"]: r for r in json.loads((DATA / "field41" / "main.json").read_text(encoding="utf-8"))
               if r["robot"] == "space_arm2" and r["cfg"] == "2 周先＋両腕" and not r.get("w0") and not r.get("case")}
        same = sum(abs(by["A"][i]["t_ok"] - old[i]["t_ok"]) < 1e-9 for i in by["A"] if i in old and by["A"][i]["result"] == "OK")
        print(f"段階 41 と届いた時刻が一致: {same}/{len(old)}")
    if name == "maink" and "K0" in by:        # 基準 18: 段階 42 の結果との一致
        old = {r["i"]: r for r in json.loads((DATA / "field42" / "main.json").read_text(encoding="utf-8"))
               if r["robot"] == "space_arm2" and r["cfg"] == "道筋 5°" and r["seed"] == 40}
        same = sum(abs(by["K0"][i]["t_ok"] - old[i]["t_ok"]) < 1e-9 for i in by["K0"] if i in old and by["K0"][i]["result"] == "OK")
        print(f"段階 42 と届いた時刻が一致: {same}/{len(old)}")
    if "C" in by and "A'" in by:              # 基準 2: 肘を伸ばした腕と、肘のない腕
        d = [abs(by["C"][i]["t_ok"] / by["A'"][i]["t_ok"] - 1) for i in by["C"] if by["C"][i]["result"] == by["A'"][i]["result"] == "OK"]
        print(f"C と A' の時間の差: 最大 {max(d) * 100:.2f} %（{len(d)} 本）")


def jobs(seed, n, cfgs):
    return [dict(cfg=c, seed=seed, i=i) for c in cfgs for i in range(n)]


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    if cmd == "loops":
        loops()
    elif cmd == "train":
        campaign("train", jobs(41, 6, ("A", "A'", "B", "C", "E")))
    elif cmd == "main":
        campaign("main", jobs(40, 24, ("A", "A'", "B", "C", "E", "A5", "B5", "E5")))
    elif cmd == "loops5":
        loops(R(5))
    elif cmd == "train5":
        campaign("train5", jobs(41, 6, ("A5", "B5o", "E5o")))
    elif cmd == "pairs5":
        pairs5()
    elif cmd == "pairs":
        pairs5(None)
    elif cmd == "pairsc":
        pairs5(None, R(4))
    elif cmd == "traink":
        campaign("traink", jobs(41, 6, ("K0", "KW", "KWe", "KP", "KPe", "KC", "KCe")))
    elif cmd == "maink":
        campaign("maink", jobs(40, 24, ("K0", "KC", "KCe", "KW", "KWe", "KP", "KPe")))
    elif cmd == "trainw":
        campaign("trainw", jobs(41, 6, ("A", "B", "E", "W", "We")))
    elif cmd == "mainw":
        campaign("mainw", jobs(40, 24, ("A", "B", "E", "W", "We")))
    elif cmd == "trainp":
        campaign("trainp", jobs(41, 6, ("A5", "E5o", "P5", "P5e")))
    elif cmd == "mainp":
        campaign("mainp", jobs(40, 24, ("A5", "E5o", "P5", "P5e")))
    elif cmd == "main5":
        campaign("main5", jobs(40, 24, ("A5", "B5o", "E5o")))
    else:
        summary(sys.argv[2] if len(sys.argv) > 2 else "main")
