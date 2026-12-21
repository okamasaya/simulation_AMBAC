"""Field45 の下調べ: 関節の輪（ひし形・楕円）と肘を曲げた円錐の、1 周で回る速さ（腕 1 本、候補の表から）.

200 の向きそれぞれで、60° の目標へ 1 周で回る速さ (60° − 残り) / 時間 の一番良い値を、候補の種類ごとに比べる（docs/46 の 46.1）。
実行: python field45_probe_loops.py
"""
import time, numpy as np
from scipy.spatial.transform import Rotation
from ambac.field.attitude_shapes import LimbBody, ShapePlanner
D=np.degrees
b2=LimbBody("space_arm2"); be=LimbBody("space_arm2_elbow")
dirs=Rotation.random(200, random_state=7).apply([1,0,0])
def speed(S, ang=np.radians(60)):
    t=S.travel/3+0.3; out=[]
    for d in dirs:
        T=Rotation.from_rotvec(ang*d); r1=(S.turns.inv()*T).magnitude(); out.append(((ang-r1)/t).max())
    return D(np.array(out))
for name,(b,sh) in {"arm2 cone":(b2,("cone",)),"arm2 loop":(b2,("loop",)),"arm2 cone+loop":(b2,("cone","loop")),
                    "elbow cone":(be,("cone",)),"elbow loop":(be,("loop",)),"elbow bent":(be,("cone_bent",)),"elbow all":(be,("cone_bent","loop"))}.items():
    S=ShapePlanner(b, shapes=sh, pairs=False, n_random=0)
    v=speed(S); fam={}
    for m,q,tt in zip(S.moves,S.turns.magnitude(),S.travel):
        p=[x for x in m if x is not None][0]; k=p[0]+("" if p[0]=="c" else p[1][2]+str(p[1][:2])) + ("" if p[0]!="c" else f"e{round(D(p[1][1]))}")
        fam.setdefault(k,[]).append(D(q)/(tt/3+0.3))
    print(f"{name}: n={len(S.moves)} 方向ごとの速さ 中央 {np.median(v):.2f} 最小 {v.min():.2f} deg/s |", " ".join(f"{k}:{max(x):.2f}" for k,x in fam.items()))
