"""Make the bundled mannequin model (assets/models/mannequin.glb).

A plain humanoid made of boxes, one rigid box per bone, in T-pose.
Bone names are the VRM/Unity humanoid names, and the bone layout is the
same as ``ambac_py.rig.t_pose_skeleton()`` (glTF frame: +Y up, the body
faces +Z, its left side is +X; metres).

Written from scratch for this repository and released under CC0 1.0,
so it can be bundled and redistributed freely (see assets/models/SOURCES.md).

Usage:  python tools/make_mannequin.py [out.glb]
Needs only the Python standard library.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

# name, parent, translation from parent (metres). Same numbers as
# ambac_py.rig.t_pose_skeleton() (twist and finger bones left out except one
# index finger, which the rig uses to find the hand direction).
BONES = [
    ("hips", None, (0.0, 0.95, 0.0)),
    ("spine", "hips", (0.0, 0.10, 0.0)),
    ("chest", "spine", (0.0, 0.15, 0.0)),
    ("upperChest", "chest", (0.0, 0.13, 0.0)),
    ("neck", "upperChest", (0.0, 0.12, 0.0)),
    ("head", "neck", (0.0, 0.10, 0.0)),
]
for side, sx in (("left", 1.0), ("right", -1.0)):
    BONES += [
        (f"{side}Shoulder", "upperChest", (0.03 * sx, 0.07, 0.0)),
        (f"{side}UpperArm", f"{side}Shoulder", (0.14 * sx, 0.0, 0.0)),
        (f"{side}LowerArm", f"{side}UpperArm", (0.28 * sx, 0.0, 0.0)),
        (f"{side}Hand", f"{side}LowerArm", (0.26 * sx, 0.0, 0.0)),
        (f"{side}IndexProximal", f"{side}Hand", (0.09 * sx, 0.0, 0.02)),
        (f"{side}UpperLeg", "hips", (0.09 * sx, -0.05, 0.0)),
        (f"{side}LowerLeg", f"{side}UpperLeg", (0.0, -0.40, 0.0)),
        (f"{side}Foot", f"{side}LowerLeg", (0.0, -0.42, 0.0)),
        (f"{side}Toes", f"{side}Foot", (0.0, -0.07, 0.13)),
    ]

# Boxes in world (bind) coordinates: bone, (xmin, ymin, zmin), (xmax, ymax, zmax).
BOXES = [
    ("hips", (-0.15, 0.86, -0.10), (0.15, 1.05, 0.10)),
    ("spine", (-0.14, 1.05, -0.09), (0.14, 1.20, 0.09)),
    ("chest", (-0.15, 1.20, -0.10), (0.15, 1.33, 0.11)),
    ("upperChest", (-0.18, 1.33, -0.10), (0.18, 1.46, 0.10)),
    ("neck", (-0.045, 1.46, -0.045), (0.045, 1.56, 0.045)),
    ("head", (-0.09, 1.56, -0.10), (0.09, 1.79, 0.11)),
]
for side, s in (("left", 1.0), ("right", -1.0)):
    def xs(a, b, s=s):
        return (min(a * s, b * s), max(a * s, b * s))
    for bone, (x0, x1), half in (
        (f"{side}Shoulder", (0.10, 0.17), 0.05),
        (f"{side}UpperArm", (0.17, 0.45), 0.045),
        (f"{side}LowerArm", (0.45, 0.71), 0.038),
    ):
        lo, hi = xs(x0, x1)
        BOXES.append((bone, (lo, 1.40 - half, -half), (hi, 1.40 + half, half)))
    lo, hi = xs(0.71, 0.83)
    BOXES.append((f"{side}Hand", (lo, 1.36, -0.02), (hi, 1.44, 0.04)))
    BOXES.append((f"{side}UpperLeg", (0.09 * s - 0.065, 0.50, -0.065), (0.09 * s + 0.065, 0.88, 0.065)))
    BOXES.append((f"{side}LowerLeg", (0.09 * s - 0.05, 0.08, -0.05), (0.09 * s + 0.05, 0.50, 0.05)))
    BOXES.append((f"{side}Foot", (0.09 * s - 0.045, 0.0, -0.05), (0.09 * s + 0.045, 0.08, 0.13)))
    BOXES.append((f"{side}Toes", (0.09 * s - 0.045, 0.0, 0.13), (0.09 * s + 0.045, 0.04, 0.20)))

FACES = [  # normal, four corners as (x, y, z) picks: 0 = min, 1 = max
    ((1, 0, 0), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
    ((-1, 0, 0), [(0, 0, 1), (0, 1, 1), (0, 1, 0), (0, 0, 0)]),
    ((0, 1, 0), [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]),
    ((0, -1, 0), [(0, 0, 1), (0, 0, 0), (1, 0, 0), (1, 0, 1)]),
    ((0, 0, 1), [(1, 0, 1), (1, 1, 1), (0, 1, 1), (0, 0, 1)]),
    ((0, 0, -1), [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]),
]


def build() -> bytes:
    names = [b[0] for b in BONES]
    index = {n: i for i, n in enumerate(names)}
    world = {}
    for n, p, t in BONES:
        base = world[p] if p else (0.0, 0.0, 0.0)
        world[n] = tuple(base[k] + t[k] for k in range(3))

    pos, nrm, joints, weights, idx = [], [], [], [], []
    for bone, lo, hi in BOXES:
        j = index[bone]
        for n, corners in FACES:
            v0 = len(pos)
            for c in corners:
                pos.append(tuple(hi[k] if c[k] else lo[k] for k in range(3)))
                nrm.append(n)
                joints.append((j, 0, 0, 0))
                weights.append((1.0, 0.0, 0.0, 0.0))
            idx += [v0, v0 + 1, v0 + 2, v0, v0 + 2, v0 + 3]

    blob = bytearray()
    views, accessors = [], []

    def add(data: bytes, target: int | None, acc: dict) -> int:
        while len(blob) % 4:
            blob.append(0)
        view = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target:
            view["target"] = target
        blob.extend(data)
        views.append(view)
        acc["bufferView"] = len(views) - 1
        accessors.append(acc)
        return len(accessors) - 1

    f3 = lambda rows: b"".join(struct.pack("<3f", *r) for r in rows)  # noqa: E731
    mins = [min(p[k] for p in pos) for k in range(3)]
    maxs = [max(p[k] for p in pos) for k in range(3)]
    a_pos = add(f3(pos), 34962, {"componentType": 5126, "count": len(pos), "type": "VEC3", "min": mins, "max": maxs})
    a_nrm = add(f3(nrm), 34962, {"componentType": 5126, "count": len(nrm), "type": "VEC3"})
    a_jnt = add(b"".join(struct.pack("<4H", *r) for r in joints), 34962,
                {"componentType": 5123, "count": len(joints), "type": "VEC4"})
    a_wgt = add(b"".join(struct.pack("<4f", *r) for r in weights), 34962,
                {"componentType": 5126, "count": len(weights), "type": "VEC4"})
    a_idx = add(b"".join(struct.pack("<H", i) for i in idx), 34963,
                {"componentType": 5123, "count": len(idx), "type": "SCALAR"})
    ibm = []
    for n in names:  # bind pose has no rotation: inverse = minus translation
        w = world[n]
        ibm.append((1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -w[0], -w[1], -w[2], 1))
    a_ibm = add(b"".join(struct.pack("<16f", *m) for m in ibm), None,
                {"componentType": 5126, "count": len(ibm), "type": "MAT4"})

    nodes = []
    for n, p, t in BONES:
        nodes.append({"name": n, "translation": list(t), "children": []})
    for n, p, _ in BONES:
        if p:
            nodes[index[p]]["children"].append(index[n])
    for nd in nodes:
        if not nd["children"]:
            del nd["children"]
    arm = len(nodes)
    nodes.append({"name": "Armature", "children": [index["hips"]]})
    body = len(nodes)
    nodes.append({"name": "Body", "mesh": 0, "skin": 0})
    root = len(nodes)
    nodes.append({"name": "Mannequin", "children": [arm, body]})

    doc = {
        "asset": {"version": "2.0", "generator": "ambac-app tools/make_mannequin.py",
                  "copyright": "CC0 1.0 (public domain dedication)"},
        "scene": 0,
        "scenes": [{"name": "Mannequin", "nodes": [root]}],
        "nodes": nodes,
        "meshes": [{"name": "Body", "primitives": [{
            "attributes": {"POSITION": a_pos, "NORMAL": a_nrm, "JOINTS_0": a_jnt, "WEIGHTS_0": a_wgt},
            "indices": a_idx, "material": 0}]}],
        "materials": [{"name": "Grey", "pbrMetallicRoughness": {
            "baseColorFactor": [0.78, 0.78, 0.80, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.7}}],
        "skins": [{"name": "Mannequin", "joints": list(range(len(names))),
                   "inverseBindMatrices": a_ibm, "skeleton": index["hips"]}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    while len(blob) % 4:
        blob.append(0)
    total = 12 + 8 + len(js) + 8 + len(blob)
    return (struct.pack("<III", 0x46546C67, 2, total)
            + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "assets/models/mannequin.glb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(build())
    print(f"wrote {out} ({out.stat().st_size} bytes, {len(BONES)} bones, {len(BOXES)} boxes)")


if __name__ == "__main__":
    main()
