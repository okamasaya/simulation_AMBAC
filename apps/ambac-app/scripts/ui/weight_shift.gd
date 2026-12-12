class_name WeightShift
extends Node3D
## Slow weight shift between two poses (Next plan step 1): the joint angles go from the start
## pose to the end pose in small steps; each step is placed with pose.set and checked with
## check.stand (contract v0.2), so the path is a row of still poses (quasi-static: no momentum).
## Drawn on the floor: the CoM's track (green while it is over the feet, red where it is not),
## a ring where the body is first on one foot, and a cross where the CoM first leaves the feet.

const GREEN := Color(0.30, 0.80, 0.45)
const RED := Color(0.92, 0.30, 0.28)
const BLUE := Color(0.35, 0.65, 1.0)

var results: Array = []          # [{t, angles, stand}]
var _track := MeshInstance3D.new()


func _ready() -> void:
	_track.mesh = ImmediateMesh.new()
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.vertex_color_use_as_albedo = true
	m.no_depth_test = true
	m.render_priority = 2
	_track.material_override = m
	add_child(_track)
	visible = false


## Angles at t in [0, 1]: each joint axis goes straight from a to b (missing = 0, the rest pose).
static func interpolate(a: Dictionary, b: Dictionary, t: float) -> Dictionary:
	var out := {}
	var bones := {}
	for k in a:
		bones[k] = true
	for k in b:
		bones[k] = true
	for bone in bones:
		var axes := {}
		var aa: Dictionary = a.get(bone, {})
		var bb: Dictionary = b.get(bone, {})
		for ax in aa:
			axes[ax] = true
		for ax in bb:
			axes[ax] = true
		var d := {}
		for ax in axes:
			d[ax] = lerpf(aa.get(ax, 0.0), bb.get(ax, 0.0), t)
		out[bone] = d
	return out


## Orders tried (a person does not move every joint at once): all together; the upper body
## (trunk, arms, head) in the first half and the legs in the second; or the legs first.
const ORDERS := [["together", "同時"], ["upper_first", "上体が先"], ["legs_first", "脚が先"]]
const LEG_PARTS := ["UpperLeg", "LowerLeg", "Foot", "Toes"]


static func is_leg(humanoid: String) -> bool:
	for p in LEG_PARTS:
		if humanoid.ends_with(p):
			return true
	return false


## Angles at t for an order. humanoid_of = bone -> humanoid name (to tell legs from the rest).
static func interpolate_order(a: Dictionary, b: Dictionary, t: float, order: String, humanoid_of: Dictionary) -> Dictionary:
	if order == "together":
		return interpolate(a, b, t)
	var t_up := clampf(2.0 * t, 0.0, 1.0) if order == "upper_first" else clampf(2.0 * t - 1.0, 0.0, 1.0)
	var t_leg := clampf(2.0 * t - 1.0, 0.0, 1.0) if order == "upper_first" else clampf(2.0 * t, 0.0, 1.0)
	var up := interpolate(a, b, t_up)
	var leg := interpolate(a, b, t_leg)
	var out := {}
	for bone in up:
		out[bone] = leg[bone] if is_leg(humanoid_of.get(bone, bone)) else up[bone]
	return out


## Step through the path with the backend. bones = every bone that has joints (sent each step,
## so bones not in either pose stay at rest). Returns results (also kept in `results`).
func compute(client: AmbacClient, bridge: RigBridge, bones: Array, a: Dictionary, b: Dictionary, steps := 40,
		order := "together", humanoid_of := {}) -> Array:
	results = []
	for i in steps + 1:
		var t := float(i) / steps
		var ang := interpolate_order(a, b, t, order, humanoid_of)
		var send := {}
		for bn in bones:
			send[bn] = bridge.local_rotation(bn, ang.get(bn, {}))
		var ps := await client.call_async("pose.set", {"bones": send})
		var st := await client.call_async("check.stand", {"use": "target"})
		if ps.has("error") or st.has("error"):
			push_warning("WeightShift: step %d failed: %s" % [i, ps.get("error", st.get("error"))])
			continue
		results.append({"t": t, "angles": ang, "stand": st["result"]})
	return results


## A path through several key poses (a motion such as "crouch, then swing the right leg round"):
## each pair of neighbours is one leg of the path, all joints together, `steps` steps each.
## Every result also carries `key` = the name of the key pose it is heading for.
func compute_keys(client: AmbacClient, bridge: RigBridge, bones: Array, keys: Array, names: Array, steps := 10) -> Array:
	var all: Array = []
	var n := keys.size() - 1
	for s in n:
		var part := await compute(client, bridge, bones, keys[s], keys[s + 1], steps)
		for i in part.size():
			if s > 0 and i == 0:
				continue                  # the first step of a leg is the last of the one before
			var r: Dictionary = part[i]
			r["t"] = (s + float(r["t"])) / n
			r["key"] = names[s + 1] if s + 1 < names.size() else ""
			all.append(r)
	results = all
	return all


## {first_single: index where the body is first on one foot (-1 = never), first_fall: index where
##  the CoM first leaves the feet (-1 = never), min_margin, min_index, falls: number of steps out}.
static func summary(res: Array) -> Dictionary:
	var out := {"first_single": -1, "first_fall": -1, "min_margin": INF, "min_index": -1, "falls": 0}
	for i in res.size():
		var s: Dictionary = res[i]["stand"]
		if out["first_single"] < 0 and (s.get("contacts", []) as Array).size() == 1:
			out["first_single"] = i
		if not s.get("standing", false):
			out["falls"] += 1
			if out["first_fall"] < 0:
				out["first_fall"] = i
		if s.get("margin", INF) < out["min_margin"]:
			out["min_margin"] = s["margin"]
			out["min_index"] = i
	return out


## Draw the CoM track and the two markers. `offset` = the model's position (lift is per step).
func draw(res: Array) -> void:
	var im := _track.mesh as ImmediateMesh
	im.clear_surfaces()
	if res.size() < 2:
		visible = false
		return
	visible = true
	var pts: Array[Vector3] = []
	var cols: Array[Color] = []
	for r in res:
		var s: Dictionary = r["stand"]
		var c: Array = s["com"]
		var sup: Array = s.get("support", [])
		var fy: float = sup[0][1] if sup.size() > 0 else 0.0
		pts.append(Vector3(c[0], fy + 0.004, c[2]))
		cols.append(GREEN if s.get("standing", false) else RED)
	# a flat ribbon 1.2 cm wide (lines are one pixel thin and vanish under the feet)
	im.surface_begin(Mesh.PRIMITIVE_TRIANGLES)
	for i in pts.size() - 1:
		var d := pts[i + 1] - pts[i]
		if d.length() < 1e-5:
			continue
		var side := Vector3(-d.z, 0, d.x).normalized() * 0.006
		for v in [pts[i] - side, pts[i] + side, pts[i + 1] + side, pts[i] - side, pts[i + 1] + side, pts[i + 1] - side]:
			im.surface_set_color(cols[i + 1])
			im.surface_add_vertex(v)
	im.surface_end()
	var sm := summary(res)
	im.surface_begin(Mesh.PRIMITIVE_LINES)
	if sm["first_single"] >= 0:
		_ring(im, pts[sm["first_single"]], 0.035, BLUE)
		_ring(im, pts[sm["first_single"]], 0.038, BLUE)
	if sm["first_fall"] >= 0:
		var p := pts[sm["first_fall"]]
		for d in [Vector3(0.03, 0, 0.03), Vector3(0.03, 0, -0.03)]:
			im.surface_set_color(RED)
			im.surface_add_vertex(p - d)
			im.surface_set_color(RED)
			im.surface_add_vertex(p + d)
	im.surface_end()


func _ring(im: ImmediateMesh, c: Vector3, r: float, col: Color) -> void:
	for k in 24:
		var a0 := TAU * k / 24.0
		var a1 := TAU * (k + 1) / 24.0
		im.surface_set_color(col)
		im.surface_add_vertex(c + Vector3(cos(a0), 0, sin(a0)) * r)
		im.surface_set_color(col)
		im.surface_add_vertex(c + Vector3(cos(a1), 0, sin(a1)) * r)


func clear() -> void:
	results = []
	(_track.mesh as ImmediateMesh).clear_surfaces()
	visible = false
