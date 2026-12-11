class_name JudgeView
extends Node3D
## Draws the still-pose checks in the 3D view (contract v0.2):
## - check.stand: support polygon on the floor and the body's CoM (a ball, a plumb line and a dot
##   on the floor). Green when the CoM is over the polygon, red when it is not.
## - check.hold: a ball on each joint, coloured by how much of its torque limit holding the pose takes
##   (green < 50 %, yellow 50-100 %, red > 100 %).
## - range margin (no backend call): the same balls coloured by how close each joint is to the end
##   of its range (red < 10 % of the room left, yellow < 30 %, green otherwise). Switch with `mode`.

const GREEN := Color(0.30, 0.80, 0.45)
const YELLOW := Color(0.95, 0.78, 0.25)
const RED := Color(0.92, 0.30, 0.28)

var _poly := MeshInstance3D.new()
var _plumb := MeshInstance3D.new()
var _com := MeshInstance3D.new()
var _joint_balls := {}          # bone -> MeshInstance3D
var mode := "hold"              # "hold" (torque ratio) or "rom" (margin to the range end)
const ROM_RED := 0.1            # share of the room left to the range end
const ROM_YELLOW := 0.3


func _ready() -> void:
	for m in [_poly, _plumb]:
		m.mesh = ImmediateMesh.new()
		m.material_override = _flat(Color.WHITE)
		add_child(m)
	var ball := SphereMesh.new()
	ball.radius = 0.035
	ball.height = 0.07
	_com.mesh = ball
	_com.material_override = _flat(Color.WHITE)
	add_child(_com)
	visible = false


func _flat(c: Color) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.albedo_color = c
	m.no_depth_test = true
	m.render_priority = 1
	return m


## result = check.stand result.
func show_stand(r: Dictionary) -> void:
	visible = true
	var col := GREEN if r.get("standing", false) else RED
	var c: Array = r["com"]
	var com := Vector3(c[0], c[1], c[2])
	_com.position = com
	(_com.material_override as StandardMaterial3D).albedo_color = col
	var im := _poly.mesh as ImmediateMesh
	im.clear_surfaces()
	var sup: Array = r.get("support", [])
	if sup.size() >= 2:
		im.surface_begin(Mesh.PRIMITIVE_LINE_STRIP)
		for p in sup + [sup[0]]:
			im.surface_add_vertex(Vector3(p[0], p[1] + 0.003, p[2]))
		im.surface_end()
	(_poly.material_override as StandardMaterial3D).albedo_color = col
	var fy: float = sup[0][1] if sup.size() > 0 else 0.0
	var pl := _plumb.mesh as ImmediateMesh
	pl.clear_surfaces()
	pl.surface_begin(Mesh.PRIMITIVE_LINES)
	pl.surface_add_vertex(com)
	pl.surface_add_vertex(Vector3(com.x, fy + 0.003, com.z))
	# a small cross on the floor under the CoM
	for d in [Vector3(0.04, 0, 0), Vector3(0, 0, 0.04)]:
		pl.surface_add_vertex(Vector3(com.x, fy + 0.003, com.z) - d)
		pl.surface_add_vertex(Vector3(com.x, fy + 0.003, com.z) + d)
	pl.surface_end()
	(_plumb.material_override as StandardMaterial3D).albedo_color = col


static func ratio_color(ratio: float) -> Color:
	if ratio > 1.0:
		return RED
	if ratio >= 0.5:
		return YELLOW
	return GREEN


## result = check.hold result; balls follow the skeleton's current pose.
func show_hold(r: Dictionary, skel: Skeleton3D) -> void:
	var worst := {}
	for j in r.get("joints", []):
		var b: String = j["bone"]
		worst[b] = maxf(worst.get(b, 0.0), float(j["ratio"]))
	for b in worst:
		_ball(b).albedo_color = ratio_color(worst[b])
	follow(skel)


static func rom_color(share: float) -> Color:
	if share < ROM_RED:
		return RED
	if share < ROM_YELLOW:
		return YELLOW
	return GREEN


## Margin to a range end per bone: {bone: {"margin": rad, "share": 0..1}}, the smallest over the
## bone's axes. limits = bone -> {axis: {lo, hi}}, angles = bone -> {axis: rad}; angles are
## clamped to the range first, as pose.set does. share = margin / room, where room is how far
## that end is from the rest angle (0) - so a small-range joint (neck, collarbone) is not yellow
## at rest, and a joint pushed most of the way to its end is red whatever its range.
## An end that sits at the rest angle (a straight knee or elbow) is a natural stop, not a strain,
## so it is not counted; otherwise every model would show red knees in its rest pose.
static func rom_margins(limits: Dictionary, angles: Dictionary) -> Dictionary:
	var out := {}
	for b in limits:
		var best := {"margin": INF, "share": INF}
		var t: Dictionary = angles.get(b, {})
		for a in limits[b]:
			var lo: float = limits[b][a]["lo"]
			var hi: float = limits[b][a]["hi"]
			var q := clampf(t.get(a, 0.0), lo, hi)
			for e in [[lo, q - lo], [hi, hi - q]]:
				var room := absf(e[0])
				if room > 1e-6 and e[1] / room < best["share"]:
					best = {"margin": e[1], "share": e[1] / room}
		out[b] = best
	return out


## Colour the joint balls by margin to the range end (see rom_margins).
func show_rom(limits: Dictionary, angles: Dictionary, skel: Skeleton3D) -> Dictionary:
	visible = true
	var m := rom_margins(limits, angles)
	for b in m:
		_ball(b).albedo_color = rom_color(m[b]["share"])
	follow(skel)
	return m


func clear_balls() -> void:
	for b in _joint_balls:
		_joint_balls[b].queue_free()
	_joint_balls.clear()


func _ball(b: String) -> StandardMaterial3D:
	if not _joint_balls.has(b):
		var m := MeshInstance3D.new()
		var s := SphereMesh.new()
		s.radius = 0.022
		s.height = 0.044
		m.mesh = s
		m.material_override = _flat(GREEN)
		add_child(m)
		_joint_balls[b] = m
	return _joint_balls[b].material_override as StandardMaterial3D


## Keep the joint balls on the bones (call after the skeleton moves).
func follow(skel: Skeleton3D) -> void:
	for b in _joint_balls:
		var i := skel.find_bone(b)
		if i >= 0:
			_joint_balls[b].global_position = skel.global_transform * skel.get_bone_global_pose(i).origin
