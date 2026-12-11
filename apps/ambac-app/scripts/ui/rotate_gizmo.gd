class_name RotateGizmo
extends Node3D
## Pick a joint by clicking near it, then drag one of its rings to turn it.
##
## One ring per joint axis of the bone (x red, y green, z blue), drawn about the
## hinge axes in the same order as the backend (intrinsic x, then y, then z;
## RigBridge.joint_axes). Dragging a ring turns that axis by the angle the mouse
## sweeps around the joint, measured in the ring's plane.
## Mouse: left click = pick / drag. Touch works the same (one finger).

signal bone_picked(bone: String)
signal angle_dragged(bone: String, axis: String, delta: float)

const RADIUS := 0.13
const PICK_PX := 22.0          # click this close to a joint to pick it
const RING_PX := 9.0           # click this close to a ring to grab it
const SEGMENTS := 64
const COLORS := {"x": Color(0.95, 0.35, 0.32), "y": Color(0.40, 0.85, 0.40), "z": Color(0.38, 0.55, 1.0)}

var bridge: RigBridge
var camera: Camera3D
var bones: PackedStringArray = []      # bones that can be picked (have joints)
var axes_of := {}                      # bone -> Array of axis names it has
var angles_of: Callable                # func(bone) -> {axis: rad}
var bone := ""

var _rings := {}                       # axis -> MeshInstance3D
var _drag_axis := ""
var _drag_prev := Vector3.ZERO


func _ready() -> void:
	for a in COLORS:
		var m := MeshInstance3D.new()
		m.mesh = ImmediateMesh.new()
		var mat := StandardMaterial3D.new()
		mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		mat.albedo_color = COLORS[a]
		mat.no_depth_test = true
		mat.render_priority = 2
		m.material_override = mat
		add_child(m)
		_rings[a] = m


func select(b: String) -> void:
	bone = b
	redraw()


func center() -> Vector3:
	var i := bridge.skeleton.find_bone(bone)
	return bridge.skeleton.global_transform * bridge.skeleton.get_bone_global_pose(i).origin


func world_axes() -> Dictionary:
	var ax := bridge.joint_axes(bone, angles_of.call(bone))
	var basis := bridge.skeleton.global_transform.basis
	var out := {}
	for a in ax:
		out[a] = (basis * ax[a]).normalized()
	return out


func redraw() -> void:
	var have: Array = axes_of.get(bone, [])
	if bone == "" or bridge == null or bridge.skeleton.find_bone(bone) < 0:
		for a in _rings:
			_rings[a].visible = false
		return
	var c := center()
	var ax := world_axes()
	for a in _rings:
		var m: MeshInstance3D = _rings[a]
		m.visible = a in have
		if not m.visible:
			continue
		var im := m.mesh as ImmediateMesh
		im.clear_surfaces()
		im.surface_begin(Mesh.PRIMITIVE_LINE_STRIP)
		for p in ring_points(c, ax[a], RADIUS if _drag_axis != a else RADIUS * 1.08):
			im.surface_add_vertex(p)
		im.surface_end()


static func ring_points(c: Vector3, n: Vector3, r: float) -> PackedVector3Array:
	var u := n.cross(Vector3.UP if absf(n.dot(Vector3.UP)) < 0.9 else Vector3.RIGHT).normalized()
	var v := n.cross(u)
	var pts := PackedVector3Array()
	for k in SEGMENTS + 1:
		var t := TAU * k / SEGMENTS
		pts.append(c + r * (cos(t) * u + sin(t) * v))
	return pts


## Signed angle [rad] about n from the point under screen position a to the one under b,
## both taken on the plane through c with normal n (the ring's plane).
static func sweep(cam: Camera3D, c: Vector3, n: Vector3, a: Vector2, b: Vector2) -> float:
	var pa = Plane(n, c).intersects_ray(cam.project_ray_origin(a), cam.project_ray_normal(a))
	var pb = Plane(n, c).intersects_ray(cam.project_ray_origin(b), cam.project_ray_normal(b))
	if pa == null or pb == null:
		return 0.0
	var va: Vector3 = pa - c
	var vb: Vector3 = pb - c
	if va.length() < 1e-4 or vb.length() < 1e-4:
		return 0.0
	return va.signed_angle_to(vb, n)


## Returns true when the event was used (so the camera does not orbit).
func handle_input(event: InputEvent) -> bool:
	if camera == null or bridge == null:
		return false
	if event is InputEventMouseButton and event.button_index == MOUSE_BUTTON_LEFT:
		if event.pressed:
			var a := _ring_under(event.position)
			if a != "":
				_drag_axis = a
				_drag_prev = Vector3(event.position.x, event.position.y, 0)
				redraw()
				return true
			var b := _bone_under(event.position)
			if b != "":
				select(b)
				bone_picked.emit(b)
				return true
		elif _drag_axis != "":
			_drag_axis = ""
			redraw()
			return true
	elif event is InputEventMouseMotion and _drag_axis != "":
		var ax := world_axes()
		var prev := Vector2(_drag_prev.x, _drag_prev.y)
		var d := sweep(camera, center(), ax[_drag_axis], prev, event.position)
		_drag_prev = Vector3(event.position.x, event.position.y, 0)
		if absf(d) > 0.0:
			angle_dragged.emit(bone, _drag_axis, d)
		return true
	return false


func _ring_under(pos: Vector2) -> String:
	if bone == "":
		return ""
	var c := center()
	var ax := world_axes()
	var best := ""
	var best_d := RING_PX
	for a in axes_of.get(bone, []):
		var pts := ring_points(c, ax[a], RADIUS)
		for k in SEGMENTS:
			if camera.is_position_behind(pts[k]):
				continue
			var p := camera.unproject_position(pts[k])
			var q := camera.unproject_position(pts[k + 1])
			var d := Geometry2D.get_closest_point_to_segment(pos, p, q).distance_to(pos)
			if d < best_d:
				best_d = d
				best = a
	return best


func _bone_under(pos: Vector2) -> String:
	var best := ""
	var best_d := PICK_PX
	for b in bones:
		var i := bridge.skeleton.find_bone(b)
		if i < 0:
			continue
		var w := bridge.skeleton.global_transform * bridge.skeleton.get_bone_global_pose(i).origin
		if camera.is_position_behind(w):
			continue
		var d := camera.unproject_position(w).distance_to(pos)
		if d < best_d:
			best_d = d
			best = b
	return best
