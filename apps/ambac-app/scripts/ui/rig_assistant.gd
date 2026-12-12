class_name RigAssistant
extends Node3D
## The rig assistant on screen: shown when the opened model has no skeleton.
## The person clicks the 14 landmarks (AutoRig.LANDMARKS) in order; each click puts a ball at
## the point inside the body. "一つ戻る" takes the last one back. When all 14 are in, `ready_to_rig`
## is emitted and main asks where to save the GLB (AutoRig does the rest).

signal progress(text: String)
signal ready_to_rig

var camera: Camera3D
var model: Node3D
var points := {}                 # landmark -> Vector3 (model space)
var _order: Array[String] = []
var _tris := PackedVector3Array()
var _balls: Array[MeshInstance3D] = []


func start(m: Node3D) -> void:
	model = m
	points.clear()
	_order.clear()
	for b in _balls:
		b.queue_free()
	_balls.clear()
	_tris = AutoRig.triangles(model)
	visible = true
	_tell()


func active() -> bool:
	return visible and model != null


## Index in AutoRig.LANDMARKS of the next one to click (-1 when all are in).
func next_landmark() -> int:
	for i in AutoRig.LANDMARKS.size():
		if not points.has(AutoRig.LANDMARKS[i][0]):
			return i
	return -1


func stop() -> void:
	visible = false
	model = null
	for b in _balls:
		b.queue_free()
	_balls.clear()


## A left click (screen position). True when it was used.
func click(screen_pos: Vector2) -> bool:
	var nl := next_landmark()
	if not active() or nl < 0:
		return false
	var from := camera.project_ray_origin(screen_pos)
	var dir := camera.project_ray_normal(screen_pos)
	var inv := model.global_transform.affine_inverse()
	var p: Variant = AutoRig.interior_point(_tris, inv * from, (inv.basis * dir).normalized())
	if p == null:
		progress.emit("体の上をクリックしてください（いま：%s）" % AutoRig.LANDMARKS[nl][1])
		return true
	add_point(AutoRig.LANDMARKS[nl][0], p)
	return true


func add_point(key: String, p: Vector3) -> void:
	points[key] = p
	_order.append(key)
	var ball := MeshInstance3D.new()
	var s := SphereMesh.new()
	s.radius = 0.018
	s.height = 0.036
	ball.mesh = s
	var mat := StandardMaterial3D.new()
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.albedo_color = Color(1.0, 0.55, 0.15)
	mat.no_depth_test = true
	ball.material_override = mat
	add_child(ball)
	ball.global_position = model.global_transform * p
	_balls.append(ball)
	_tell()


func undo() -> void:
	if _order.is_empty():
		return
	points.erase(_order.pop_back())
	_balls.pop_back().queue_free()
	_tell()


func _tell() -> void:
	var n := next_landmark()
	if n < 0:
		progress.emit("骨組みアシスタント：14 か所そろいました。「骨を入れて保存」で GLB に保存して動かせます。")
		ready_to_rig.emit()
	else:
		progress.emit("骨組みアシスタント（%d/14）：%s をクリック。体の中心に印が付きます（右ドラッグでカメラ、「一つ戻る」でやり直し）" % [points.size() + 1, AutoRig.LANDMARKS[n][1]])


## The rigged scene (a new Node3D; the model itself is not changed).
func build(name: String) -> Node3D:
	return AutoRig.build_scene(model, AutoRig.fit_joints(points), name)
