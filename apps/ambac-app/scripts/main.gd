extends Node3D
## P0 main scene: floor, light, orbit camera, and one model.
## Model path: the bundled mannequin, or `-- --model <path>` on the command line.

const DEFAULT_MODEL := "res://assets/models/mannequin.glb"

var model: Node3D
var skeleton: Skeleton3D
var _cam: Camera3D
var _yaw := 0.4
var _pitch := -0.15
var _dist := 2.8
var _target := Vector3(0, 0.9, 0)


func _ready() -> void:
	_build_stage()
	var path := DEFAULT_MODEL
	var args := OS.get_cmdline_user_args()
	var i := args.find("--model")
	if i >= 0 and i + 1 < args.size():
		path = args[i + 1]
	open_model(path)
	var k := args.find("--screenshot")
	if k >= 0 and k + 1 < args.size():
		_save_screenshot_and_quit(args[k + 1])


## For checks without a person: render a few frames, save a PNG, quit.
func _save_screenshot_and_quit(out_path: String) -> void:
	for n in 10:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	img.save_png(out_path)
	print("AMBAC_POSE screenshot=%s" % out_path)
	get_tree().quit()


func open_model(path: String) -> void:
	if model:
		model.queue_free()
	model = ModelLoader.load_model(path)
	if model == null:
		return
	add_child(model)
	skeleton = ModelLoader.find_skeleton(model)
	if skeleton == null:
		push_warning("No Skeleton3D in %s" % path)
		return
	var missing := ModelLoader.missing_humanoid(skeleton)
	print("AMBAC_POSE model=%s bones=%d missing=%s" % [path, skeleton.get_bone_count(), ",".join(missing)])


func _build_stage() -> void:
	var env := WorldEnvironment.new()
	env.environment = Environment.new()
	env.environment.background_mode = Environment.BG_COLOR
	env.environment.background_color = Color(0.13, 0.14, 0.16)
	env.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.environment.ambient_light_color = Color(0.35, 0.37, 0.42)
	add_child(env)

	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-50, 35, 0)
	sun.light_energy = 0.75
	sun.shadow_enabled = true
	add_child(sun)

	var floor_mesh := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(6, 6)
	floor_mesh.mesh = plane
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.32, 0.34, 0.38)
	floor_mesh.material_override = mat
	add_child(floor_mesh)

	_cam = Camera3D.new()
	add_child(_cam)
	_update_camera()


func _update_camera() -> void:
	var dir := Vector3(sin(_yaw) * cos(_pitch), -sin(_pitch), cos(_yaw) * cos(_pitch))
	_cam.position = _target + dir * _dist
	_cam.look_at(_target)


func _unhandled_input(event: InputEvent) -> void:
	# Right drag = orbit, wheel = zoom (mouse); one-finger drag = orbit (touch).
	if event is InputEventMouseMotion and event.button_mask & MOUSE_BUTTON_MASK_RIGHT:
		_orbit(event.relative)
	elif event is InputEventScreenDrag:
		_orbit(event.relative)
	elif event is InputEventMouseButton and event.pressed:
		if event.button_index == MOUSE_BUTTON_WHEEL_UP:
			_dist = max(0.8, _dist * 0.9)
		elif event.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			_dist = min(12.0, _dist * 1.1)
		_update_camera()


func _orbit(rel: Vector2) -> void:
	_yaw -= rel.x * 0.008
	_pitch = clamp(_pitch - rel.y * 0.008, -1.3, 1.3)
	_update_camera()
