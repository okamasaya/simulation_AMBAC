extends Node3D
## Main scene: floor, light, orbit camera, one model, the joint panel, and the
## link to the AMBAC backend.
##
## Command line (after `--`):
##   --model <path>        open this glTF/GLB instead of the bundled mannequin
##   --python <path>       Python that has ambac_py installed (else $AMBAC_PYTHON / python)
##   --server <ws url>     use a backend that is already running
##   --no-server           show the model only (P0 behaviour)
##   --target <bone> <axis> <deg>   set one joint target at start (checks, demos)
##   --screenshot <png>    save one picture and quit (after the pose settles)

const DEFAULT_MODEL := "res://assets/models/mannequin.glb"

var model: Node3D
var skeleton: Skeleton3D
var bridge: RigBridge
var client: AmbacClient
var panel: JointPanel
var status: Label
var frames := 0
var last_checks := {}

var _cam: Camera3D
var _yaw := 0.15
var _pitch := -0.15
var _dist := 2.8
var _target := Vector3(0, 0.9, 0)


func _ready() -> void:
	_build_stage()
	_build_ui()
	var args := OS.get_cmdline_user_args()
	var path := _arg(args, "--model", DEFAULT_MODEL)
	open_model(path)
	if skeleton and not args.has("--no-server"):
		client = AmbacClient.new()
		add_child(client)
		client.connected.connect(_on_connected)
		client.notified.connect(_on_notified)
		client.failed.connect(func(m: String) -> void: _set_status(m))
		var server := _arg(args, "--server", "")
		if server != "":
			client.connect_to(server)
		else:
			client.start_server()
		_set_status("バックエンドを起動しています…")
	var shot := _arg(args, "--screenshot", "")
	if shot != "":
		_save_screenshot_and_quit(shot)


func _arg(args: PackedStringArray, key: String, fallback: String) -> String:
	var i := args.find(key)
	return args[i + 1] if i >= 0 and i + 1 < args.size() else fallback


func open_model(path: String) -> void:
	if model:
		model.queue_free()
	model = ModelLoader.load_model(path)
	if model == null:
		_set_status("モデルを読めません: %s" % path)
		return
	add_child(model)
	skeleton = ModelLoader.find_skeleton(model)
	if skeleton == null:
		_set_status("ボーンがありません: %s" % path)
		return
	bridge = RigBridge.new(skeleton)
	var missing := ModelLoader.missing_humanoid(skeleton)
	print("AMBAC_POSE model=%s bones=%d missing=%s" % [path, skeleton.get_bone_count(), ",".join(missing)])


# ---- backend ------------------------------------------------------------------------------------

func _on_connected(hello: Dictionary) -> void:
	_set_status("接続しました（%s, エンジン %s）。モデルを送っています…" % [hello.get("server_version", "?"), hello.get("engine", "?")])
	var reply := await client.call_async("model.load", {
		"skeleton": bridge.skeleton_json(model),
		"options": {"root": "fixed", "floor": true, "facing": "+z"},
	})
	if reply.has("error"):
		_set_status("model.load でエラー: %s" % reply["error"].get("message", ""))
		return
	var res: Dictionary = reply["result"]
	panel.set_joints(res["joints"])
	await client.call_async("stream.subscribe", {"fps": 60, "fields": ["pose", "checks"]})
	await client.call_async("sim.set_mode", {"mode": "track"})
	await client.call_async("sim.play", {"speed": 1.0})
	_set_status("準備できました：%s（%.1f kg、関節 %d）" % [res.get("name", ""), res.get("total_mass", 0.0), res["joints"].size()])
	print("AMBAC_POSE connected joints=%d" % res["joints"].size())
	var args := OS.get_cmdline_user_args()
	var i := args.find("--target")
	if i >= 0 and i + 3 < args.size():
		var ang := {args[i + 2]: deg_to_rad(float(args[i + 3]))}
		panel.targets[args[i + 1]] = ang
		panel.show_bone(args[i + 1])
		_on_angles_changed(args[i + 1], ang)


func _on_angles_changed(bone: String, angles: Dictionary) -> void:
	if client and client.is_open():
		client.notify("pose.target", {"bones": {bone: bridge.local_rotation(bone, angles)}})


func _on_notified(method: String, params: Dictionary) -> void:
	match method:
		"pose.frame":
			frames += 1
			bridge.apply_frame(params)
			# Redraw the status only when a bone changes level (reserve moves every frame).
			var checks: Dictionary = params.get("checks", {})
			var levels := {}
			for b in checks:
				levels[b] = checks[b]["level"]
			if levels.hash() != last_checks.hash():
				last_checks = levels
				_show_checks(checks)
		"sim.stopped", "log":
			_set_status("%s: %s" % [method, params.get("message", params.get("reason", ""))])


func _show_checks(checks: Dictionary) -> void:
	if checks.is_empty():
		_set_status("すべての関節が可動域の中で止まれています")
		return
	var parts := []
	for b in checks:
		var c: Dictionary = checks[b]
		parts.append("%s %s（余裕 %.0f°）" % [b, "黄" if c["level"] == "warn" else "赤", rad_to_deg(c.get("reserve", 0.0))])
	_set_status("可動域の端の外：" + "、".join(parts))


# ---- stage and UI -------------------------------------------------------------------------------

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


func _build_ui() -> void:
	var layer := CanvasLayer.new()
	add_child(layer)
	var root := VBoxContainer.new()
	root.set_anchors_preset(Control.PRESET_FULL_RECT)
	root.mouse_filter = Control.MOUSE_FILTER_IGNORE
	layer.add_child(root)
	var row := HBoxContainer.new()
	row.size_flags_vertical = Control.SIZE_EXPAND_FILL
	row.mouse_filter = Control.MOUSE_FILTER_IGNORE
	root.add_child(row)
	var spacer := Control.new()
	spacer.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	spacer.mouse_filter = Control.MOUSE_FILTER_IGNORE
	row.add_child(spacer)
	panel = JointPanel.new()
	panel.angles_changed.connect(_on_angles_changed)
	row.add_child(panel)
	var bar := PanelContainer.new()
	root.add_child(bar)
	status = Label.new()
	status.text = ""
	bar.add_child(status)


func _set_status(text: String) -> void:
	if status:
		status.text = text
	print("AMBAC_POSE status=", text)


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


## For checks without a person: wait until the pose has settled (about 2 s of
## frames when a backend is used), save a PNG, quit.
func _save_screenshot_and_quit(out_path: String) -> void:
	var t0 := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t0 < 20000:
		await get_tree().process_frame
		if client == null and Time.get_ticks_msec() - t0 > 300:
			break
		if client != null and frames >= 150:
			break
	await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	img.save_png(out_path)
	print("AMBAC_POSE screenshot=%s frames=%d" % [out_path, frames])
	get_tree().quit()
