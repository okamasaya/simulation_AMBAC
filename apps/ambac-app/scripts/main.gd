extends Node3D
## Main scene: floor, light, orbit camera, one model, the joint panel, and the
## link to the AMBAC backend.
##
## Command line (after `--`):
##   --model <path>        open this glTF/GLB instead of the bundled mannequin
##   --python <path>       Python that has ambac_py installed (else $AMBAC_PYTHON / python)
##   --server <ws url>     use a backend that is already running
##   --no-server           show the model only (P0 behaviour)
##   --target <bone> <axis> <deg>   set one joint at start (checks, demos)
##   --pose bone:axis:deg,...       set several joints at start
##   --load-pose <json>    load a pose file after connecting
##   --save-pose <json>    save the pose after the first check (tests)
##   --color rom|hold      joint ball colours: margin to the range end, or torque ratio (default)
##   --rig-points <json>   rig assistant: landmarks {"headTop": [x, y, z], ...} instead of clicks
##   --rig-out <glb>       rig assistant: once all 14 are in, save here and open it (no dialog)
##   --mass volume|table   body part masses from the model's volume, or the average-person table
##   --screenshot <png>    save one picture and quit (after the pose settles)

const DEFAULT_MODEL := "res://assets/models/mannequin.glb"
const DENSITY := 1000.0          # kg/m3, a body is about this (1010-1070 for people)

var model: Node3D
var skeleton: Skeleton3D
var bridge: RigBridge
var client: AmbacClient
var panel: JointPanel
var judge: JudgeView
var gizmo: RotateGizmo
var rigger: RigAssistant
var _rig_btns: Array[Button] = []
var model_name := ""
var _dialog: FileDialog
var status: Label
var frames := 0
var checks_done := 0
var _check_timer: Timer
var _checking := false
var _check_again := false
var _last_hold := {}
var _color_btn: Button
var _mass_btn: Button
var mass_mode := "table"        # "table" (average person, from the height) or "volume" (the mesh)
var _mass_note := ""

var _cam: Camera3D
var _yaw := 0.15
var _pitch := -0.15
var _dist := 2.8
var _target := Vector3(0, 0.9, 0)


func _ready() -> void:
	_build_stage()
	_build_ui()
	judge = JudgeView.new()
	add_child(judge)
	_check_timer = Timer.new()
	_check_timer.one_shot = true
	_check_timer.wait_time = 0.15      # check once the slider rests
	_check_timer.timeout.connect(_run_checks)
	add_child(_check_timer)
	gizmo = RotateGizmo.new()
	gizmo.camera = _cam
	gizmo.angles_of = func(b: String) -> Dictionary: return panel.targets.get(b, {})
	gizmo.bone_picked.connect(func(b: String) -> void: panel.show_bone(b))
	gizmo.angle_dragged.connect(_on_angle_dragged)
	add_child(gizmo)
	panel.bone_selected.connect(func(b: String) -> void: gizmo.select(b))
	rigger = RigAssistant.new()
	rigger.camera = _cam
	rigger.visible = false
	rigger.progress.connect(_set_status)
	rigger.ready_to_rig.connect(_on_ready_to_rig)
	add_child(rigger)
	var args := OS.get_cmdline_user_args()
	judge.mode = _arg(args, "--color", "hold")
	mass_mode = _arg(args, "--mass", "table")
	_update_mass_btn()
	_update_color_btn()
	var path := _arg(args, "--model", DEFAULT_MODEL)
	open_model(path)
	if skeleton and not args.has("--no-server"):
		_ensure_client()
	var rp := _arg(args, "--rig-points", "")
	if rp != "" and rigger.active():
		var pts: Variant = JSON.parse_string(FileAccess.get_file_as_string(rp))
		if pts is Dictionary:
			for lm in AutoRig.LANDMARKS:
				if pts.has(lm[0]):
					var a: Array = pts[lm[0]]
					rigger.add_point(lm[0], Vector3(a[0], a[1], a[2]))
	var shot := _arg(args, "--screenshot", "")
	if shot != "":
		_save_screenshot_and_quit(shot)


func _ensure_client() -> void:
	if client:
		return
	var args := OS.get_cmdline_user_args()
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
	model_name = path.get_file().get_basename()
	skeleton = ModelLoader.find_skeleton(model)
	_show_rig_buttons(skeleton == null)
	panel.visible = skeleton != null
	if skeleton == null:
		# no bones (a photo scan, a statue): the rig assistant puts them in
		bridge = null
		gizmo.bridge = null
		gizmo.bones = PackedStringArray()
		judge.visible = false
		judge.clear_balls()
		_yaw = 0.0
		_pitch = -0.05
		_update_camera()
		rigger.start(model)
		print("AMBAC_POSE model=%s bones=0 rig_assistant=on" % path)
		return
	rigger.stop()
	bridge = RigBridge.new(skeleton)
	gizmo.bridge = bridge
	var missing := ModelLoader.missing_humanoid(skeleton)
	print("AMBAC_POSE model=%s bones=%d missing=%s" % [path, skeleton.get_bone_count(), ",".join(missing)])


# ---- backend ------------------------------------------------------------------------------------

func _on_connected(hello: Dictionary) -> void:
	_set_status("接続しました（%s, エンジン %s）。モデルを送っています…" % [hello.get("server_version", "?"), hello.get("engine", "?")])
	if not await _send_model():
		return
	await client.call_async("stream.subscribe", {"fps": 60, "fields": ["pose"]})
	var args := OS.get_cmdline_user_args()
	var lp := _arg(args, "--load-pose", "")
	if lp != "":
		load_pose(lp)
	var i := args.find("--target")
	if i >= 0 and i + 3 < args.size():
		var ang := {args[i + 2]: deg_to_rad(float(args[i + 3]))}
		panel.targets[args[i + 1]] = ang
		panel.show_bone(args[i + 1])
		_on_angles_changed(args[i + 1], ang)
	# more targets: --pose bone:axis:deg,bone:axis:deg,...
	var k := args.find("--pose")
	if k >= 0 and k + 1 < args.size():
		var bones := {}
		for item in args[k + 1].split(","):
			var p := item.split(":")
			if p.size() == 3:
				if not panel.targets.has(p[0]):
					panel.targets[p[0]] = {}
				panel.targets[p[0]][p[1]] = deg_to_rad(float(p[2]))
				bones[p[0]] = true
		for b in bones:
			_on_angles_changed(b, panel.targets[b])
		panel.show_bone(panel.current_bone())
	_check_timer.start()


## Send the current model to the backend; true when it was accepted.
func _send_model() -> bool:
	var options := {"root": "fixed", "floor": true, "facing": "+z"}
	_mass_note = ""
	if mass_mode == "volume":
		var mp := MassProps.measure(AutoRig.triangles(model), MassProps.segments_of(skeleton, model))
		var rows: int = mp["rows"] + mp["odd_rows"]
		print("AMBAC_POSE mass volume=%.5f rows=%d odd=%d" % [mp["volume"], rows, mp["odd_rows"]])
		if mp["props"].is_empty() or mp["odd_rows"] > 0.05 * rows:
			_mass_note = "（体積を測れませんでした：表面に穴があるようです。平均値を使います）"
		else:
			options["mass_props"] = mp["props"]
			options["density"] = DENSITY
			if mp["odd_rows"] > 0:
				_mass_note = "（表面の穴のため %d 列を除いて測りました）" % mp["odd_rows"]
	var reply := await client.call_async("model.load", {
		"skeleton": bridge.skeleton_json(model),
		"options": options,
	})
	if reply.has("error"):
		_set_status("model.load でエラー: %s" % reply["error"].get("message", ""))
		return false
	var res: Dictionary = reply["result"]
	panel.targets.clear()
	panel.set_joints(res["joints"])
	gizmo.bones = PackedStringArray(panel.joints_by_bone.keys())
	gizmo.axes_of.clear()
	for b in panel.joints_by_bone:
		gizmo.axes_of[b] = panel.joints_by_bone[b].keys()
	gizmo.select(panel.current_bone())
	await client.call_async("sim.set_mode", {"mode": "track"})
	await client.call_async("sim.play", {"speed": 1.0})
	var src := "体積から" if res.get("mass_source", "table") == "volume" else "身長からの平均値"
	_set_status("準備できました：%s（%.1f kg、%s、関節 %d）%s" % [model_name, res.get("total_mass", 0.0), src, res["joints"].size(), _mass_note])
	print("AMBAC_POSE connected joints=%d" % res["joints"].size())
	_check_timer.start()
	return true


func _on_angle_dragged(bone: String, axis: String, delta: float) -> void:
	if not panel.targets.has(bone):
		panel.targets[bone] = {}
	var a: float = panel.targets[bone].get(axis, 0.0) + delta
	panel.targets[bone][axis] = clampf(a, -PI, PI)
	panel.show_bone(bone)
	_on_angles_changed(bone, panel.targets[bone])


## Every bone with joints, at the panel's angles (bones without angles go back to rest).
func _send_all_targets() -> void:
	var bones := {}
	for b in panel.joints_by_bone:
		bones[b] = bridge.local_rotation(b, panel.targets.get(b, {}))
	var msg := await client.call_async("pose.set", {"bones": bones})
	if msg.has("result"):
		bridge.apply_frame(msg["result"])
	_check_timer.start()


func save_pose(path: String) -> void:
	var err := PoseFile.save(path, model_name, panel.targets, bridge)
	_set_status("ポーズを保存しました：%s" % path if err == OK else "保存できません（%d）：%s" % [err, path])


func load_pose(path: String) -> void:
	var r := PoseFile.load_file(path)
	if r.has("error"):
		_set_status(r["error"])
		return
	panel.targets = r["angles"]
	panel.show_bone(panel.current_bone())
	await _send_all_targets()
	var note := "" if r["model"] in ["", model_name] else "（%s 用のファイル）" % r["model"]
	_set_status("ポーズを読み込みました%s：%s" % [note, path])


func open_model_and_send(path: String) -> void:
	open_model(path)
	if not skeleton:
		return
	if client and client.is_open():
		judge.visible = false
		judge.clear_balls()
		await _send_model()
	elif not OS.get_cmdline_user_args().has("--no-server"):
		_ensure_client()


# ---- rig assistant ------------------------------------------------------------------------------

func _on_ready_to_rig() -> void:
	for b in _rig_btns:
		b.disabled = false
	var out := _arg(OS.get_cmdline_user_args(), "--rig-out", "")
	if out != "":
		_rig_save.call_deferred(out)


func _ask_rig_save() -> void:
	if rigger.points.size() < AutoRig.LANDMARKS.size():
		_set_status("まだ %d か所です。14 か所クリックしてから保存してください。" % rigger.points.size())
		return
	_file_dialog(FileDialog.FILE_MODE_SAVE_FILE, ["*.glb ; glTF バイナリ"], _rig_save)


func _rig_save(path: String) -> void:
	if not path.get_extension().to_lower() in ["glb", "gltf"]:
		path += ".glb"
	var scene := rigger.build(model_name + "_rigged")
	var err := AutoRig.save_glb(scene, path)
	scene.free()
	if err != OK:
		_set_status("保存できません（%d）：%s" % [err, path])
		return
	print("AMBAC_POSE rigged=%s" % path)
	mass_mode = "volume"            # a scan is one closed surface: its own masses are better
	_update_mass_btn()
	_set_status("骨を入れて保存しました：%s" % path)
	open_model_and_send(path)


func _show_rig_buttons(on: bool) -> void:
	for b in _rig_btns:
		b.visible = on
	if on and _rig_btns.size() > 1:
		_rig_btns[1].disabled = true


## Posing is still: the pose is placed at once (pose.set, clamped to the ranges),
## then the stand / hold checks run when the slider rests.
func _on_angles_changed(bone: String, angles: Dictionary) -> void:
	if not (client and client.is_open()):
		return
	client.request("pose.set", {"bones": {bone: bridge.local_rotation(bone, angles)}},
		func(msg: Dictionary) -> void:
			if msg.has("result"):
				bridge.apply_frame(msg["result"]))
	_check_timer.start()


func _run_checks() -> void:
	if _checking:
		_check_again = true
		return
	_checking = true
	var st := await client.call_async("check.stand", {"use": "target"})
	var hd := await client.call_async("check.hold", {"use": "target"})
	_checking = false
	if st.has("result") and hd.has("result"):
		var s: Dictionary = st["result"]
		var h: Dictionary = hd["result"]
		model.position.y = s.get("lift", 0.0)      # set the body down on the floor, as the check does
		judge.show_stand(s)
		_last_hold = h
		var joint_note := _paint_joints()
		checks_done += 1
		var w: Dictionary = h.get("worst", {})
		_set_status(joint_note + "%s（重心の余裕 %+.1f cm、床に触れているもの：%s）　一番きつい関節：%s %d%%%s" % [
			"立てる" if s["standing"] else "倒れる", 100.0 * s["margin"], "、".join(s["contacts"]),
			w.get("name", "-"), roundi(100.0 * w.get("ratio", 0.0)), "（保てない）" if not h["ok"] else ""])
		print("AMBAC_POSE stand=%s margin=%.4f hold_ok=%s worst=%s" % [s["standing"], s["margin"], h["ok"], w.get("name", "")])
		var sp := _arg(OS.get_cmdline_user_args(), "--save-pose", "")
		if sp != "" and checks_done == 1:
			save_pose(sp)
	if _check_again:
		_check_again = false
		_run_checks()


## Joint balls: torque ratio (check.hold) or margin to the range end. Returns a status prefix.
func _paint_joints() -> String:
	if judge.mode == "rom":
		var m := judge.show_rom(panel.joints_by_bone, panel.targets, skeleton)
		var tight := ""
		var least := INF
		for b in m:
			if m[b]["share"] < least:
				least = m[b]["share"]
				tight = b
		if tight == "":
			return ""
		var deg := rad_to_deg(m[tight]["margin"])
		print("AMBAC_POSE rom_tight=%s margin_deg=%.1f share=%.3f" % [tight, deg, least])
		return "【可動域の余裕】端に一番近い関節：%s あと %.0f°　" % [tight, deg]
	if not _last_hold.is_empty():
		judge.show_hold(_last_hold, skeleton)
	return ""


func _toggle_color() -> void:
	judge.mode = "rom" if judge.mode == "hold" else "hold"
	_update_color_btn()
	if skeleton and judge.visible:
		_paint_joints()
		_check_timer.start()


func _toggle_mass() -> void:
	mass_mode = "volume" if mass_mode == "table" else "table"
	_update_mass_btn()
	if client and client.is_open() and skeleton:
		var keep: Dictionary = panel.targets.duplicate(true)
		if await _send_model():
			panel.targets = keep
			panel.show_bone(panel.current_bone())
			await _send_all_targets()


func _update_mass_btn() -> void:
	if _mass_btn:
		_mass_btn.text = "重さ：体積から" if mass_mode == "volume" else "重さ：平均値"


func _update_color_btn() -> void:
	if _color_btn:
		_color_btn.text = "関節の色：可動域の余裕" if judge.mode == "rom" else "関節の色：トルクの負担"


func _on_notified(method: String, params: Dictionary) -> void:
	match method:
		"pose.frame":
			frames += 1
			bridge.apply_frame(params)
		"sim.stopped", "log":
			_set_status("%s: %s" % [method, params.get("message", params.get("reason", ""))])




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
	var top := HBoxContainer.new()
	root.add_child(top)
	for item in [["モデルを開く", _ask_model], ["ポーズを保存", _ask_save], ["ポーズを読み込む", _ask_load], ["素材の出典", _show_credits]]:
		var btn := Button.new()
		btn.text = item[0]
		btn.pressed.connect(item[1])
		top.add_child(btn)
	for item in [["一つ戻る", func() -> void: rigger.undo()], ["骨を入れて保存", _ask_rig_save]]:
		var rb := Button.new()
		rb.text = item[0]
		rb.pressed.connect(item[1])
		rb.visible = false
		top.add_child(rb)
		_rig_btns.append(rb)
	_mass_btn = Button.new()
	_mass_btn.pressed.connect(_toggle_mass)
	top.add_child(_mass_btn)
	_color_btn = Button.new()
	_color_btn.pressed.connect(_toggle_color)
	top.add_child(_color_btn)
	_dialog = FileDialog.new()
	_dialog.access = FileDialog.ACCESS_FILESYSTEM
	_dialog.use_native_dialog = true
	_dialog.size = Vector2i(800, 520)
	layer.add_child(_dialog)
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


func _file_dialog(mode: FileDialog.FileMode, filters: PackedStringArray, done: Callable) -> void:
	for c in _dialog.file_selected.get_connections():
		_dialog.file_selected.disconnect(c["callable"])
	_dialog.file_mode = mode
	_dialog.filters = filters
	_dialog.file_selected.connect(done, CONNECT_ONE_SHOT)
	_dialog.popup_centered()


func _ask_model() -> void:
	_file_dialog(FileDialog.FILE_MODE_OPEN_FILE, ["*.glb, *.gltf ; glTF"], open_model_and_send)


func _ask_save() -> void:
	_file_dialog(FileDialog.FILE_MODE_SAVE_FILE, ["*.json ; ポーズ"], save_pose)


func _ask_load() -> void:
	_file_dialog(FileDialog.FILE_MODE_OPEN_FILE, ["*.json ; ポーズ"], load_pose)


func _show_credits() -> void:
	var text := FileAccess.get_file_as_string("res://assets/models/SOURCES.md")
	if text == "":
		text = "同梱モデル：mannequin.glb（このアプリで生成、CC0 1.0）"
	var dlg := AcceptDialog.new()
	dlg.title = "素材の出典とライセンス"
	var lbl := RichTextLabel.new()
	lbl.text = text
	lbl.custom_minimum_size = Vector2(720, 420)
	lbl.selection_enabled = true
	dlg.add_child(lbl)
	add_child(dlg)
	dlg.confirmed.connect(dlg.queue_free)
	dlg.canceled.connect(dlg.queue_free)
	dlg.popup_centered()


func _set_status(text: String) -> void:
	if status:
		status.text = text
	print("AMBAC_POSE status=", text)


func _update_camera() -> void:
	var dir := Vector3(sin(_yaw) * cos(_pitch), -sin(_pitch), cos(_yaw) * cos(_pitch))
	_cam.position = _target + dir * _dist
	_cam.look_at(_target)


func _process(_delta: float) -> void:
	if judge and skeleton:
		judge.follow(skeleton)
	if gizmo and skeleton:
		gizmo.redraw()


func _unhandled_input(event: InputEvent) -> void:
	if rigger and rigger.active() and event is InputEventMouseButton and event.pressed \
			and event.button_index == MOUSE_BUTTON_LEFT:
		if rigger.click(event.position):
			get_viewport().set_input_as_handled()
			return
	if gizmo and gizmo.handle_input(event):
		get_viewport().set_input_as_handled()
		return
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
		if client != null and checks_done >= 1 and frames >= 90:
			break
	await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	img.save_png(out_path)
	print("AMBAC_POSE screenshot=%s frames=%d" % [out_path, frames])
	get_tree().quit()
