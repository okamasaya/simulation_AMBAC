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
##   --path-from <json|rest>  weight shift: start pose (a pose file, or the rest pose)
##   --path-to <json>         weight shift: end pose; the path is computed after connecting
##   --path-order together|upper_first|legs_first  which order to show (default: the best)
##   --path-show <i|fall|single|end>  show this step of the path (default: the first fall, else the end)
##   --photo <jpg|png>     copy the pose of the person in this photo (MediaPipe, contract v0.4)
##   --video <mp4|mov|...|json>  copy the pose frame by frame from this video (contract v0.4 pose.from_video);
##                         a .json is landmarks per frame ({"frames": [{t, world, visibility}]}, tests)
##   --video-show <i>      show this frame of the video (pictures)
##   --camera <yaw>,<pitch>,<dist>  camera angles in degrees and distance (pictures)
##   --screenshot <png>    save one picture and quit (after the pose settles)
##   --smoke               quit after the first check, exit 0 if it came (packaged-app check, works with --headless)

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
var shift: WeightShift
var photo: PhotoPanel
var _path_a = null               # start pose (angles) or null = not recorded (rest pose)
var _path_b = null
var _path_row: HBoxContainer
var _path_slider: HSlider
var _path_label: Label
var _order_btn: Button
var _path_note := ""
var _path_busy := false
var _path_playing := false
var _path_runs := {}             # order -> results
var _path_order := "together"
var humanoid_of := {}            # bone -> humanoid name (from model.load)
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
var _photo_note := ""            # what the photo fit could not follow, shown with the checks
var _video_frames: Array = []    # pose.from_video frames
var _video_summary := {}
var _video_row: HBoxContainer
var _video_slider: HSlider
var _video_label: Label
var _video_playing := false
var _video_busy := false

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
	shift = WeightShift.new()
	add_child(shift)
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
	var cam := _arg(args, "--camera", "")
	if cam != "":
		var c := cam.split(",")
		_yaw = deg_to_rad(float(c[0]))
		_pitch = deg_to_rad(float(c[1]))
		_dist = float(c[2])
		_update_camera()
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
	elif args.has("--smoke"):
		_smoke_and_quit()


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
	_clear_path()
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
	var lf := _arg(args, "--limits", "")
	if lf != "":
		var lj: Variant = JSON.parse_string(FileAccess.get_file_as_string(lf))
		var lr := await client.call_async("limits.set", {"joints": lj if lj is Dictionary else {}})
		print("AMBAC_POSE limits=%s %s" % [lf, lr.get("result", lr.get("error"))])
	var ph := _arg(args, "--photo", "")
	if ph != "":
		await pose_from_photo(ph)
	var vd := _arg(args, "--video", "")
	if vd != "":
		await pose_from_video(vd)
		var vs := _arg(args, "--video-show", "")
		if vs.is_valid_int() and not _video_frames.is_empty():
			_video_slider.value = clampi(int(vs), 0, _video_frames.size() - 1)
		var vrec := _arg(args, "--record", "")
		if vrec != "":
			await _record_video(vrec)
	var pk := _arg(args, "--path-keys", "")
	if pk != "":
		var keys: Array = []
		var names: Array = []
		for f in pk.split(","):
			if f == "rest":
				keys.append({})
				names.append("休め")
			else:
				var r := PoseFile.load_file(f)
				keys.append(r.get("angles", {}))
				var j: Variant = JSON.parse_string(FileAccess.get_file_as_string(f))
				names.append(j.get("label", f.get_file().get_basename()) if j is Dictionary else f.get_file())
		await _run_keys(keys, names)
		var rec := _arg(args, "--record", "")
		if rec != "":
			await _record_frames(rec)
	var pt := _arg(args, "--path-to", "")
	if pt != "":
		var pf := _arg(args, "--path-from", "rest")
		_path_a = {} if pf == "rest" else PoseFile.load_file(pf).get("angles", {})
		_path_b = PoseFile.load_file(pt).get("angles", {})
		await _run_path()
		var show := _arg(args, "--path-show", "")
		var sm := WeightShift.summary(shift.results)
		var idx: int = shift.results.size() - 1
		if show == "fall" or (show == "" and sm["first_fall"] >= 0):
			idx = sm["first_fall"] if sm["first_fall"] >= 0 else idx
		elif show == "single":
			idx = sm["first_single"] if sm["first_single"] >= 0 else idx
		elif show.is_valid_int():
			idx = clampi(int(show), 0, shift.results.size() - 1)
		_path_slider.value = idx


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
	humanoid_of.clear()
	for b in res.get("bones", []):
		if b.get("humanoid") != null:
			humanoid_of[b["name"]] = b["humanoid"]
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


## Copy the pose of the person in a photo onto the model (MediaPipe in the backend, then fitted
## inside the joint ranges). The photo stays in the corner with the landmarks drawn on it.
func pose_from_photo(path: String) -> void:
	if not (client and client.is_open()):
		_set_status("写真から写すにはバックエンドが要ります")
		return
	_set_status("写真の人の姿勢を読んでいます…")
	var msg := await client.call_async("pose.from_image", {"path": path})
	if not msg.has("result"):
		var e: Dictionary = msg.get("error", {})
		_set_status("写真から写せません：%s" % e.get("message", str(msg)))
		print("AMBAC_POSE photo error=%s" % e.get("message", ""))
		return
	var r: Dictionary = msg["result"]
	_path_note = ""
	panel.targets = {}
	var ang: Dictionary = r.get("angles", {})
	for b in ang:
		panel.targets[b] = {}
		for a in ang[b]:
			panel.targets[b][a] = float(ang[b][a])
	panel.show_bone(panel.current_bone())
	bridge.apply_frame(r)
	photo.show_photo(path, r.get("image", {}))
	var f: Dictionary = r["fit"]
	var parts := []
	if f.get("worst") != null:
		parts.append("一番ずれた所 %s %.0f°" % [f["worst"], f["limb_error_deg"][f["worst"]]])
	if not f["at_limit"].is_empty():
		parts.append("可動域の端：%s" % "、".join(f["at_limit"]))
	if not f["hidden"].is_empty():
		parts.append("見えない所（そのまま）：%s" % "、".join(f["hidden"]))
	_photo_note = "写真から写しました（向きのずれ 平均 %.1f°%s）。" % [f.get("rms_deg", 0.0),
		"、" + "、".join(parts) if not parts.is_empty() else ""]
	print("AMBAC_POSE photo rms=%s worst=%s at_limit=%s hidden=%s planted=%s" % [
		f.get("rms_deg"), f.get("worst"), ",".join(f["at_limit"]), ",".join(f["hidden"]), ",".join(f.get("planted", []))])
	_check_timer.start()


## Copy the pose frame by frame from a video. The frames come back all at once (with the stand check per
## frame); the bar under the stage moves through them, and every frame can still be fixed by hand.
func pose_from_video(path: String) -> void:
	var params := {"path": path, "fps": 10, "smooth": 0.3, "thumb_width": 240}
	if path.get_extension().to_lower() == "json":      # landmarks per frame (tests, or a phone that ran MediaPipe)
		var j: Variant = JSON.parse_string(FileAccess.get_file_as_string(path))
		params = {"landmarks": j.get("frames", []) if j is Dictionary else [], "smooth": 0.3}
	await _pose_from_video(params)


func _pose_from_video(params: Dictionary) -> void:
	if not (client and client.is_open()):
		_set_status("動画から写すにはバックエンドが要ります")
		return
	if _video_busy:
		return
	_video_busy = true
	_set_status("動画の人の姿勢を 1 秒に 10 コマ読んでいます…（1 コマ 1 秒ほどかかります。10 秒の動画で 2 分ほど）")
	var msg := await client.call_async("pose.from_video", params)
	_video_busy = false
	if not msg.has("result"):
		var e: Dictionary = msg.get("error", {})
		_set_status("動画から写せません：%s" % e.get("message", str(msg)))
		print("AMBAC_POSE video error=%s" % e.get("message", ""))
		return
	var r: Dictionary = msg["result"]
	_video_frames = r["frames"]
	_video_summary = r["summary"]
	var sm: Dictionary = _video_summary
	print("AMBAC_POSE video frames=%d found=%d falls=%d min_margin=%.4f jitter=%.3f smooth=%d" % [
		sm["frames"], sm["found"], sm["falls"], sm["min_margin"], sm["jitter_deg"], r.get("smooth_frames", 0)])
	_video_slider.max_value = _video_frames.size() - 1
	_video_row.visible = true
	_video_slider.set_value_no_signal(0)
	_show_video(0)


func _show_video(i: int) -> void:
	if i < 0 or i >= _video_frames.size():
		return
	var f: Dictionary = _video_frames[i]
	var st: Dictionary = f["stand"]
	var sm: Dictionary = _video_summary
	_video_label.text = "%.1f 秒（%d/%d）" % [f["t"], i + 1, _video_frames.size()]
	var parts := []
	if not f["found"]:
		parts.append("このコマは人が見つからない（前のコマのまま）")
	elif f.has("fit"):
		var fit: Dictionary = f["fit"]
		parts.append("向きのずれ %.1f°" % fit.get("rms_deg", 0.0))
		if not fit["hidden"].is_empty():
			parts.append("見えない所：%s" % "、".join(fit["hidden"]))
	_photo_note = "【動画 %.1f 秒：%s（%+.1f cm）／全 %d コマ中 倒れる %d コマ%s】\n" % [f["t"],
		"立てる" if st["standing"] else "倒れる", 100.0 * st["margin"], sm["frames"], sm["falls"],
		"、" + "、".join(parts) if not parts.is_empty() else ""]
	photo.show_frame(f.get("thumb_png", ""), f.get("image", {}))
	panel.targets = {}
	var ang: Dictionary = f["angles"]
	for b in ang:
		panel.targets[b] = {}
		for a in ang[b]:
			panel.targets[b][a] = float(ang[b][a])
	panel.show_bone(panel.current_bone())
	var note := _photo_note
	client.request("pose.set", {"bones": f["bones"]}, func(m: Dictionary) -> void:
		if m.has("result"):
			bridge.apply_frame(m["result"])
			_photo_note = note
			_check_timer.start())


func _play_video() -> void:
	if _video_playing or _video_frames.is_empty():
		return
	_video_playing = true
	var start := 0 if int(_video_slider.value) >= _video_frames.size() - 1 else int(_video_slider.value)
	for i in range(start, _video_frames.size()):
		if not _video_playing:
			break
		_video_slider.value = i
		var dt := 0.1
		if i + 1 < _video_frames.size():
			dt = float(_video_frames[i + 1]["t"]) - float(_video_frames[i]["t"])
		await get_tree().create_timer(maxf(dt, 0.05)).timeout
	_video_playing = false


## --record with --video: one PNG per frame, after its checks came back.
func _record_video(dir: String) -> void:
	DirAccess.make_dir_recursive_absolute(dir)
	for i in _video_frames.size():
		_video_slider.value = i
		var c0 := checks_done
		var t0 := Time.get_ticks_msec()
		while checks_done == c0 and Time.get_ticks_msec() - t0 < 5000:
			await get_tree().process_frame
		for k in 3:
			await get_tree().process_frame
		await RenderingServer.frame_post_draw
		get_viewport().get_texture().get_image().save_png(dir.path_join("frame_%04d.png" % i))
	print("AMBAC_POSE recorded=%d dir=%s" % [_video_frames.size(), dir])
	get_tree().quit()


func _ask_video() -> void:
	_file_dialog(FileDialog.FILE_MODE_OPEN_FILE, ["*.mp4, *.mov, *.webm, *.avi, *.mkv, *.m4v ; 動画"], pose_from_video)


func _ask_photo() -> void:
	_file_dialog(FileDialog.FILE_MODE_OPEN_FILE, ["*.jpg, *.jpeg, *.png ; 写真"], pose_from_photo)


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


# ---- weight shift (Next plan step 1) ------------------------------------------------------------

func _record_path(which: int) -> void:
	var ang: Dictionary = panel.targets.duplicate(true)
	if which == 0:
		_path_a = ang
	else:
		_path_b = ang
	_set_status("%sのポーズを記録しました。%s" % ["始め" if which == 0 else "終わり",
		"「荷重移動を見る」で間の道すじを調べます。" if _path_b != null else "次に終わりのポーズを作って「終わりに記録」を押してください。"])


func _run_path() -> void:
	if not (client and client.is_open() and skeleton):
		_set_status("バックエンドにつながってから使えます。")
		return
	if _path_b == null:
		_set_status("終わりのポーズを記録してください（始めを記録しなければ、休み姿勢から始めます）。")
		return
	if _path_busy:
		return
	_path_busy = true
	_check_timer.stop()
	_set_status("荷重移動を調べています…")
	var a: Dictionary = _path_a if _path_a != null else {}
	_path_runs.clear()
	var best := ""
	var best_key := Vector2(INF, INF)
	var lines: Array[String] = []
	for o in WeightShift.ORDERS:
		var res := await shift.compute(client, bridge, panel.joints_by_bone.keys(), a, _path_b, 40, o[0], humanoid_of)
		if res.is_empty():
			continue
		_path_runs[o[0]] = res
		var sm := WeightShift.summary(res)
		var key := Vector2(sm["falls"], -sm["min_margin"])
		if key.x < best_key.x or (key.x == best_key.x and key.y < best_key.y):
			best_key = key
			best = o[0]
		lines.append("%s：はみ出し %d/%d 歩・最小 %+.1f cm" % [o[1], sm["falls"], res.size(), 100.0 * sm["min_margin"]])
		print("AMBAC_POSE path order=%s steps=%d first_single=%d first_fall=%d falls=%d min_margin=%.4f" % [
			o[0], res.size(), sm["first_single"], sm["first_fall"], sm["falls"], sm["min_margin"]])
	_path_busy = false
	if best == "":
		_set_status("荷重移動を調べられませんでした。")
		return
	_path_compare = "、".join(lines)
	var want := _arg(OS.get_cmdline_user_args(), "--path-order", "")
	_select_order(want if _path_runs.has(want) else best, best)


var _path_compare := ""


## A motion through several key poses (WeightShift.compute_keys); shown with the same slider.
func _run_keys(keys: Array, names: Array) -> void:
	if not (client and client.is_open() and skeleton) or _path_busy:
		return
	_path_busy = true
	_check_timer.stop()
	_set_status("動きを調べています…")
	var res := await shift.compute_keys(client, bridge, panel.joints_by_bone.keys(), keys, names, 10)
	_path_busy = false
	if res.is_empty():
		_set_status("動きを調べられませんでした。")
		return
	_path_runs.clear()
	_path_runs["keys"] = res
	_path_order = "keys"
	shift.draw(res)
	var sm := WeightShift.summary(res)
	var fall := "はみ出すのは「%s」から" % res[sm["first_fall"]]["key"] if sm["first_fall"] >= 0 else "最後まで支えの中"
	_path_summary = "%s、最小の余裕 %+.1f cm" % [fall, 100.0 * sm["min_margin"]]
	print("AMBAC_POSE keys=%d steps=%d first_single=%d first_fall=%d falls=%d min_margin=%.4f" % [
		keys.size(), res.size(), sm["first_single"], sm["first_fall"], sm["falls"], sm["min_margin"]])
	_order_btn.text = "動き"
	_path_row.visible = true
	_path_slider.max_value = res.size() - 1
	_path_slider.set_value_no_signal(0)
	_show_path(0)


## Save one PNG per step of the shown path into dir (for a GIF/MP4 made with ffmpeg), then quit.
func _record_frames(dir: String) -> void:
	DirAccess.make_dir_recursive_absolute(dir)
	for i in shift.results.size():
		var before := checks_done
		_path_slider.value = i
		var t0 := Time.get_ticks_msec()
		while checks_done == before and Time.get_ticks_msec() - t0 < 5000:
			await get_tree().process_frame
		for k in 3:
			await get_tree().process_frame
		await RenderingServer.frame_post_draw
		get_viewport().get_texture().get_image().save_png(dir.path_join("frame_%03d.png" % i))
	print("AMBAC_POSE record=%s frames=%d" % [dir, shift.results.size()])
	get_tree().quit()


## Show one order's path (track, slider, summary). best = the order with the fewest steps out.
func _select_order(order: String, best := "") -> void:
	_path_order = order
	var res: Array = _path_runs[order]
	shift.results = res
	shift.draw(res)
	var sm := WeightShift.summary(res)
	var name := ""
	for o in WeightShift.ORDERS:
		if o[0] == order:
			name = o[1]
	var single := "片足に乗るのは %d%% の所" % roundi(100.0 * res[sm["first_single"]]["t"]) if sm["first_single"] >= 0 else "最後まで両足"
	var fall := "はみ出すのは %d%% から" % roundi(100.0 * res[sm["first_fall"]]["t"]) if sm["first_fall"] >= 0 else "最後まで支えの中"
	_path_summary = "%s（%s、%s）。比較：%s" % [name, single, fall, _path_compare]
	if best != "" and best == order:
		_path_summary = "一番よいのは" + _path_summary
	_order_btn.text = "動かし方：" + name
	_path_row.visible = true
	_path_slider.max_value = res.size() - 1
	_path_slider.set_value_no_signal(0)
	_show_path(0)


func _next_order() -> void:
	if _path_runs.is_empty() or _path_runs.has("keys"):
		return
	var keys := []
	for o in WeightShift.ORDERS:
		if _path_runs.has(o[0]):
			keys.append(o[0])
	_select_order(keys[(keys.find(_path_order) + 1) % keys.size()])


var _path_summary := ""


func _show_path(i: int) -> void:
	if i < 0 or i >= shift.results.size():
		return
	var r: Dictionary = shift.results[i]
	_path_label.text = "%d%%" % roundi(100.0 * r["t"])
	_path_note = "【荷重移動 %d%%：%s】\n" % [roundi(100.0 * r["t"]), _path_summary]
	if r.has("key"):
		_path_note = "【動き %d/%d「%s」へ：%s】\n" % [i, shift.results.size() - 1, r["key"], _path_summary]
	panel.targets = (r["angles"] as Dictionary).duplicate(true)
	panel.show_bone(panel.current_bone())
	_send_all_targets()


func _play_path() -> void:
	if _path_playing or shift.results.is_empty():
		return
	_path_playing = true
	for i in shift.results.size():
		_path_slider.value = i
		await get_tree().create_timer(0.12).timeout
	_path_playing = false


func _clear_path() -> void:
	if shift:
		shift.clear()
	if _path_row:
		_path_row.visible = false
	_path_note = ""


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
	_path_note = ""                 # the pose is no longer a step of the path
	_photo_note = ""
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
		_set_status(_photo_note + joint_note + _path_note + "%s（重心の余裕 %+.1f cm、床に触れているもの：%s）　一番きつい関節：%s %d%%%s" % [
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
	for item in [["モデルを開く", _ask_model], ["ポーズを保存", _ask_save], ["ポーズを読み込む", _ask_load], ["見本の写真から", _ask_photo], ["見本の動画から", _ask_video], ["素材の出典", _show_credits]]:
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
	for item in [["始めに記録", func() -> void: _record_path(0)], ["終わりに記録", func() -> void: _record_path(1)],
			["荷重移動を見る", func() -> void: _run_path()]]:
		var pb := Button.new()
		pb.text = item[0]
		pb.pressed.connect(item[1])
		top.add_child(pb)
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
	var left := VBoxContainer.new()
	left.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	left.mouse_filter = Control.MOUSE_FILTER_IGNORE
	row.add_child(left)
	photo = PhotoPanel.new()
	photo.visible = false
	photo.size_flags_horizontal = Control.SIZE_SHRINK_BEGIN
	photo.mouse_filter = Control.MOUSE_FILTER_IGNORE
	left.add_child(photo)
	panel = JointPanel.new()
	panel.angles_changed.connect(_on_angles_changed)
	row.add_child(panel)
	_path_row = HBoxContainer.new()
	_path_row.visible = false
	root.add_child(_path_row)
	_order_btn = Button.new()
	_order_btn.pressed.connect(_next_order)
	_path_row.add_child(_order_btn)
	var play := Button.new()
	play.text = "再生"
	play.pressed.connect(_play_path)
	_path_row.add_child(play)
	_path_slider = HSlider.new()
	_path_slider.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_path_slider.step = 1
	_path_slider.value_changed.connect(func(v: float) -> void: _show_path(int(v)))
	_path_row.add_child(_path_slider)
	_path_label = Label.new()
	_path_row.add_child(_path_label)
	_video_row = HBoxContainer.new()
	_video_row.visible = false
	root.add_child(_video_row)
	var vlab := Label.new()
	vlab.text = "動画"
	_video_row.add_child(vlab)
	for item in [["再生", _play_video], ["止める", func() -> void: _video_playing = false]]:
		var vb := Button.new()
		vb.text = item[0]
		vb.pressed.connect(item[1])
		_video_row.add_child(vb)
	_video_slider = HSlider.new()
	_video_slider.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_video_slider.step = 1
	_video_slider.value_changed.connect(func(v: float) -> void: _show_video(int(v)))
	_video_row.add_child(_video_slider)
	_video_label = Label.new()
	_video_row.add_child(_video_label)
	var bar := PanelContainer.new()
	root.add_child(bar)
	status = Label.new()
	status.text = ""
	status.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART   # long lines must not push the panel off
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


## Packaged-app check without a screen: the bundled backend started, the model went over,
## the checks came back (and a --photo was copied). Exit 0, else 1 after 120 s.
func _smoke_and_quit() -> void:
	var t0 := Time.get_ticks_msec()
	var want_photo := _arg(OS.get_cmdline_user_args(), "--photo", "") != ""
	while Time.get_ticks_msec() - t0 < 120000:
		await get_tree().process_frame
		if checks_done >= 1 and (not want_photo or _photo_note != ""):
			print("AMBAC_POSE smoke=ok checks=%d photo=%s" % [checks_done, _photo_note != ""])
			get_tree().quit(0)
			return
	print("AMBAC_POSE smoke=timeout")
	get_tree().quit(1)


## For checks without a person: wait until the pose has settled (about 2 s of
## frames when a backend is used), save a PNG, quit.
func _save_screenshot_and_quit(out_path: String) -> void:
	var t0 := Time.get_ticks_msec()
	var video := _arg(OS.get_cmdline_user_args(), "--video", "") != ""
	var limit := 300000 if video else 20000
	var c_video := -1
	while Time.get_ticks_msec() - t0 < limit:
		await get_tree().process_frame
		if client == null and Time.get_ticks_msec() - t0 > 300:
			break
		if video:
			if _video_frames.is_empty():
				continue
			if c_video < 0:
				c_video = checks_done
				frames = 0
			if checks_done > c_video and frames >= 60:
				break
			continue
		if client != null and checks_done >= 1 and frames >= 90:
			break
	await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	img.save_png(out_path)
	print("AMBAC_POSE screenshot=%s frames=%d" % [out_path, frames])
	get_tree().quit()
