extends SceneTree
## Ring-drag math of RotateGizmo, the hinge axes of RigBridge and the range-margin colours
## of JudgeView (no backend needed).
##   godot --headless --path . --script res://tests/gizmo_test.gd
## Exit 0 = pass.

var failed := 0


func _init() -> void:
	_run.call_deferred()


func _check(name: String, ok: bool, detail := "") -> void:
	print("%s %s %s" % ["OK  " if ok else "FAIL", name, detail])
	if not ok:
		failed += 1


func _run() -> void:
	# 1. sweep(): a quarter turn about +Z seen from the front is +90 deg
	var cam := Camera3D.new()
	root.add_child(cam)
	cam.position = Vector3(0.3, 0.4, 3.0)
	cam.look_at(Vector3.ZERO)
	await process_frame
	var a := cam.unproject_position(Vector3(0.2, 0, 0))
	var b := cam.unproject_position(Vector3(0, 0.2, 0))
	var d := RotateGizmo.sweep(cam, Vector3.ZERO, Vector3.BACK, a, b)
	_check("sweep +90 about +Z", absf(rad_to_deg(d) - 90.0) < 0.5, "%.2f deg" % rad_to_deg(d))
	d = RotateGizmo.sweep(cam, Vector3.ZERO, Vector3.BACK, b, a)
	_check("sweep -90 back", absf(rad_to_deg(d) + 90.0) < 0.5, "%.2f deg" % rad_to_deg(d))

	# 2. joint_axes(): for the mannequin (rest = identity) the axes are the body axes,
	#    and y turns with x, z with x then y (intrinsic x, y, z)
	var model := ModelLoader.load_model(ProjectSettings.globalize_path("res://assets/models/mannequin.glb"))
	root.add_child(model)
	var bridge := RigBridge.new(ModelLoader.find_skeleton(model))
	var ax := bridge.joint_axes("leftUpperArm", {})
	_check("rest axes", ax["x"].is_equal_approx(Vector3.RIGHT) and ax["y"].is_equal_approx(Vector3.UP) and ax["z"].is_equal_approx(Vector3.BACK))
	ax = bridge.joint_axes("leftUpperArm", {"x": PI / 2})
	_check("y follows x", ax["y"].is_equal_approx(Vector3.BACK), str(ax["y"]))
	# 3. turning about an axis with local_rotation moves the arm the way the ring says:
	#    +90 deg about z takes the left arm (+X) to +Y
	var q: Array = bridge.local_rotation("leftUpperArm", {"z": PI / 2})
	var v := Basis(Quaternion(q[0], q[1], q[2], q[3])) * Vector3.RIGHT
	_check("z +90 lifts the left arm", v.is_equal_approx(Vector3.UP), str(v))

	# 4. a mouse drag along the z ring from 45 deg to 90 deg turns z by +45 deg
	cam.position = Vector3(0.45, 1.4, 2.0)
	cam.look_at(Vector3(0.17, 1.4, 0))
	await process_frame
	var g := RotateGizmo.new()
	g.bridge = bridge
	g.camera = cam
	g.bones = PackedStringArray(["leftUpperArm"])
	g.axes_of = {"leftUpperArm": ["x", "y", "z"]}
	g.angles_of = func(_b: String) -> Dictionary: return {}
	root.add_child(g)
	g.select("leftUpperArm")
	var got := []
	g.angle_dragged.connect(func(bn: String, axis: String, delta: float) -> void: got.append([bn, axis, delta]))
	var pts := RotateGizmo.ring_points(g.center(), Vector3.BACK, RotateGizmo.RADIUS)
	var p45 := cam.unproject_position(pts[RotateGizmo.SEGMENTS / 8])
	var p90 := cam.unproject_position(pts[RotateGizmo.SEGMENTS / 4])
	var press := InputEventMouseButton.new()
	press.button_index = MOUSE_BUTTON_LEFT
	press.pressed = true
	press.position = p45
	var used := g.handle_input(press)
	var move := InputEventMouseMotion.new()
	move.position = p90
	g.handle_input(move)
	var release := InputEventMouseButton.new()
	release.button_index = MOUSE_BUTTON_LEFT
	release.pressed = false
	release.position = p90
	g.handle_input(release)
	var ok: bool = used and got.size() == 1 and got[0][1] == "z" and absf(rad_to_deg(got[0][2]) - 45.0) < 1.0
	_check("drag z ring 45 -> 90 deg", ok, str(got))
	# 4. range margin: clamped to the range, smallest share over the axes, rest-end ignored
	var lim := {"leftLowerArm": {"y": {"lo": deg_to_rad(-145.0), "hi": 0.0}},
		"leftUpperArm": {"x": {"lo": -1.0, "hi": 1.0}, "z": {"lo": -0.5, "hi": 2.0}}}
	var m := JudgeView.rom_margins(lim, {"leftLowerArm": {"y": deg_to_rad(-135.0)}, "leftUpperArm": {"z": 1.9}})
	var el: Dictionary = m["leftLowerArm"]
	_check("rom elbow 10 deg left", absf(rad_to_deg(el["margin"]) - 10.0) < 1e-3, "%.3f" % rad_to_deg(el["margin"]))
	_check("rom elbow share 10/145", absf(el["share"] - 10.0 / 145.0) < 1e-6)
	_check("rom smallest share over axes", absf(m["leftUpperArm"]["share"] - 0.05) < 1e-6, "%.4f" % m["leftUpperArm"]["share"])
	m = JudgeView.rom_margins(lim, {"leftLowerArm": {"y": deg_to_rad(-170.0)}})
	_check("rom past end clamps to 0", m["leftLowerArm"]["margin"] == 0.0)
	m = JudgeView.rom_margins(lim, {})
	_check("rest end (straight elbow) is not a strain", m["leftLowerArm"]["share"] == 1.0 and m["leftUpperArm"]["share"] == 1.0)
	_check("rom colours", JudgeView.rom_color(0.05) == JudgeView.RED and JudgeView.rom_color(0.2) == JudgeView.YELLOW and JudgeView.rom_color(0.8) == JudgeView.GREEN)
	# 5. weight shift orders: the upper body goes in the first half, the legs in the second
	var pa := {}
	var pb := {"spine": {"z": 0.4}, "leftUpperLeg": {"x": -1.2}}
	var hum := {"spine": "spine", "leftUpperLeg": "leftUpperLeg"}
	var mid := WeightShift.interpolate(pa, pb, 0.5)
	_check("shift together halfway", is_equal_approx(mid["spine"]["z"], 0.2) and is_equal_approx(mid["leftUpperLeg"]["x"], -0.6))
	var q1 := WeightShift.interpolate_order(pa, pb, 0.25, "upper_first", hum)
	var q3 := WeightShift.interpolate_order(pa, pb, 0.75, "upper_first", hum)
	_check("shift upper first", is_equal_approx(q1["spine"]["z"], 0.2) and is_zero_approx(q1["leftUpperLeg"]["x"]) \
		and is_equal_approx(q3["spine"]["z"], 0.4) and is_equal_approx(q3["leftUpperLeg"]["x"], -0.6))
	var l1 := WeightShift.interpolate_order(pa, pb, 0.25, "legs_first", hum)
	_check("shift legs first", is_zero_approx(l1["spine"]["z"]) and is_equal_approx(l1["leftUpperLeg"]["x"], -0.6))
	quit(1 if failed else 0)
