extends SceneTree
## Checks with the real backend (contract v0.2):
## P1: a target past the range stops at the range end (dynamics, track mode).
## P2: pose.set + check.stand on two feet / one foot / one foot leaning over it; check.hold.
## v0.2: weight shift from two feet to one foot, all joints together vs the trunk first.
## v0.4: pose.from_image with synthetic landmarks (tests/data, no photo) puts the body in the posed shape;
##       pose.from_video with synthetic landmarks per frame judges every frame.
## Needs a Python with ambac_py[server]:
##   godot --headless --path . --script res://tests/backend_test.gd -- --python <python>
## Exit 0 = pass, 1 = fail, 2 = skipped (backend not available).

const MODEL := "res://assets/models/mannequin.glb"


func _init() -> void:
	_run.call_deferred()


func _run() -> void:
	var model := ModelLoader.load_model(ProjectSettings.globalize_path(MODEL))
	root.add_child(model)
	var bridge := RigBridge.new(ModelLoader.find_skeleton(model))
	var client := AmbacClient.new()
	root.add_child(client)
	var hello := {}
	# Lambdas capture locals by value: fill the dictionaries in place.
	client.connected.connect(func(h: Dictionary) -> void: hello.merge(h))
	client.start_server()
	var t0 := Time.get_ticks_msec()
	while hello.is_empty() and Time.get_ticks_msec() - t0 < 30000:
		await process_frame
	if hello.is_empty():
		print("SKIP backend did not start (python with ambac_py[server]?)")
		client.shutdown()
		quit(2)
		return
	var r := await client.call_async("model.load", {"skeleton": bridge.skeleton_json(model), "options": {"root": "fixed", "facing": "+z"}})
	if r.has("error"):
		print("FAIL model.load: ", r["error"])
		_end(client, 1)
		return
	var lim := {}
	for j in r["result"]["joints"]:
		if j["name"] == "leftUpperArm.z":
			lim = j
	await client.call_async("sim.set_mode", {"mode": "track"})
	await client.call_async("stream.subscribe", {"fps": 60, "fields": ["joints"]})
	var last := {}
	client.notified.connect(func(m: String, p: Dictionary) -> void:
		if m == "pose.frame":
			last.clear()
			last.merge(p))
	var cases := [[-150.0, "lo"], [-45.0, null], [150.0, "hi"]]
	var failed := 0
	for c in cases:
		client.notify("pose.target", {"bones": {"leftUpperArm": bridge.local_rotation("leftUpperArm", {"z": deg_to_rad(c[0])})}})
		await client.call_async("sim.step", {"n": 1500})
		for k in 5:
			await process_frame
		var q := rad_to_deg(float(last.get("joints", {}).get("leftUpperArm.z", {}).get("q", NAN)))
		var expect: float = c[0] if c[1] == null else rad_to_deg(lim[c[1]])
		var ok := absf(q - expect) < 6.0
		print("%s target %4d deg -> %6.1f deg (expect %6.1f +- 6)" % ["OK  " if ok else "FAIL", c[0], q, expect])
		if not ok:
			failed += 1
	# P2 (contract v0.2): a still pose on one leg falls until the trunk leans over the foot.
	var one := {"leftUpperLeg": {"x": deg_to_rad(-70)}, "leftLowerLeg": {"x": deg_to_rad(70)}}
	var lean := {"spine": {"z": deg_to_rad(23)}, "chest": {"z": deg_to_rad(23)}}
	var stand_cases := [[{}, true, "両足"], [one, false, "片足"], [lean, true, "片足＋軸足側へ傾ける"]]
	var bones := {"leftUpperLeg": {}, "leftLowerLeg": {}, "spine": {}, "chest": {}}
	for c in stand_cases:
		for b in c[0]:
			bones[b] = c[0][b]
		var send := {}
		for b in bones:
			send[b] = bridge.local_rotation(b, bones[b])
		var ps := await client.call_async("pose.set", {"bones": send})
		var st := await client.call_async("check.stand", {"use": "target"})
		if ps.has("error") or st.has("error"):
			print("FAIL pose.set / check.stand: ", ps.get("error", st.get("error")))
			failed += 1
			continue
		var sr: Dictionary = st["result"]
		var ok: bool = sr["standing"] == c[1]
		print("%s %s: standing=%s margin=%+.3f m contacts=%s" % ["OK  " if ok else "FAIL", c[2], sr["standing"], sr["margin"], sr["contacts"]])
		if not ok:
			failed += 1
	var hd := await client.call_async("check.hold", {"use": "target"})
	if hd.has("error") or not hd["result"]["ok"]:
		print("FAIL check.hold: ", hd)
		failed += 1
	else:
		print("OK   check.hold: worst %s %.0f%%" % [hd["result"]["worst"]["name"], 100.0 * hd["result"]["worst"]["ratio"]])
	# Weight shift (Next plan step 1): rest -> one leg leaning over it. Lifting the leg while the
	# trunk is still upright leaves the body unsupported; the trunk first keeps it on its feet.
	var shift := WeightShift.new()
	root.add_child(shift)
	var humanoid_of := {}
	for b in r["result"]["bones"]:
		if b.get("humanoid") != null:
			humanoid_of[b["name"]] = b["humanoid"]
	var end_pose := {}
	end_pose.merge(one)
	end_pose.merge(lean)
	var falls := {}
	for o in ["together", "upper_first"]:
		var res := await shift.compute(client, bridge, ["leftUpperLeg", "leftLowerLeg", "spine", "chest"], {}, end_pose, 20, o, humanoid_of)
		var sm := WeightShift.summary(res)
		falls[o] = sm["falls"]
		print("     path %s: %d steps, first on one foot %d, out %d, min margin %+.3f m" % [o, res.size(), sm["first_single"], sm["falls"], sm["min_margin"]])
	var ok_path: bool = falls["together"] > 0 and falls["upper_first"] == 0
	print("%s weight shift: together falls, trunk first stays on its feet" % ["OK  " if ok_path else "FAIL"])
	if not ok_path:
		failed += 1
	# Key poses (番外編16, docs/kick_prep): crouch, then the right leg back, out and up. Lifting the
	# foot straight away leaves the body unsupported; shifting onto the left foot first does not.
	var kick := {}
	for v in ["A_none", "B_shift"]:
		var keys: Array = []
		var names: Array = []
		var used := {}
		for b in humanoid_of:
			used[b] = true
		var i := 0
		while FileAccess.file_exists("res://docs/kick_prep/%s_%d.json" % [v, i]):
			var f := "res://docs/kick_prep/%s_%d.json" % [v, i]
			var ang: Dictionary = PoseFile.load_file(f)["angles"]
			keys.append(ang)
			names.append(JSON.parse_string(FileAccess.get_file_as_string(f))["label"])
			for b in ang:
				used[b] = true
			i += 1
		var res := await shift.compute_keys(client, bridge, used.keys(), keys, names, 10)
		var sm := WeightShift.summary(res)
		kick[v] = [sm["falls"], res[sm["first_fall"]]["key"] if sm["first_fall"] >= 0 else ""]
		print("     keys %s: %d keys, %d steps, out %d, first out at %s, min margin %+.3f m" % [v, keys.size(), res.size(), sm["falls"], kick[v][1], sm["min_margin"]])
	var ok_kick: bool = kick["A_none"][1] == "右ひざを上げる" and kick["B_shift"][0] == 0
	print("%s kick prep: straight away falls at the knee lift, shifting first stays on its feet" % ["OK  " if ok_kick else "FAIL"])
	if not ok_kick:
		failed += 1
	# photo -> pose (contract v0.4): synthetic landmarks of the mannequin with the right knee up
	var lmd: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://tests/data/landmarks_knee_up.json"))
	var pr := await client.call_async("pose.from_image", {"landmarks": {"world": lmd["world"], "visibility": lmd["visibility"]}})
	var ok_photo := false
	if pr.has("result"):
		var fr: Dictionary = pr["result"]["fit"]
		var knee: float = rad_to_deg(pr["result"]["angles"]["rightLowerLeg"]["x"])
		var st2 := await client.call_async("check.stand", {"use": "target"})
		var s2: Dictionary = st2.get("result", {})
		# on the left foot with the right knee up and no lean: it falls, as 片足 above does
		ok_photo = fr["rms_deg"] < 1.0 and absf(knee - 70.0) < 3.0 and not s2.get("standing", true) \
			and s2.get("contacts", []) == ["leftFoot"]
		print("     photo: rms %.2f deg, right knee %.1f deg (posed 70), stands %s on %s" % [fr["rms_deg"], knee, s2.get("standing"), s2.get("contacts")])
	else:
		print("     photo: ", pr.get("error"))
	print("%s photo landmarks put the body in the posed shape" % ["OK  " if ok_photo else "FAIL"])
	if not ok_photo:
		failed += 1
	# video -> poses (contract v0.4): synthetic landmarks per frame, rest -> Ryuki stance with normal ranges
	var vd: Dictionary = JSON.parse_string(FileAccess.get_file_as_string("res://tests/data/landmarks_video_ryuki.json"))
	var vr := await client.call_async("pose.from_video", {"landmarks": vd["frames"], "smooth": 0.3})
	var ok_video := false
	if vr.has("result"):
		var vs: Dictionary = vr["result"]["summary"]
		var vf: Array = vr["result"]["frames"]
		# rest stands; the wide stance with the normal ranges falls (docs/39 39.9: -3.1 cm)
		ok_video = vs["frames"] == 31 and vs["found"] == 31 and vf[0]["stand"]["standing"] \
			and not vf[-1]["stand"]["standing"] and vs["jitter_deg"] < 2.0
		print("     video: %d frames, falls %d, first %+.3f m, last %+.3f m, jitter %.2f deg" % [vs["frames"], vs["falls"],
			vf[0]["stand"]["margin"], vf[-1]["stand"]["margin"], vs["jitter_deg"]])
	else:
		print("     video: ", vr.get("error"))
	print("%s video landmarks: rest stands, the wide stance with normal ranges falls" % ["OK  " if ok_video else "FAIL"])
	if not ok_video:
		failed += 1
	_end(client, 1 if failed else 0)


func _end(client: AmbacClient, code: int) -> void:
	client.shutdown()
	quit(code)
