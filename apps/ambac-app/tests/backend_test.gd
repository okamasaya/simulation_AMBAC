extends SceneTree
## P1 check with the real backend: a target past the range stops at the range end.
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
	_end(client, 1 if failed else 0)


func _end(client: AmbacClient, code: int) -> void:
	client.shutdown()
	quit(code)
