extends SceneTree
## MassProps (volume -> mass, contract v0.3), without the backend:
##   godot --headless --path . --script res://tests/massprops_test.gd
## 1. a cylinder (64 sides): volume, centre and inertia against the formulas;
## 2. the bundled mannequin: total volume against its boxes' union (overlaps counted once; the
##    plain sum of the boxes counts them twice), and the centre of mass. Exit 0 = pass.

var failed := 0


func _init() -> void:
	_run.call_deferred()


func _check(name: String, ok: bool, detail := "") -> void:
	print("%s %s %s" % ["OK  " if ok else "FAIL", name, detail])
	if not ok:
		failed += 1


func _run() -> void:
	# 1. cylinder r = 0.1, h = 1, upright, centre at y = 1
	var cyl := MeshInstance3D.new()
	var cm := CylinderMesh.new()
	cm.top_radius = 0.1
	cm.bottom_radius = 0.1
	cm.height = 1.0
	cm.radial_segments = 64
	cm.rings = 1
	cyl.mesh = cm
	var holder := Node3D.new()
	holder.add_child(cyl)
	root.add_child(holder)
	cyl.position = Vector3(0, 1, 0)
	var rc := MassProps.measure(AutoRig.triangles(holder), {"a": [Vector3(0, 0.5, 0), Vector3(0, 1.5, 0)]})
	var area := 32.0 * sin(TAU / 64.0) * 0.01
	var pc: Dictionary = rc["props"]["a"]
	_check("cylinder volume within 1 %", absf(pc["volume"] / area - 1.0) < 0.01, "%.6f vs %.6f m3, %d rows dropped" % [pc["volume"], area, rc["odd_rows"]])
	_check("cylinder centre within 2 mm", Vector3(pc["com"][0], pc["com"][1], pc["com"][2]).distance_to(Vector3(0, 1, 0)) < 0.002, str(pc["com"]))
	var iax := area * 0.01 / 2.0               # about its own axis (y), per unit density
	var icr := area * (3 * 0.01 + 1.0) / 12.0  # across (x, z)
	_check("cylinder inertia within 3 %", absf(pc["inertia"][1] / iax - 1.0) < 0.03 and absf(pc["inertia"][0] / icr - 1.0) < 0.03 \
		and absf(pc["inertia"][2] / icr - 1.0) < 0.03, "axis %.4g vs %.4g, across %.4g vs %.4g" % [pc["inertia"][1], iax, pc["inertia"][0], icr])
	holder.queue_free()

	# 2. mannequin
	var model := ModelLoader.load_model("res://assets/models/mannequin.glb")
	root.add_child(model)
	var skel := ModelLoader.find_skeleton(model)
	var tris := AutoRig.triangles(model)
	# exact: sum of signed tetrahedra from the origin
	var vol := 0.0
	var mom := Vector3.ZERO
	for t in range(0, tris.size(), 3):
		var v := tris[t].dot(tris[t + 1].cross(tris[t + 2])) / 6.0
		vol += v
		mom += v * (tris[t] + tris[t + 1] + tris[t + 2]) / 4.0
	var com := mom / vol
	vol = absf(vol)
	var t0 := Time.get_ticks_msec()
	var r := MassProps.measure(tris, MassProps.segments_of(skel, model))
	var ms := Time.get_ticks_msec() - t0
	_check("no open rows", r["odd_rows"] == 0, "%d rows dropped" % r["odd_rows"])
	# the boxes' union, 0.07911 m3 (counted on a 4 mm grid with tools/make_mannequin.py's BOXES);
	# box edges that line up with the rows make this the worst case for the row spacing
	_check("mannequin volume within 4 % of the boxes' union", absf(r["volume"] / 0.07911 - 1.0) < 0.04,
		"%.5f m3 (sum of the boxes %.5f; %d pieces, rows %.1f cm apart, %d ms)" % [r["volume"], vol, r["cells"], 100 * r["cell"], ms])
	var c := Vector3.ZERO
	for b in r["props"]:
		var p: Dictionary = r["props"][b]
		c += p["volume"] * Vector3(p["com"][0], p["com"][1], p["com"][2])
	c /= r["volume"]
	# union's centre (same grid): (-0.001, 1.0403, 0.0028)
	_check("centre of mass within 5 mm of the union's", c.distance_to(Vector3(0.0, 1.0403, 0.0028)) < 0.005, "%s (sum of the boxes: %s)" % [c, com])
	# a limb in the middle: the upper arm box is 28 x 9 x 9 cm, about 0.00227 m3
	var ua: Dictionary = r["props"].get("leftUpperArm", {"volume": 0.0})
	_check("upper arm volume within 15 % of its box", absf(ua["volume"] / (0.28 * 0.09 * 0.09) - 1.0) < 0.15, "%.5f m3" % ua["volume"])
	print("  bones with volume: %d, total %.1f kg at 1000 kg/m3" % [r["props"].size(), 1000.0 * r["volume"]])
	quit(1 if failed else 0)
