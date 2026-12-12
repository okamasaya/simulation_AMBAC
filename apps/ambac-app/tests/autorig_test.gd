extends SceneTree
## Rig assistant (AutoRig) without a person and without the backend:
##   godot --headless --path . --script res://tests/autorig_test.gd -- [--out <glb>]
##       [--statue-out <glb> --points-out <json>]   (also keep the statue and the clicks, for the app)
## 1. makes a "statue": the bundled mannequin with its skeleton and skin taken away, scaled and moved
##    (as a photo scan would be: one mesh, no bones, any size);
## 2. "clicks" the 14 landmarks from the front (camera rays through the true joints);
## 3. fits the skeleton and compares every bone with the mannequin's own;
## 4. checks the skin: share of vertices that follow the same bone as in the mannequin;
## 5. writes GLB, reads it back, checks the humanoid bones are there.
## Exit 0 = pass.

const SCALE := 0.9
const OFFSET := Vector3(0.2, 0.0, 0.1)

var failed := 0


func _init() -> void:
	_run.call_deferred()


func _check(name: String, ok: bool, detail := "") -> void:
	print("%s %s %s" % ["OK  " if ok else "FAIL", name, detail])
	if not ok:
		failed += 1


func args_value(key: String) -> String:
	var a := OS.get_cmdline_user_args()
	var i := a.find(key)
	return a[i + 1] if i >= 0 and i + 1 < a.size() else ""


func _run() -> void:
	var src := ModelLoader.load_model("res://assets/models/mannequin.glb")
	root.add_child(src)
	var src_skel := ModelLoader.find_skeleton(src)
	var xf := Transform3D(Basis().scaled(Vector3.ONE * SCALE), OFFSET)

	# 1. statue: same triangles, no bones; remember each vertex's bone for step 4
	var statue := Node3D.new()
	statue.name = "Statue"
	root.add_child(statue)
	var truth_bone := PackedStringArray()
	for mi in AutoRig.meshes(src):
		var m := ArrayMesh.new()
		for si in mi.mesh.get_surface_count():
			var arr: Array = mi.mesh.surface_get_arrays(si)
			var b: PackedInt32Array = arr[Mesh.ARRAY_BONES]
			var w: PackedFloat32Array = arr[Mesh.ARRAY_WEIGHTS]
			var per := b.size() / (arr[Mesh.ARRAY_VERTEX] as PackedVector3Array).size()
			var skin: Skin = mi.skin
			for v in (arr[Mesh.ARRAY_VERTEX] as PackedVector3Array).size():
				var best := 0
				for k in per:
					if w[v * per + k] > w[v * per + best]:
						best = k
				var bi: int = b[v * per + best]
				var bname := ""
				if skin and bi < skin.get_bind_count():
					bname = String(skin.get_bind_name(bi))
					if bname == "":
						bname = src_skel.get_bone_name(skin.get_bind_bone(bi))
				else:
					bname = src_skel.get_bone_name(bi)
				truth_bone.append(bname)
			# a scan is dense: cut every triangle into 64 (3 rounds of midpoints), each new
			# vertex keeps its box's bone (all corners of a box follow the same bone)
			var vs: PackedVector3Array = arr[Mesh.ARRAY_VERTEX]
			var idx: PackedInt32Array = arr[Mesh.ARRAY_INDEX] if arr[Mesh.ARRAY_INDEX] != null else PackedInt32Array(range(vs.size()))
			var box_bone := truth_bone.slice(truth_bone.size() - vs.size())
			truth_bone.resize(truth_bone.size() - vs.size())
			var tri := PackedVector3Array()
			var tri_bone := PackedStringArray()
			for t in range(0, idx.size(), 3):
				tri.append_array([vs[idx[t]], vs[idx[t + 1]], vs[idx[t + 2]]])
				tri_bone.append(box_bone[idx[t]])
			for round in 3:
				var nt := PackedVector3Array()
				var nb := PackedStringArray()
				for t in range(0, tri.size(), 3):
					var a := tri[t]
					var b2 := tri[t + 1]
					var c := tri[t + 2]
					var ab := (a + b2) * 0.5
					var bc := (b2 + c) * 0.5
					var ca := (c + a) * 0.5
					nt.append_array([a, ab, ca, ab, b2, bc, ca, bc, c, ab, bc, ca])
					for k in 4:
						nb.append(tri_bone[t / 3])
				tri = nt
				tri_bone = nb
			var normals := PackedVector3Array()
			for t in range(0, tri.size(), 3):
				var n := (tri[t + 2] - tri[t]).cross(tri[t + 1] - tri[t]).normalized()
				normals.append_array([n, n, n])
				for k in 3:
					truth_bone.append(tri_bone[t / 3])
			var dense := []
			dense.resize(Mesh.ARRAY_MAX)
			dense[Mesh.ARRAY_VERTEX] = tri
			dense[Mesh.ARRAY_NORMAL] = normals
			m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, dense)
		var s := MeshInstance3D.new()
		s.mesh = m
		statue.add_child(s)
	statue.transform = xf
	src.queue_free()

	# true joints (statue space = the scene root here, statue moved by xf)
	var truth := {}
	for b in AutoRig.BONES:
		var i := src_skel.find_bone(b[0])
		truth[b[0]] = xf * src_skel.get_bone_global_rest(i).origin
	truth["headTop"] = xf * Vector3(0, 1.785, 0)

	# 2. clicks from the front
	var cam := Camera3D.new()
	root.add_child(cam)
	cam.position = xf * Vector3(0, 0.9, 3.2)
	cam.look_at(xf * Vector3(0, 0.9, 0))
	await process_frame
	var tris := AutoRig.triangles(statue)
	var holder := Node3D.new()       # identity: triangles() works in the holder's space
	root.add_child(holder)
	statue.reparent(holder)
	tris = AutoRig.triangles(holder)
	var pts := {}
	var worst_click := 0.0
	for lm in AutoRig.LANDMARKS:
		var sp := cam.unproject_position(truth[lm[0]])
		var p: Variant = AutoRig.interior_point(tris, cam.project_ray_origin(sp), cam.project_ray_normal(sp))
		if p == null:
			_check("click " + lm[0], false, "missed")
			continue
		pts[lm[0]] = p
		worst_click = maxf(worst_click, (p as Vector3).distance_to(truth[lm[0]]))
		if OS.get_cmdline_user_args().has("--verbose-test"):
			print("  click %s off %s" % [lm[0], (p as Vector3) - truth[lm[0]]])
	_check("14 clicks hit the body", pts.size() == 14, "worst %.1f cm from the true joint" % (100 * worst_click))
	if pts.size() < 14:
		quit(1)
		return

	var so := args_value("--statue-out")
	if so != "":
		var e1 := AutoRig.save_glb(holder, so)
		var dump := {}
		for k in pts:
			dump[k] = [pts[k].x, pts[k].y, pts[k].z]
		var f := FileAccess.open(args_value("--points-out"), FileAccess.WRITE)
		f.store_string(JSON.stringify(dump, " "))
		f.close()
		_check("statue + clicks written", e1 == OK, so)

	# 3. fitted joints vs the mannequin's
	var j := AutoRig.fit_joints(pts)
	var worst := ""
	var worst_d := 0.0
	for b in AutoRig.BONES:
		var d: float = j[b[0]].distance_to(truth[b[0]])
		if d > worst_d:
			worst_d = d
			worst = b[0]
	_check("fitted skeleton within 2 cm", worst_d < 0.02, "worst %s %.1f cm" % [worst, 100 * worst_d])

	# 4. skin: build, then compare each vertex's main bone with the mannequin's box
	var rigged := AutoRig.build_scene(holder, j, "StatueRigged")
	var skel := ModelLoader.find_skeleton(rigged)
	var same := 0
	var total := 0
	var limb_same := 0
	var limb_total := 0
	var tsegs := AutoRig.segments(truth)
	var rverts := PackedVector3Array()
	var vi := 0
	var miss := {}
	for mi in AutoRig.meshes(rigged):
		for si in mi.mesh.get_surface_count():
			var arr: Array = mi.mesh.surface_get_arrays(si)
			var b: PackedInt32Array = arr[Mesh.ARRAY_BONES]
			var w: PackedFloat32Array = arr[Mesh.ARRAY_WEIGHTS]
			var per := b.size() / (arr[Mesh.ARRAY_VERTEX] as PackedVector3Array).size()
			for v in (arr[Mesh.ARRAY_VERTEX] as PackedVector3Array).size():
				var best := 0
				for k in per:
					if w[v * per + k] > w[v * per + best]:
						best = k
				var name := skel.get_bone_name(b[v * per + best])
				total += 1
				# middle of a limb (20-80 % along its bone): must follow that bone
				var tb := truth_bone[vi]
				if tb.ends_with("UpperArm") or tb.ends_with("LowerArm") or tb.ends_with("UpperLeg") or tb.ends_with("LowerLeg"):
					var seg: Array = tsegs[tb]
					var p: Vector3 = (arr[Mesh.ARRAY_VERTEX] as PackedVector3Array)[v]
					var ax: Vector3 = seg[1] - seg[0]
					var t: float = (p - seg[0]).dot(ax) / ax.length_squared()
					if t > 0.2 and t < 0.8:
						limb_total += 1
						if name == tb:
							limb_same += 1
				if name == truth_bone[vi]:
					same += 1
				elif OS.get_cmdline_user_args().has("--verbose-test"):
					miss[truth_bone[vi] + "->" + name] = miss.get(truth_bone[vi] + "->" + name, 0) + 1
				vi += 1
	if not miss.is_empty():
		print("  skin misses: ", miss)
	var share := float(same) / maxf(total, 1)
	_check("limb middles follow their bone", limb_same == limb_total and limb_total > 0, "%d / %d" % [limb_same, limb_total])
	# whole body: only reported (the boxes' ends and the bones' ends differ by a few cm, and the
	# pelvis / shoulder boxes go partly to the thigh / upper arm, which is the method's known limit)
	_check("skin same-bone share (report, > 60 %)", share > 0.6, "%d / %d = %.1f %%" % [same, total, 100 * share])

	# 5. GLB round trip
	var args := OS.get_cmdline_user_args()
	var oi := args.find("--out")
	var out := args[oi + 1] if oi >= 0 and oi + 1 < args.size() else OS.get_user_data_dir().path_join("statue_rigged.glb")
	var err := AutoRig.save_glb(rigged, out)
	_check("GLB written", err == OK, out)
	var back := ModelLoader.load_model(out)
	var bs := ModelLoader.find_skeleton(back) if back else null
	_check("GLB read back with a skeleton", bs != null)
	if bs:
		_check("humanoid bones present", ModelLoader.missing_humanoid(bs).is_empty(), ",".join(ModelLoader.missing_humanoid(bs)))
		var i := bs.find_bone("leftLowerArm")
		var g := bs.get_bone_global_rest(i).origin
		_check("bones keep their place", g.distance_to(j["leftLowerArm"]) < 1e-4, str(g))
	quit(1 if failed else 0)
