class_name AutoRig
extends RefCounted
## Puts a humanoid skeleton into a model that has none (a photo scan, a statue), so the app can
## pose it. Minimal on purpose (design: "rig assistant", v0.2):
##   1. the person clicks 14 landmarks on the model in T-pose (LANDMARKS);
##      each click becomes a point inside the body: the middle of where the view ray enters
##      and leaves the mesh (interior_point);
##   2. the bundled mannequin's bone layout (same as ambac_py.rig.t_pose_skeleton) is fitted to
##      those points; bones nobody clicks (spine, chest, shoulders, toes...) are placed by the
##      mannequin's proportions (fit_joints);
##   3. each vertex follows its nearest bone segment, blended with the second nearest near joints
##      (skin_weights);
##   4. the result is a Skeleton3D + skinned mesh with every rest rotation = identity, which can
##      be written to GLB (build_scene / save_glb) and opened like any other model.
## Assumes the model stands upright (+Y), faces +Z, and is in T-pose (arms out to the sides).

# key, label shown to the person. "left" is the model's own left (+X), on the right of the screen
# when the model faces you.
const LANDMARKS := [
	["headTop", "頭のてっぺん"],
	["neck", "首の付け根"],
	["leftUpperArm", "左の肩（モデルの左＝画面の右）"],
	["leftLowerArm", "左のひじ"],
	["leftHand", "左の手首"],
	["rightUpperArm", "右の肩（画面の左）"],
	["rightLowerArm", "右のひじ"],
	["rightHand", "右の手首"],
	["leftUpperLeg", "左の脚の付け根（股関節）"],
	["leftLowerLeg", "左のひざ"],
	["leftFoot", "左の足首"],
	["rightUpperLeg", "右の脚の付け根（股関節）"],
	["rightLowerLeg", "右のひざ"],
	["rightFoot", "右の足首"],
]

# Mannequin layout (tools/make_mannequin.py): bone -> parent, in order (parents first).
const BONES := [
	["hips", ""], ["spine", "hips"], ["chest", "spine"], ["upperChest", "chest"],
	["neck", "upperChest"], ["head", "neck"],
	["leftShoulder", "upperChest"], ["leftUpperArm", "leftShoulder"], ["leftLowerArm", "leftUpperArm"],
	["leftHand", "leftLowerArm"], ["leftIndexProximal", "leftHand"],
	["leftUpperLeg", "hips"], ["leftLowerLeg", "leftUpperLeg"], ["leftFoot", "leftLowerLeg"], ["leftToes", "leftFoot"],
	["rightShoulder", "upperChest"], ["rightUpperArm", "rightShoulder"], ["rightLowerArm", "rightUpperArm"],
	["rightHand", "rightLowerArm"], ["rightIndexProximal", "rightHand"],
	["rightUpperLeg", "hips"], ["rightLowerLeg", "rightUpperLeg"], ["rightFoot", "rightLowerLeg"], ["rightToes", "rightFoot"],
]
const MANNEQUIN_HEIGHT := 1.79      # head top of the mannequin, metres
const MANNEQUIN_ANKLE := 0.08       # its ankle (foot bone) height


## Every triangle of every mesh under root, in root's space: PackedVector3Array, 3 points each.
static func triangles(root: Node3D) -> PackedVector3Array:
	var out := PackedVector3Array()
	for mi in meshes(root):
		var xf := root.global_transform.affine_inverse() * mi.global_transform
		var tris := mi.mesh.get_faces()
		for p in tris:
			out.append(xf * p)
	return out


static func meshes(root: Node) -> Array[MeshInstance3D]:
	var out: Array[MeshInstance3D] = []
	if root is MeshInstance3D and (root as MeshInstance3D).mesh:
		out.append(root)
	for c in root.get_children():
		out.append_array(meshes(c))
	return out


## The point inside the body under a click. The ray (from, dir) finds the clicked surface point;
## then a level ray through that point (the view direction with its up/down part taken away)
## finds where the body is entered and left, and the middle of the two is returned.
## The level ray matters: a camera that looks up at the head would otherwise leave through the
## top of the head and put the point too far forward (seen in the test: 4 cm). Null on a miss.
static func interior_point(tris: PackedVector3Array, from: Vector3, dir: Vector3) -> Variant:
	var span := _hits(tris, from, dir)
	if span.is_empty():
		return null
	var surf: Vector3 = from + dir * float(span[0])
	var level := Vector3(dir.x, 0.0, dir.z)
	if level.length() < 1e-3:          # looking straight down: keep the view ray
		return from + dir * (0.5 * (span[0] + span[1]))
	level = level.normalized()
	var start: Vector3 = surf - level * 10.0
	var s2 := _hits(tris, start, level)
	if s2.is_empty():
		return surf
	var mid: Vector3 = start + level * (0.5 * (s2[0] + s2[1]))
	# back onto the view ray, at the body's middle depth, so the point stays under the cursor
	var along := dir.dot(level)
	if along < 1e-3:
		return mid
	return from + dir * ((mid - from).dot(level) / along)


## Nearest and farthest hit distance of a ray with the triangles ([] on a miss).
static func _hits(tris: PackedVector3Array, from: Vector3, dir: Vector3) -> Array:
	var near := INF
	var far := -INF
	for i in range(0, tris.size(), 3):
		var hit: Variant = Geometry3D.ray_intersects_triangle(from, dir, tris[i], tris[i + 1], tris[i + 2])
		if hit == null:
			continue
		var t: float = (hit - from).dot(dir)
		near = minf(near, t)
		far = maxf(far, t)
	return [] if near == INF else [near, far]


## Bone head positions (root space) from the 14 landmarks: {bone: Vector3}, every bone in BONES.
static func fit_joints(pts: Dictionary) -> Dictionary:
	var j := {}
	for k in ["leftUpperArm", "leftLowerArm", "leftHand", "rightUpperArm", "rightLowerArm", "rightHand",
			"leftUpperLeg", "leftLowerLeg", "leftFoot", "rightUpperLeg", "rightLowerLeg", "rightFoot", "neck"]:
		j[k] = pts[k]
	var top: Vector3 = pts["headTop"]
	var s := (top.y - minf(pts["leftFoot"].y, pts["rightFoot"].y)) / (MANNEQUIN_HEIGHT - MANNEQUIN_ANKLE)
	# mannequin: hips 0.05 above the leg joints (whose middle is the hips' x, z)
	var legs: Vector3 = (pts["leftUpperLeg"] + pts["rightUpperLeg"]) * 0.5
	j["hips"] = legs + Vector3(0, 0.05 * s, 0)
	# spine, chest, upperChest at the mannequin's fractions of hips -> neck (0.10, 0.25, 0.38 of 0.50)
	var neck: Vector3 = pts["neck"]
	j["spine"] = j["hips"].lerp(neck, 0.20)
	j["chest"] = j["hips"].lerp(neck, 0.50)
	j["upperChest"] = j["hips"].lerp(neck, 0.76)
	# head: 0.10 of the 0.34 from neck to top
	# (only the height of the top is used: a click on the crown is easily a little off forward)
	j["head"] = neck + Vector3(0, (top.y - neck.y) * 0.10 / 0.34, 0)
	for side in ["left", "right"]:
		var ua: Vector3 = pts[side + "UpperArm"]
		var uc: Vector3 = j["upperChest"]
		var sh := uc.lerp(ua, 0.03 / 0.17)
		sh.y = ua.y
		j[side + "Shoulder"] = sh
		var hand: Vector3 = pts[side + "Hand"]
		j[side + "IndexProximal"] = hand + (hand - pts[side + "LowerArm"]).normalized() * 0.09 * s
		j[side + "Toes"] = pts[side + "Foot"] + Vector3(0, -0.07, 0.13) * s
	return j


## A segment per bone that skin follows: bone head -> the head of its main child (or a short tip).
static func segments(j: Dictionary) -> Dictionary:
	var s: float = (j["head"].y - j["leftFoot"].y) / (1.55 - MANNEQUIN_ANKLE)
	var main_child := {"hips": "spine", "spine": "chest", "chest": "upperChest", "upperChest": "neck",
		"neck": "head", "leftShoulder": "leftUpperArm", "rightShoulder": "rightUpperArm",
		"leftUpperArm": "leftLowerArm", "rightUpperArm": "rightLowerArm",
		"leftLowerArm": "leftHand", "rightLowerArm": "rightHand",
		"leftHand": "leftIndexProximal", "rightHand": "rightIndexProximal",
		"leftUpperLeg": "leftLowerLeg", "rightUpperLeg": "rightLowerLeg",
		"leftLowerLeg": "leftFoot", "rightLowerLeg": "rightFoot",
		"leftFoot": "leftToes", "rightFoot": "rightToes"}
	var out := {}
	for b in main_child:
		out[b] = [j[b], j[main_child[b]]]
	out["head"] = [j["head"], j["head"] + Vector3(0, 0.18 * s, 0)]
	out["leftToes"] = [j["leftToes"], j["leftToes"] + Vector3(0, 0, 0.06 * s)]
	out["rightToes"] = [j["rightToes"], j["rightToes"] + Vector3(0, 0, 0.06 * s)]
	# index fingers get no skin of their own (the hand segment covers them)
	return out


## Per vertex: up to 2 bones (nearest segment; the second one only near a joint, where both are
## about as near). Crude on purpose: the trunk near the hips and shoulders goes partly to the
## thigh / upper arm. (Tried dividing by the body's thickness around each bone: worse, 68 % vs 75 %
## same-bone share on the test statue; see DEVLOG F218.)
## Returns {"bones": PackedInt32Array (4 per vertex), "weights": PackedFloat32Array}.
static func skin_weights(verts: PackedVector3Array, segs: Dictionary, bone_index: Dictionary) -> Dictionary:
	var names: Array = segs.keys()
	var bones := PackedInt32Array()
	var weights := PackedFloat32Array()
	bones.resize(verts.size() * 4)
	weights.resize(verts.size() * 4)
	for v in verts.size():
		var p := verts[v]
		var d1 := INF
		var d2 := INF
		var b1 := ""
		var b2 := ""
		for b in names:
			var seg: Array = segs[b]
			var d := p.distance_to(Geometry3D.get_closest_point_to_segment(p, seg[0], seg[1]))
			if d < d1:
				d2 = d1
				b2 = b1
				d1 = d
				b1 = b
			elif d < d2:
				d2 = d
				b2 = b
		var w2 := 0.0
		if b2 != "" and d2 < d1 * 1.3 + 1e-4:
			w2 = 0.5 * (1.0 - clampf((d2 - d1) / (0.3 * d1 + 1e-4), 0.0, 1.0))
		bones[v * 4] = bone_index[b1]
		weights[v * 4] = 1.0 - w2
		if w2 > 0.0:
			bones[v * 4 + 1] = bone_index[b2]
			weights[v * 4 + 1] = w2
	return {"bones": bones, "weights": weights}


## A new scene: Node3D (name) > Skeleton3D "Skeleton" > MeshInstance3D per source surface, skinned.
## The source meshes are baked into root space; the source is not changed.
static func build_scene(source: Node3D, joints: Dictionary, name := "Rigged") -> Node3D:
	var root := Node3D.new()
	root.name = name
	var skel := Skeleton3D.new()
	skel.name = "Skeleton"
	root.add_child(skel)
	skel.owner = root
	var index := {}
	for b in BONES:
		var i := skel.get_bone_count()
		skel.add_bone(b[0])
		index[b[0]] = i
		var pos: Vector3 = joints[b[0]]
		if b[1] != "":
			skel.set_bone_parent(i, index[b[1]])
			pos -= joints[b[1]]
		skel.set_bone_rest(i, Transform3D(Basis(), pos))
	skel.reset_bone_poses()
	var skin := Skin.new()
	for b in BONES:
		skin.add_named_bind(b[0], Transform3D(Basis(), -joints[b[0]]))
	var segs := segments(joints)
	var n := 0
	for mi in meshes(source):
		var xf := source.global_transform.affine_inverse() * mi.global_transform
		var out := ArrayMesh.new()
		for si in mi.mesh.get_surface_count():
			var arr: Array = mi.mesh.surface_get_arrays(si)
			var verts: PackedVector3Array = arr[Mesh.ARRAY_VERTEX]
			for k in verts.size():
				verts[k] = xf * verts[k]
			arr[Mesh.ARRAY_VERTEX] = verts
			if arr[Mesh.ARRAY_NORMAL] != null:
				var nb := xf.basis.inverse().transposed()
				var nr: PackedVector3Array = arr[Mesh.ARRAY_NORMAL]
				for k in nr.size():
					nr[k] = (nb * nr[k]).normalized()
				arr[Mesh.ARRAY_NORMAL] = nr
			arr[Mesh.ARRAY_TANGENT] = null       # would need the same transform; let the importer redo it
			var w := skin_weights(verts, segs, index)
			arr[Mesh.ARRAY_BONES] = w["bones"]
			arr[Mesh.ARRAY_WEIGHTS] = w["weights"]
			out.add_surface_from_arrays(mi.mesh.surface_get_primitive_type(si), arr)
			var mat := mi.get_active_material(si)
			if mat:
				out.surface_set_material(si, mat)
		var m := MeshInstance3D.new()
		m.name = "Body%d" % n
		n += 1
		m.mesh = out
		m.skin = skin
		skel.add_child(m)
		m.owner = root
		m.skeleton = NodePath("..")
	return root


static func save_glb(scene: Node3D, path: String) -> Error:
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	var err := doc.append_from_scene(scene, state)
	if err != OK:
		return err
	return doc.write_to_filesystem(state, path)
