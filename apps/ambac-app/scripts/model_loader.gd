class_name ModelLoader
extends RefCounted
## Loads a glTF / GLB model at run time and finds its Skeleton3D.
## res:// paths use the editor import; any other path (a file the user
## picked) is read with GLTFDocument, so it works in exported builds too.

const HUMANOID_REQUIRED := [
	"hips", "spine", "head",
	"leftUpperArm", "leftLowerArm", "leftHand",
	"rightUpperArm", "rightLowerArm", "rightHand",
	"leftUpperLeg", "leftLowerLeg", "leftFoot",
	"rightUpperLeg", "rightLowerLeg", "rightFoot",
]


static func load_model(path: String) -> Node3D:
	if path.begins_with("res://") and ResourceLoader.exists(path):
		var packed := load(path) as PackedScene
		if packed:
			return packed.instantiate() as Node3D
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	var err := doc.append_from_file(path, state)
	if err != OK:
		push_error("ModelLoader: cannot read %s (error %d)" % [path, err])
		return null
	return doc.generate_scene(state) as Node3D


static func find_skeleton(root: Node) -> Skeleton3D:
	if root is Skeleton3D:
		return root
	for c in root.get_children():
		var s := find_skeleton(c)
		if s:
			return s
	return null


## Humanoid bone names that the skeleton lacks (exact names only for now;
## name guessing stays in the backend, ambac_py.rig.guess).
static func missing_humanoid(skel: Skeleton3D) -> PackedStringArray:
	var out := PackedStringArray()
	for b in HUMANOID_REQUIRED:
		if skel.find_bone(b) < 0:
			out.append(b)
	return out
