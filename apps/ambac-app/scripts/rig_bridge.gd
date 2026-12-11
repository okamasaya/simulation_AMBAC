class_name RigBridge
extends RefCounted
## Converts between Godot's Skeleton3D and the backend contract (§3, §4.13, §4.16).
##
## Joint angles use the same convention as ambac_py.rig.RigModel.hinge_rot:
## the bone's local rotation is  rest_local * C^T * Rx(qx) Ry(qy) Rz(qz) * C,
## C = F^T * W, W = the bone's rest rotation in the model frame and
## F = the body frame (identity when the model faces +Z, glTF / VRM 1.0).

var skeleton: Skeleton3D
var facing := Basis.IDENTITY     # F; set to Basis(Vector3.UP, PI) for a -Z facing model


func _init(skel: Skeleton3D) -> void:
	skeleton = skel


## Skeleton JSON for model.load (contract §3.2). The skeleton node's own transform
## (relative to the model root) is folded into the root bones.
func skeleton_json(model_root: Node3D) -> Dictionary:
	var to_root := model_root.global_transform.affine_inverse() * skeleton.global_transform
	var bones := []
	for i in skeleton.get_bone_count():
		var rest := skeleton.get_bone_rest(i)
		var p := skeleton.get_bone_parent(i)
		if p < 0:
			rest = to_root * rest
		var q := rest.basis.get_rotation_quaternion()
		var s := rest.basis.get_scale()
		bones.append({
			"name": skeleton.get_bone_name(i),
			"parent": null if p < 0 else skeleton.get_bone_name(p),
			"t": [rest.origin.x, rest.origin.y, rest.origin.z],
			"r": [q.x, q.y, q.z, q.w],
			"s": [s.x, s.y, s.z],
			"humanoid": null,
		})
	return {"unit_scale": 1.0, "bones": bones}


## Local rotation [x,y,z,w] of `bone` for joint angles {"x": rad, "y": rad, "z": rad}.
func local_rotation(bone: String, angles: Dictionary) -> Array:
	var i := skeleton.find_bone(bone)
	if i < 0:
		return [0, 0, 0, 1]
	var rest_local := skeleton.get_bone_rest(i).basis.orthonormalized()
	var W := skeleton.get_bone_global_rest(i).basis.orthonormalized()
	var C := facing.transposed() * W
	var E := Basis(Vector3.RIGHT, angles.get("x", 0.0)) \
		* Basis(Vector3.UP, angles.get("y", 0.0)) \
		* Basis(Vector3.BACK, angles.get("z", 0.0))
	var L := (rest_local * C.transposed() * E * C).orthonormalized()
	var q := L.get_rotation_quaternion()
	return [q.x, q.y, q.z, q.w]


## Hinge axes of `bone` in skeleton space, for its current parent pose and angles
## (the intrinsic x, then y, then z of local_rotation; same as ambac_py.rig.statics.joint_axes).
func joint_axes(bone: String, angles: Dictionary) -> Dictionary:
	var i := skeleton.find_bone(bone)
	if i < 0:
		return {}
	var p := skeleton.get_bone_parent(i)
	var parent := Basis.IDENTITY if p < 0 else skeleton.get_bone_global_pose(p).basis.orthonormalized()
	var rest_local := skeleton.get_bone_rest(i).basis.orthonormalized()
	var C := facing.transposed() * skeleton.get_bone_global_rest(i).basis.orthonormalized()
	var B := parent * rest_local * C.transposed()
	var Rx := Basis(Vector3.RIGHT, angles.get("x", 0.0))
	var Ry := Basis(Vector3.UP, angles.get("y", 0.0))
	return {"x": B * Vector3.RIGHT, "y": B * Rx * Vector3.UP, "z": B * Rx * Ry * Vector3.BACK}


## Apply a pose.frame notification (contract §4.16) to the skeleton.
func apply_frame(params: Dictionary) -> void:
	var bones: Dictionary = params.get("bones", {})
	for name in bones:
		var i := skeleton.find_bone(name)
		if i >= 0:
			var v: Array = bones[name]
			skeleton.set_bone_pose_rotation(i, Quaternion(v[0], v[1], v[2], v[3]))
	var tr: Dictionary = params.get("translations", {})
	for name in tr:
		var i := skeleton.find_bone(name)
		if i >= 0:
			var v: Array = tr[name]
			skeleton.set_bone_pose_position(i, Vector3(v[0], v[1], v[2]))
