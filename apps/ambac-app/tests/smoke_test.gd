extends SceneTree
## Headless check: every bundled model loads, has a Skeleton3D and all
## required humanoid bones. Run:
##   godot --headless --path . --script res://tests/smoke_test.gd
## Exit code 0 = pass.

const MODELS := ["res://assets/models/mannequin.glb"]


func _init() -> void:
	var failed := 0
	for p in MODELS:
		# Read the raw file (no editor import needed in CI).
		var model := ModelLoader.load_model(ProjectSettings.globalize_path(p))
		if model == null:
			print("FAIL %s: not loaded" % p)
			failed += 1
			continue
		var skel := ModelLoader.find_skeleton(model)
		if skel == null:
			print("FAIL %s: no Skeleton3D" % p)
			failed += 1
		else:
			var missing := ModelLoader.missing_humanoid(skel)
			if missing.size() > 0:
				print("FAIL %s: missing %s" % [p, ",".join(missing)])
				failed += 1
			else:
				print("OK   %s: %d bones" % [p, skel.get_bone_count()])
		model.free()
	quit(1 if failed else 0)
