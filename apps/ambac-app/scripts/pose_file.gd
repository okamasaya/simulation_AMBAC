class_name PoseFile
extends RefCounted
## Pose files (design doc: format "ambac-pose", version 1).
##   {"format": "ambac-pose", "version": 1, "model": "<name>",
##    "angles": {"<bone>": {"x": rad, "y": rad, "z": rad}},     <- what the sliders hold
##    "bones":  {"<bone>": [x, y, z, w]}}                        <- same as pose.set's bones
## "angles" is read back; "bones" lets other tools use the file without the joint convention.

const FORMAT := "ambac-pose"
const VERSION := 1


static func save(path: String, model_name: String, angles: Dictionary, bridge: RigBridge) -> Error:
	var bones := {}
	var clean := {}
	for b in angles:
		var a: Dictionary = angles[b]
		if a.is_empty():
			continue
		clean[b] = a.duplicate()
		bones[b] = bridge.local_rotation(b, a)
	var doc := {"format": FORMAT, "version": VERSION, "model": model_name, "angles": clean, "bones": bones}
	var f := FileAccess.open(path, FileAccess.WRITE)
	if f == null:
		return FileAccess.get_open_error()
	f.store_string(JSON.stringify(doc, "  "))
	return OK


## Returns {"angles": {...}, "model": name} or {"error": message}.
static func load_file(path: String) -> Dictionary:
	var text := FileAccess.get_file_as_string(path)
	if text == "":
		return {"error": "読めません: %s" % path}
	var doc = JSON.parse_string(text)
	if typeof(doc) != TYPE_DICTIONARY or doc.get("format") != FORMAT:
		return {"error": "ポーズのファイルではありません: %s" % path}
	if int(doc.get("version", 0)) > VERSION:
		return {"error": "新しい版のファイルです（version %s）" % doc.get("version")}
	var angles := {}
	var src: Dictionary = doc.get("angles", {})
	for b in src:
		angles[b] = {}
		for a in src[b]:
			angles[b][a] = float(src[b][a])
	return {"angles": angles, "model": doc.get("model", "")}
