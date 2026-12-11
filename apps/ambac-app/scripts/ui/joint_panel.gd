class_name JointPanel
extends PanelContainer
## Right-hand panel: pick a bone, turn its joints with sliders.
## Sliders go a full turn (-180..180 deg) on purpose: the backend tracks the
## target with limited torque, so going past the range shows where the body stops.

signal angles_changed(bone: String, angles: Dictionary)
signal bone_selected(bone: String)

var joints_by_bone := {}     # bone -> {axis: {lo, hi}}
var targets := {}            # bone -> {axis: rad}

var _bone_pick: OptionButton
var _rows := {}              # axis -> {slider, label}
var _hold := false


func _ready() -> void:
	custom_minimum_size = Vector2(320, 0)
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 10)
	add_child(box)
	var title := Label.new()
	title.text = "関節"
	title.add_theme_font_size_override("font_size", 18)
	box.add_child(title)
	_bone_pick = OptionButton.new()
	_bone_pick.item_selected.connect(_on_bone_selected)
	box.add_child(_bone_pick)
	for axis in ["x", "y", "z"]:
		var label := Label.new()
		label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
		box.add_child(label)
		var slider := HSlider.new()
		slider.min_value = -180
		slider.max_value = 180
		slider.step = 1
		slider.value_changed.connect(_on_slider.bind(axis))
		box.add_child(slider)
		_rows[axis] = {"slider": slider, "label": label}
	var reset := Button.new()
	reset.text = "このボーンを休み姿勢に戻す"
	reset.pressed.connect(_reset_bone)
	box.add_child(reset)
	var hint := Label.new()
	hint.text = "関節の近くをクリックして選び、色の輪をドラッグして回せます（右ドラッグでカメラ）。範囲の外は可動域の端で止まります。床の線は支えの範囲、玉は重心と関節のきつさ（緑・黄・赤）です。"
	hint.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	hint.modulate = Color(1, 1, 1, 0.7)
	box.add_child(hint)


## `joints` = model.load result "joints".
func set_joints(joints: Array) -> void:
	joints_by_bone.clear()
	for j in joints:
		var b: String = j["bone"]
		if not joints_by_bone.has(b):
			joints_by_bone[b] = {}
		joints_by_bone[b][j["axis"]] = {"lo": j["lo"], "hi": j["hi"]}
	_bone_pick.clear()
	for b in joints_by_bone:
		_bone_pick.add_item(b)
	var start := 0
	for k in _bone_pick.item_count:
		if _bone_pick.get_item_text(k) == "leftUpperArm":
			start = k
	if _bone_pick.item_count > 0:
		_bone_pick.select(start)
		_on_bone_selected(start)


func current_bone() -> String:
	return _bone_pick.get_item_text(_bone_pick.selected) if _bone_pick.selected >= 0 else ""


func show_bone(bone: String) -> void:
	for k in _bone_pick.item_count:
		if _bone_pick.get_item_text(k) == bone:
			_bone_pick.select(k)
			_on_bone_selected(k)


func _on_bone_selected(_idx: int) -> void:
	var b := current_bone()
	var lim: Dictionary = joints_by_bone.get(b, {})
	var t: Dictionary = targets.get(b, {})
	_hold = true
	for axis in _rows:
		var row: Dictionary = _rows[axis]
		var on := lim.has(axis)
		row["slider"].editable = on
		row["slider"].value = rad_to_deg(t.get(axis, 0.0))
		_update_label(axis)
	_hold = false
	bone_selected.emit(b)


func _on_slider(value: float, axis: String) -> void:
	_update_label(axis)
	if _hold:
		return
	var b := current_bone()
	if not targets.has(b):
		targets[b] = {}
	targets[b][axis] = deg_to_rad(value)
	angles_changed.emit(b, targets[b])


func _update_label(axis: String) -> void:
	var row: Dictionary = _rows[axis]
	var lim: Dictionary = joints_by_bone.get(current_bone(), {})
	if not lim.has(axis):
		row["label"].text = "%s 軸：なし" % axis
		return
	var lo := rad_to_deg(lim[axis]["lo"])
	var hi := rad_to_deg(lim[axis]["hi"])
	var v: float = row["slider"].value
	var mark := "" if v >= lo - 0.5 and v <= hi + 0.5 else "・範囲外"
	row["label"].text = "%s 軸：目標 %d°（範囲 %d〜%d°）%s" % [axis, v, lo, hi, mark]


func _reset_bone() -> void:
	var b := current_bone()
	targets[b] = {}
	_on_bone_selected(_bone_pick.selected)
	angles_changed.emit(b, {})
