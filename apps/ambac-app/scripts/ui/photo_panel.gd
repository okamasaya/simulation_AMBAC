class_name PhotoPanel
extends Control
## The reference photo in a corner, with the landmarks MediaPipe found drawn on it
## (contract v0.4 pose.from_image). Grey points were not seen well (visibility < 0.5):
## those limbs keep their angles, so the user knows what to fix by hand.

const WIDTH := 300.0
const BONES := [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24],
	[23, 25], [25, 27], [27, 31], [27, 29], [24, 26], [26, 28], [28, 32], [28, 30], [15, 19], [16, 20]]
const LEFT := [11, 13, 15, 19, 23, 25, 27, 29, 31]

var tex: Texture2D
var points: Array = []
var vis: Array = []


func show_photo(path: String, image: Dictionary) -> bool:
	var img := Image.load_from_file(path)
	if img == null or img.is_empty():
		return false
	tex = ImageTexture.create_from_image(img)
	points = image.get("points", [])
	vis = image.get("visibility", [])
	custom_minimum_size = Vector2(WIDTH, WIDTH * img.get_height() / max(1.0, float(img.get_width())))
	size = custom_minimum_size
	visible = true
	queue_redraw()
	return true


## One frame of a video: a PNG thumbnail (base64, from pose.from_video) and its landmarks (may be empty).
func show_frame(png_b64: String, image: Dictionary) -> bool:
	if png_b64 != "":
		var img := Image.new()
		if img.load_png_from_buffer(Marshalls.base64_to_raw(png_b64)) != OK:
			return false
		if tex == null or tex.get_size() != Vector2(img.get_size()):
			tex = ImageTexture.create_from_image(img)
		else:
			(tex as ImageTexture).update(img)
		custom_minimum_size = Vector2(WIDTH, WIDTH * img.get_height() / max(1.0, float(img.get_width())))
		size = custom_minimum_size
	points = image.get("points", [])
	vis = image.get("visibility", [])
	visible = tex != null
	queue_redraw()
	return true


func _draw() -> void:
	if tex == null:
		return
	var s := size
	draw_texture_rect(tex, Rect2(Vector2.ZERO, s), false)
	draw_rect(Rect2(Vector2.ZERO, s), Color(1, 1, 1, 0.8), false, 2.0)
	if points.size() != 33:
		return
	for b in BONES:
		var ok: bool = vis[b[0]] >= 0.5 and vis[b[1]] >= 0.5
		var c := Color(0.55, 0.55, 0.55) if not ok else (Color(0.2, 0.9, 1.0) if b[0] in LEFT and b[1] in LEFT
			else (Color(1.0, 0.55, 0.15) if not (b[0] in LEFT or b[1] in LEFT) else Color(1, 1, 1)))
		draw_line(_p(b[0], s), _p(b[1], s), c, 2.5, true)
	for i in range(11, 33):
		draw_circle(_p(i, s), 3.0, Color(1, 1, 1) if vis[i] >= 0.5 else Color(0.5, 0.5, 0.5))


func _p(i: int, s: Vector2) -> Vector2:
	return Vector2(points[i][0] * s.x, points[i][1] * s.y)
