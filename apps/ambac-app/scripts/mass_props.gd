class_name MassProps
extends RefCounted
## Volume, centre of mass and inertia of each bone's share of the body, measured on the mesh
## (contract v0.3, model.load options.mass_props). The backend turns them into masses
## (density x volume) instead of the average-person table.
##
## How: rows along x, spaced `cell` apart in y and z, each find where they enter and leave the
## body (exact along the row); each inside span is cut into short pieces that go to the nearest
## bone segment (the same rule as the rig assistant's skin). Rows hit only the triangles binned to
## their (y, z) cell, so a 50 000-triangle scan takes about a second.
## Needs closed (watertight) surfaces: a row through a hole does not come back out, and is dropped
## (counted in "odd_rows").

## tris: triangle soup in the skeleton's frame (AutoRig.triangles(model)).
## segs: {bone: [head, tip]} in the same frame (segments_of).
## cell: row spacing (and longest piece along a row); 0 = 1/200 of the body's height.
## Returns {"props": {bone: {volume, com, inertia}}, "volume": total, "cells": pieces,
##          "rows": rows that hit the body, "odd_rows": rows dropped (they did not come back out),
##          "cell": row spacing}.
static func measure(tris: PackedVector3Array, segs: Dictionary, cell := 0.0) -> Dictionary:
	if tris.size() < 3 or segs.is_empty():
		return {"props": {}, "volume": 0.0, "cells": 0, "odd_rows": 0, "rows": 0, "cell": 0.0}
	var lo := tris[0]
	var hi := tris[0]
	for p in tris:
		lo = lo.min(p)
		hi = hi.max(p)
	var h := cell if cell > 0.0 else (hi.y - lo.y) / 200.0
	var ny := int(ceil((hi.y - lo.y) / h)) + 1
	var nz := int(ceil((hi.z - lo.z) / h)) + 1
	# rows sit a little off the cell grid so they do not run along the mesh's own edges
	var oy := lo.y + 0.5 * h + 0.0137 * h
	var oz := lo.z + 0.5 * h + 0.0291 * h
	var bins := {}
	for t in range(0, tris.size(), 3):
		var a := tris[t]
		var b := tris[t + 1]
		var c := tris[t + 2]
		var y0 := int(floor((minf(a.y, minf(b.y, c.y)) - oy) / h))
		var y1 := int(ceil((maxf(a.y, maxf(b.y, c.y)) - oy) / h))
		var z0 := int(floor((minf(a.z, minf(b.z, c.z)) - oz) / h))
		var z1 := int(ceil((maxf(a.z, maxf(b.z, c.z)) - oz) / h))
		for iy in range(maxi(y0, 0), mini(y1, ny - 1) + 1):
			for iz in range(maxi(z0, 0), mini(z1, nz - 1) + 1):
				var k := iy * nz + iz
				if not bins.has(k):
					bins[k] = PackedInt32Array()
				bins[k].append(t)
	var names: Array = segs.keys()
	var acc := {}           # bone -> [n, sum p, sum xx, yy, zz, xy, xz, yz]
	var odd := 0
	var rows := 0
	var n_cells := 0
	var x0 := lo.x - h
	for k in bins:
		var iy: int = k / nz
		var iz: int = k % nz
		var from := Vector3(x0, oy + iy * h, oz + iz * h)
		# hits with their direction: +1 where the ray goes in, -1 where it comes out (from the
		# triangle's winding). Counting in/out instead of odd/even keeps parts that overlap
		# (an arm pushed into the body, as game models often are) inside.
		var hits := []
		for t in bins[k]:
			var hit: Variant = Geometry3D.ray_intersects_triangle(from, Vector3.RIGHT, tris[t], tris[t + 1], tris[t + 2])
			if hit != null:
				var nx := (tris[t + 1] - tris[t]).cross(tris[t + 2] - tris[t]).x
				hits.append(Vector2((hit as Vector3).x - x0, signf(nx)))
		if hits.size() < 2:
			continue
		rows += 1
		hits.sort_custom(func(p: Vector2, q: Vector2) -> bool: return p.x < q.x)
		var u := [hits[0]]                       # a ray through a shared edge hits twice
		for i in range(1, hits.size()):
			var last: Vector2 = u[u.size() - 1]
			if hits[i].x - last.x > 1e-6 or hits[i].y != last.y:
				u.append(hits[i])
		var flip: float = u[0].y                 # the first hit goes in, whatever the winding
		var spans := PackedFloat32Array()
		var depth := 0
		for e in u:
			var was := depth
			depth += int(e.y * flip)
			if was <= 0 and depth > 0:
				spans.append(e.x)
			elif was > 0 and depth <= 0:
				spans.append(e.x)
		if depth != 0 or spans.size() % 2 == 1:
			odd += 1
			continue
		for i in range(0, spans.size(), 2):
			# the span is exact along x; cut it into pieces no longer than h, each going to the
			# bone nearest its middle (cubes on a fixed x grid were 20 % short on 10 cm legs)
			var L := spans[i + 1] - spans[i]
			var np := maxi(1, int(ceil(L / h)))
			var dl := L / np
			for j in np:
				var p := Vector3(x0 + spans[i] + (j + 0.5) * dl, from.y, from.z)
				var best := ""
				var bd := INF
				for bn in names:
					var sg: Array = segs[bn]
					var d := p.distance_squared_to(Geometry3D.get_closest_point_to_segment(p, sg[0], sg[1]))
					if d < bd:
						bd = d
						best = bn
				if not acc.has(best):
					acc[best] = [0.0, Vector3.ZERO, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
				var w := dl * h * h                 # volume of the piece
				var a2: Array = acc[best]
				a2[0] += w
				a2[1] += w * p
				a2[2] += w * (p.x * p.x + dl * dl / 12.0)
				a2[3] += w * (p.y * p.y + h * h / 12.0)
				a2[4] += w * (p.z * p.z + h * h / 12.0)
				a2[5] += w * p.x * p.y
				a2[6] += w * p.x * p.z
				a2[7] += w * p.y * p.z
				n_cells += 1
	var props := {}
	var total := 0.0
	for bn in acc:
		var a3: Array = acc[bn]
		var v: float = a3[0]
		var c: Vector3 = a3[1] / v
		var cxx: float = a3[2] / v - c.x * c.x
		var cyy: float = a3[3] / v - c.y * c.y
		var czz: float = a3[4] / v - c.z * c.z
		var cxy: float = a3[5] / v - c.x * c.y
		var cxz: float = a3[6] / v - c.x * c.z
		var cyz: float = a3[7] / v - c.y * c.z
		total += v
		# inertia per unit density about c: V (tr(C) I - C)
		props[bn] = {"volume": v, "com": [c.x, c.y, c.z],
			"inertia": [v * (cyy + czz), v * (cxx + czz), v * (cxx + cyy), -v * cxy, -v * cxz, -v * cyz]}
	return {"props": props, "volume": total, "cells": n_cells, "odd_rows": odd, "rows": rows, "cell": h}


## A segment per bone from the skeleton's rest pose, in model_root's frame: head -> the head of
## its first child; a bone without children continues its parent's direction for half that length.
static func segments_of(skel: Skeleton3D, model_root: Node3D) -> Dictionary:
	var to_root := model_root.global_transform.affine_inverse() * skel.global_transform
	var pos := {}
	for i in skel.get_bone_count():
		pos[i] = to_root * skel.get_bone_global_rest(i).origin
	var out := {}
	for i in skel.get_bone_count():
		var kids := skel.get_bone_children(i)
		var tip: Vector3
		if kids.size() > 0:
			tip = pos[kids[0]]
			if tip.distance_to(pos[i]) < 1e-6:      # first child sits on the bone: take the farthest
				for k in kids:
					if pos[k].distance_to(pos[i]) > tip.distance_to(pos[i]):
						tip = pos[k]
		else:
			var p := skel.get_bone_parent(i)
			tip = pos[i] + (pos[i] - pos[p]) * 0.5 if p >= 0 else pos[i]
		out[skel.get_bone_name(i)] = [pos[i], tip]
	return out
