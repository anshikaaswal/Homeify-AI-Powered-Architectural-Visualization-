"""Mandatory geometry validation before any 3D mesh is generated."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from shapely.geometry import Point, Polygon, box
from shapely.validation import make_valid

from .geometry import distance, point_segment_distance


def _finite(*values: float) -> bool:
    return all(math.isfinite(float(v)) for v in values)


def _polygon(points: Sequence[Sequence[float]]) -> Polygon | None:
    if len(points) < 3:
        return None
    try:
        shape = Polygon([(float(p[0]), float(p[1])) for p in points])
        if not shape.is_valid:
            fixed = make_valid(shape)
            parts = [g for g in getattr(fixed, "geoms", [fixed]) if g.geom_type == "Polygon"]
            shape = max(parts, key=lambda g: g.area) if parts else shape
        return shape if not shape.is_empty else None
    except Exception:
        return None


def validate_geometry(model: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []

    def add(id_: str, label: str, ok: bool, detail: str, *, critical: bool = False,
            value: Any = None, limit: Any = None) -> None:
        status = "PASS" if ok else ("FAIL" if critical else "WARNING")
        checks.append({"id": id_, "label": label, "status": status,
                       "detail": detail, "value": value, "limit": limit})
        if not ok:
            (errors if critical else warnings).append(detail)

    walls = model.get("walls", [])
    rooms = model.get("rooms", [])
    doors = model.get("doors", [])
    windows = model.get("windows", [])
    furniture = model.get("furniture", [])
    footprint = _polygon(model.get("footprint", []))
    scale = model.get("scale", {})

    add("units", "Measurement units", model.get("units") == "m" and float(scale.get("metersPerPixel", 0)) > 0,
        "World units and pixel scale are consistent" if scale.get("metersPerPixel", 0) > 0
        else "Missing or invalid pixel scale", critical=True)

    finite = all(
        _finite(*wall["start"], *wall["end"], wall["thickness"], wall["height"])
        for wall in walls
    ) and all(_finite(*room["centroid"], room["area"]) for room in rooms)
    add("finite", "Finite coordinates", finite,
        "All geometry values are finite" if finite else "NaN or infinite geometry detected", critical=True)

    add("footprint", "Building footprint", footprint is not None and footprint.area > 0.5,
        f"Footprint area {footprint.area:.2f} m2" if footprint else "Invalid building footprint", critical=True)

    add("walls-present", "Wall reconstruction", len(walls) >= 3,
        f"{len(walls)} connected wall segments", critical=True)

    bad_walls = [w["id"] for w in walls
                 if distance(w["start"], w["end"]) < 0.15 or w["thickness"] <= 0 or w["thickness"] > 0.45]
    add("wall-dimensions", "Wall dimensions", not bad_walls,
        "All walls have positive length and plausible thickness" if not bad_walls
        else f"Implausible walls: {', '.join(bad_walls[:6])}", critical=True)

    duplicates: list[str] = []
    for i, first in enumerate(walls):
        for second in walls[i + 1:]:
            d1, _ = point_segment_distance(first["start"], second["start"], second["end"])
            d2, _ = point_segment_distance(first["end"], second["start"], second["end"])
            if max(d1, d2) < 0.04 and distance(first["start"], first["end"]) >= distance(second["start"], second["end"]) * 0.8:
                duplicates.append(second["id"])
    add("duplicate-walls", "Duplicate walls", not duplicates,
        "No overlapping wall segments" if not duplicates else f"Duplicate walls: {', '.join(duplicates[:6])}")

    connected = 0
    for wall in walls:
        ends = [wall["start"], wall["end"]]
        if any(
            min(distance(point, other["start"]), distance(point, other["end"]),
                point_segment_distance(point, other["start"], other["end"])[0]) <= 0.12
            for other in walls if other["id"] != wall["id"]
            for point in ends
        ):
            connected += 1
    ratio = connected / max(1, len(walls))
    add("wall-connectivity", "Wall connectivity", ratio >= 0.75,
        f"{connected}/{len(walls)} walls connect to the network", value=round(ratio, 3), limit=0.75)

    wall_by_id = {w["id"]: w for w in walls}
    valid_rooms = 0
    overlapping_rooms: list[str] = []
    shapes: dict[str, Polygon] = {}
    for room in rooms:
        shape = _polygon(room["polygon"])
        if shape is None or shape.area < 0.3:
            continue
        valid_rooms += 1
        shapes[room["id"]] = shape
    for i, (id_a, shape_a) in enumerate(shapes.items()):
        for id_b, shape_b in list(shapes.items())[i + 1:]:
            if shape_a.intersection(shape_b).area > 0.05 * min(shape_a.area, shape_b.area):
                overlapping_rooms.append(f"{id_a}/{id_b}")
    add("room-polygons", "Room polygons", valid_rooms == len(rooms) and len(rooms) > 0,
        f"{valid_rooms}/{len(rooms)} valid room polygons", critical=True)
    add("room-overlap", "Room boundary alignment", not overlapping_rooms,
        "Room polygons do not overlap" if not overlapping_rooms else f"Overlapping rooms: {overlapping_rooms[:4]}")

    if footprint is not None:
        outside = [r["id"] for r in rooms if not footprint.covers(Point(r["centroid"]))]
        add("room-in-footprint", "Rooms inside footprint", not outside,
            "All room centroids lie inside the building" if not outside else f"Rooms outside footprint: {outside[:4]}")

    door_wall_ok = all(
        o["wallId"] in wall_by_id and
        point_segment_distance(o["center"], wall_by_id[o["wallId"]]["start"],
                               wall_by_id[o["wallId"]]["end"])[0] <= max(0.35, wall_by_id[o["wallId"]]["thickness"] / 2 + 0.15)
        for o in doors
    )
    add("door-association", "Door-to-wall association", door_wall_ok,
        "All doors are attached to a valid wall" if door_wall_ok else "Floating door detected", critical=True)
    door_width_ok = all(0.55 <= o["width"] <= 1.5 and 1.8 <= o["height"] <= 2.4 for o in doors)
    add("door-dimensions", "Door dimensions", door_width_ok,
        "All door widths and heights are plausible" if door_width_ok else "Invalid door dimensions")

    window_wall_ok = all(
        o["wallId"] in wall_by_id and
        point_segment_distance(o["center"], wall_by_id[o["wallId"]]["start"],
                               wall_by_id[o["wallId"]]["end"])[0] <= max(0.35, wall_by_id[o["wallId"]]["thickness"] / 2 + 0.15)
        for o in windows
    )
    add("window-association", "Window-to-wall association", window_wall_ok,
        "All windows are attached to a valid wall" if window_wall_ok else "Floating window detected", critical=True)
    window_dim_ok = all(0.25 <= o["width"] <= 5.0 and 0.0 <= o["sillHeight"] <= 1.8 for o in windows)
    add("window-dimensions", "Window dimensions", window_dim_ok,
        "All window sizes and sill heights are plausible" if window_dim_ok else "Invalid window dimensions")

    room_by_id = {r["id"]: r for r in rooms}
    furniture_in_room = all(item["roomId"] in room_by_id for item in furniture)
    add("furniture-room", "Furniture room association", furniture_in_room,
        "All furniture references a detected room" if furniture_in_room else "Orphan furniture detected")

    collisions: list[str] = []
    floor_items: dict[str, list[tuple[str, Any]]] = {}
    # Rugs and wall-mounted/inset pieces legitimately share floor space with
    # the furniture they decorate or sit on.
    non_blocking = {"rug", "television", "mirror", "sink", "stove", "ceiling_light"}
    for item in furniture:
        if item.get("type") in non_blocking:
            continue
        cx, _, cz = item["position"]
        width, _, depth = item["size"]
        yaw = float(item.get("rotation", 0.0))
        if abs(yaw) < 0.01:
            shape = box(cx - width / 2, cz - depth / 2, cx + width / 2, cz + depth / 2)
        else:
            from shapely.affinity import rotate
            shape = rotate(box(cx - width / 2, cz - depth / 2, cx + width / 2, cz + depth / 2),
                           math.degrees(yaw), origin=(cx, cz), use_radians=False)
        room_id = item["roomId"]
        room_shape = shapes.get(room_id)
        if room_shape is not None and not room_shape.buffer(0.01).covers(shape):
            collisions.append(f"{item['id']} outside {room_id}")
        for other_id, other_shape in floor_items.get(room_id, []):
            if shape.intersection(other_shape).area > 0.01:
                collisions.append(f"{item['id']} overlaps {other_id}")
        floor_items.setdefault(room_id, []).append((item["id"], shape))
    add("furniture-placement", "Furniture containment and collisions", not collisions,
        "All furniture fits inside its room without collisions" if not collisions
        else f"{len(collisions)} furniture placement issue(s): {collisions[:3]}")

    scale_note = str(scale.get("source", ""))
    if scale_note == "estimated":
        add("scale-evidence", "Dimension calibration", False,
            "No verified scale found; geometry is for preview only", value=scale_note, limit="printed dimension")
    else:
        add("scale-evidence", "Dimension calibration", True,
            f"Scale derived from {scale_note}", value=scale_note)

    status = "invalid" if errors else ("valid-with-warnings" if warnings else "valid")
    return {"status": status, "checks": checks, "errors": errors, "warnings": warnings}
