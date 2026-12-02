"""Structured blueprint -> validated architectural geometry pipeline.

Each stage validates its output before the next stage consumes it.  The result
is a single JSON document (see ``lib/architecture.ts``); no meshes are created
here.  The renderer consumes only this document.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from shapely.geometry import Polygon, Point

from .compliance import assess_compliance
from .furnish import place_furniture
from .geometry import distance, point_segment_distance, polygon_metrics
from .ocr_text import SQFT_PATTERN, run_ocr
from .openings import detect_opening_candidates
from .preprocess import preprocess
from .rooms import detect_rooms
from .scale import estimate_scale
from .validate import validate_geometry
from .walls import detect_walls


def _stage(metrics: list[dict[str, Any]], name: str, started: float, produced: int,
           rejected: int = 0, confidence: float | None = None, detail: str | None = None) -> None:
    entry: dict[str, Any] = {
        "stage": name, "elapsedMs": int((time.perf_counter() - started) * 1000),
        "produced": produced, "rejected": rejected,
    }
    if confidence is not None:
        entry["confidence"] = round(confidence, 3)
    if detail:
        entry["detail"] = detail
    metrics.append(entry)


def _world(point: Sequence[float], origin: tuple[float, float], mpp: float) -> tuple[float, float]:
    return ((float(point[0]) - origin[0]) * mpp, -(float(point[1]) - origin[1]) * mpp)


def _associate_rooms(rooms: list[dict[str, Any]], walls: list[dict[str, Any]],
                     doors: list[dict[str, Any]], windows: list[dict[str, Any]],
                     origin: tuple[float, float], mpp: float) -> None:
    from shapely.geometry import Polygon
    shapes = {}
    for room in rooms:
        try:
            shapes[room["id"]] = Polygon([tuple(p) for p in room["polygon"]])
        except Exception:
            shapes[room["id"]] = None
    for room in rooms:
        shape = shapes[room["id"]]
        if shape is None:
            continue
        boundary = shape.buffer(max(0.05, mpp * 3))
        for wall in walls:
            a = Point(wall["start"])
            b = Point(wall["end"])
            mid = ((a.x + b.x) / 2, (a.y + b.y) / 2)
            if boundary.distance(Point(mid)) <= 0.12:
                room["wallIds"].append(wall["id"])
        for opening, key in ((d, "doorIds") for d in doors):
            if boundary.covers(Point(opening["center"])) or boundary.distance(Point(opening["center"])) <= 0.12:
                room[key].append(opening["id"])
        for opening in windows:
            if boundary.covers(Point(opening["center"])) or boundary.distance(Point(opening["center"])) <= 0.12:
                room["windowIds"].append(opening["id"])


def _draw_debug(debug_dir: Path, pre: object, walls_in: Sequence[object], kept: Sequence[object],
                rooms: Sequence[dict[str, Any]], doors: Sequence[dict[str, Any]],
                windows: Sequence[dict[str, Any]], final: dict[str, Any]) -> list[dict[str, str]]:
    debug_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict[str, str]] = []

    def save(name: str, label: str, image: np.ndarray) -> None:
        path = debug_dir / name
        cv2.imwrite(str(path), image)
        artifacts.append({"key": path.stem, "label": label, "path": name})

    save("01-original.png", "Original uploaded blueprint", cv2.cvtColor(pre.rgb, cv2.COLOR_RGB2BGR))  # type: ignore[attr-defined]
    x0, y0, x1, y1 = pre.crop  # type: ignore[attr-defined]
    crop = pre.rgb[y0:y1, x0:x1]  # type: ignore[attr-defined]
    save("02-crop.png", "Detected building region", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
    save("03-preprocessed.png", "Selected ink mask (text/frame removed)", pre.ink)  # type: ignore[attr-defined]
    save("04-wall-mask.png", "Architectural long-stroke evidence", pre.wall_seed)  # type: ignore[attr-defined]

    def line_canvas(mask: np.ndarray | None = None) -> np.ndarray:
        h, w = pre.ink.shape  # type: ignore[attr-defined]
        base = np.full((h, w, 3), 245, dtype=np.uint8)
        if mask is not None:
            base[mask > 0] = (120, 120, 120)
        return base

    raw_canvas = line_canvas(pre.wall_seed)  # type: ignore[attr-defined]
    for wall in walls_in:
        cv2.line(raw_canvas, (int(wall.start[0]), int(wall.start[1])),  # type: ignore[attr-defined]
                 (int(wall.end[0]), int(wall.end[1])), (30, 90, 220), 1, cv2.LINE_AA)  # type: ignore[attr-defined]
    save("05-detected-segments.png", "Raw line-segment detections", raw_canvas)
    filtered = line_canvas()
    for wall in kept:
        colour = (40, 40, 200) if wall.kind == "exterior" else (40, 170, 40)  # type: ignore[attr-defined]
        cv2.line(filtered, (int(wall.start[0]), int(wall.start[1])),  # type: ignore[attr-defined]
                 (int(wall.end[0]), int(wall.end[1])), colour, 2, cv2.LINE_AA)  # type: ignore[attr-defined]
    save("06-filtered-walls.png", "Filtered, merged and snapped walls", filtered)
    room_canvas = line_canvas(pre.wall_seed)  # type: ignore[attr-defined]
    for room in rooms:
        pts = np.array([[int(p[0]), int(p[1])] for p in room["polygonPx"]], dtype=np.int32)
        if len(pts) >= 3:
            cv2.polylines(room_canvas, [pts], True, (30, 170, 30), 2, cv2.LINE_AA)
        cx, cy = room["centroidPx"]
        cv2.putText(room_canvas, room["id"], (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (20, 20, 20), 1, cv2.LINE_AA)
    save("07-room-polygons.png", "Reconstructed room polygons", room_canvas)
    opening_canvas = line_canvas(pre.ink)  # type: ignore[attr-defined]
    for wall in kept:
        cv2.line(opening_canvas, (int(wall.start[0]), int(wall.start[1])),  # type: ignore[attr-defined]
                 (int(wall.end[0]), int(wall.end[1])), (100, 100, 100), 1, cv2.LINE_AA)  # type: ignore[attr-defined]
    for opening, colour in ((d, (20, 20, 230)) for d in doors):
        pts = np.array([opening["startPx"], opening["endPx"]], dtype=np.int32)
        cv2.line(opening_canvas, tuple(pts[0]), tuple(pts[1]), colour, 3, cv2.LINE_AA)
    for opening in windows:
        pts = np.array([opening["startPx"], opening["endPx"]], dtype=np.int32)
        cv2.line(opening_canvas, tuple(pts[0]), tuple(pts[1]), (20, 200, 230), 3, cv2.LINE_AA)
    save("08-09-openings.png", "Detected door (blue) and window (cyan) openings", opening_canvas)
    overlay = cv2.cvtColor(pre.rgb, cv2.COLOR_RGB2BGR).copy()  # type: ignore[attr-defined]
    for wall in kept:
        cv2.line(overlay, (int(wall.start[0]), int(wall.start[1])),  # type: ignore[attr-defined]
                 (int(wall.end[0]), int(wall.end[1])), (0, 0, 255), 2, cv2.LINE_AA)  # type: ignore[attr-defined]
    for room in rooms:
        pts = np.array([[int(p[0]), int(p[1])] for p in room["polygonPx"]], dtype=np.int32)
        if len(pts) >= 3:
            cv2.polylines(overlay, [pts], True, (0, 190, 0), 1, cv2.LINE_AA)
    save("10-final-geometry.png", "Reconstructed 2D geometry over the blueprint", overlay)
    # A top-down preview of the validated model (the interactive 3D view is the renderer).
    preview = np.full((700, 700, 3), 248, dtype=np.uint8)
    pts = np.array([final["footprint"]], dtype=np.float64)
    pts[..., 0] = (pts[..., 0] - pts[..., 0].min()) 
    pts[..., 1] = (pts[..., 1] - pts[..., 1].min())
    span = max(pts[..., 0].ptp() if hasattr(pts[..., 0], 'ptp') else np.ptp(pts[..., 0]),
               np.ptp(pts[..., 1]), 1e-6)
    pts[..., 0] = 40 + pts[..., 0] / span * 620
    pts[..., 1] = 40 + pts[..., 1] / span * 620
    cv2.polylines(preview, [pts.astype(np.int32)], True, (0, 0, 0), 2, cv2.LINE_AA)
    save("11-validated-2d.png", "Validated 2D model preview (3D rendered by the viewer)", preview)
    return artifacts


def reconstruct(image_path: str, *, debug_dir: str | None = None,
                manual_meters_per_pixel: float | None = None,
                manual_building_width_m: float | None = None,
                wall_height_m: float = 2.8,
                corrections: dict[str, Any] | None = None) -> dict[str, Any]:
    metrics: list[dict[str, Any]] = []
    ocr = run_ocr(cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB))
    t = time.perf_counter()
    full = preprocess(image_path, [[p for p in word.box] for word in ocr.words])
    x0, y0, x1, y1 = full.crop
    # Keep a margin around the footprint: printed dimensions and door symbols
    # often sit just outside the walls.
    pad = int(round(0.10 * max(x1 - x0, y1 - y0)))
    px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
    px1, py1 = min(full.ink.shape[1], x1 + pad), min(full.ink.shape[0], y1 + pad)
    from dataclasses import replace
    footprint_crop = (full.footprint.reshape(-1, 2) - np.array([px0, py0], dtype=np.float32)).reshape(-1, 1, 2).astype(np.int32) \
        if full.footprint is not None and len(full.footprint) else full.footprint
    pre = replace(
        full,
        rgb=full.rgb[py0:py1, px0:px1], gray=full.gray[py0:py1, px0:px1],
        ink=full.ink[py0:py1, px0:px1], wall_seed=full.wall_seed[py0:py1, px0:px1],
        wall_mask=full.wall_mask[py0:py1, px0:px1] if full.wall_mask is not None else None,
        wall_centerline=full.wall_centerline[py0:py1, px0:px1] if full.wall_centerline is not None else None,
        footprint=footprint_crop, crop=(0, 0, px1 - px0, py1 - py0),
    )
    x0, y0 = px0, py0
    # OCR runs on the original image; geometry works on the downscaled image.
    # Convert original pixels -> working pixels *before* removing the crop,
    # otherwise labels/areas on large uploads land far outside the plan and are
    # either dropped or assigned to the wrong room.
    ocr_scale = 1.0 / max(float(full.downscale), 1e-9)

    def _ocr_point(point: Sequence[float]) -> tuple[float, float]:
        return (float(point[0]) * ocr_scale - x0, float(point[1]) * ocr_scale - y0)

    for word in ocr.words:
        word.box = [_ocr_point(p) for p in word.box]
        word.center = _ocr_point(word.center)
    ocr.areas_m2 = [(v, _ocr_point(c), t_) for v, c, t_ in ocr.areas_m2]
    ocr.dimensions_m = [(v, _ocr_point(c), t_, o) for v, c, t_, o in ocr.dimensions_m]
    ocr.room_labels = [(rt, text, _ocr_point(c)) for rt, text, c in ocr.room_labels]
    _stage(metrics, "preprocess", t, produced=1, confidence=0.9 if ocr.available else 0.6,
           detail=f"paper={full.paper_rgb}, strategy={full.chosen}, crop={full.crop}; " + "; ".join(full.notes))

    t = time.perf_counter()
    wall_result = detect_walls(pre)
    detected_walls = wall_result["walls"]
    if len(detected_walls) < 3:
        raise RuntimeError("no_walls: insufficient wall evidence to reconstruct the building")
    _stage(metrics, "wall-detection", t, len(detected_walls), wall_result["rejected"],
           confidence=float(np.mean([w.confidence for w in detected_walls])),
           detail=f"raw={wall_result['rawCount']}, merged={wall_result['mergedCount']}")

    for index, wall in enumerate(detected_walls, start=1):
        wall.id = f"wall-{index}"
    x0, y0, x1, y1 = pre.crop
    footprint_bbox_px = max(x1 - x0, y1 - y0)
    # The bbox estimate assumes an 11 m building, which is too coarse for small
    # plans: a 7 m studio reads 57% larger, so real 1.5 m windows exceed the
    # opening-length filter.  When a declared GFA is available, its ratio to
    # the footprint pixel area gives a much better scale.  Keep the smaller of
    # the two estimates so large/multi-floor plans stay permissive rather than
    # over-filtering openings.
    bbox_estimate = 11.0 / max(1.0, footprint_bbox_px)
    gfa_m2 = float(getattr(ocr, "declared", {}).get("gfa_m2") or 0.0)
    footprint_area_px = 0.0
    if pre.footprint is not None:
        footprint_area_px = float(cv2.contourArea(
            pre.footprint.reshape(-1, 1, 2).astype(np.float32)))
    if gfa_m2 > 1.0 and footprint_area_px > 1000.0:
        rough_mpp = min(bbox_estimate, (gfa_m2 / footprint_area_px) ** 0.5)
    else:
        rough_mpp = bbox_estimate

    t = time.perf_counter()
    room_result = detect_rooms(pre, detected_walls, ocr, rough_mpp)
    raw_rooms = room_result["rooms"]
    if not raw_rooms:
        raise RuntimeError("no_rooms: no enclosed rooms could be reconstructed")
    _stage(metrics, "room-detection", t, len(raw_rooms), room_result["rejected"],
           confidence=float(np.mean([r["confidence"] for r in raw_rooms])))

    # Rooms are detected first so furniture outlines can be excluded from
    # opening detection; otherwise cabinet lines are mistaken for windows.
    t = time.perf_counter()
    opening_result = detect_opening_candidates(
        pre.ink, detected_walls, rough_mpp,
        [room["polygonPx"] for room in raw_rooms],
    )
    raw_openings = opening_result["candidates"]
    _stage(metrics, "opening-detection", t, len(raw_openings), opening_result["rejected"],
           detail="candidate interruptions on validated walls")

    footprint_shape = Polygon([tuple(p[0]) for p in pre.footprint.reshape(-1, 1, 2)]) \
        if pre.footprint is not None and len(pre.footprint) >= 3 else None
    footprint_area_px = float(footprint_shape.area) if footprint_shape and footprint_shape.is_valid else 0.0
    t = time.perf_counter()
    scale = estimate_scale(raw_rooms, detected_walls, ocr, footprint_area_px,
                           manual_meters_per_pixel, manual_building_width_m,
                           footprint_bbox_px)
    mpp = scale.meters_per_pixel
    _stage(metrics, "dimension-calibration", t, 1, 0, scale.confidence,
           detail=f"source={scale.source}, m/px={mpp:.6f}; " + (scale.note or ""))

    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    footprint_world = [_world(p[0], (cx, cy), mpp) for p in pre.footprint.reshape(-1, 1, 2)] \
        if pre.footprint is not None else []

    walls: list[dict[str, Any]] = []
    for index, wall in enumerate(detected_walls, start=1):
        start = _world(wall.start, (cx, cy), mpp)
        end = _world(wall.end, (cx, cy), mpp)
        walls.append({
            "id": f"wall-{index}",
            "start": list(start), "end": list(end),
            "thickness": round(float(np.clip(wall.thickness_px * mpp, 0.10, 0.32)), 3),
            "height": wall_height_m,
            "kind": wall.kind,
            "confidence": round(wall.confidence, 3),
            "supportingPixels": int(wall.coverage * wall.length),
            "sourcePixels": [list(wall.start), list(wall.end)],
        })

    t = time.perf_counter()
    doors: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []
    uncertain: list[dict[str, Any]] = []
    rejected_openings = 0
    wall_map = {f"wall-{i}": (wall, detected_walls[i - 1]) for i, wall in enumerate(walls, start=1)}

    def opening_geometry(candidate: object) -> dict[str, Any] | None:
        world = wall_map.get(candidate.wall_id)  # type: ignore[attr-defined]
        if not world:
            return None
        output_wall, source_wall = world
        center = _world(candidate.center_px, (cx, cy), mpp)  # type: ignore[attr-defined]
        start_w = _world(candidate.start_px, (cx, cy), mpp)  # type: ignore[attr-defined]
        end_w = _world(candidate.end_px, (cx, cy), mpp)  # type: ignore[attr-defined]
        width = distance(start_w, end_w)
        length = max(distance(output_wall["start"], output_wall["end"]), 1e-6)
        direction = ((output_wall["end"][0] - output_wall["start"][0]) / length,
                     (output_wall["end"][1] - output_wall["start"][1]) / length)
        along = (center[0] - output_wall["start"][0]) * direction[0] + \
                (center[1] - output_wall["start"][1]) * direction[1]
        # Stub-gap candidates are anchored to the end of an existing wall.
        # Keep the mesh placement inside that wall so the renderer can cut the
        # opening and validation sees a wall-associated centre.
        if getattr(candidate, "from_stub", False):
            # A jamb gap can join two perpendicular walls.  The opening's
            # centre must lie on the wall that will be cut, otherwise the
            # renderer and validator see a floating door.
            half = min(width, length) / 2
            along = float(np.clip(along, half, max(half, length - half)))
            center = (output_wall["start"][0] + direction[0] * along,
                      output_wall["start"][1] + direction[1] * along)
        return {
            "center": list(center), "width": width, "wallLength": length,
            "along": along, "confidence": candidate.confidence,  # type: ignore[attr-defined]
            "hinge": candidate.hinge, "swing": candidate.swing,  # type: ignore[attr-defined]
            "evidence": list(candidate.evidence),  # type: ignore[attr-defined]
            "widthPx": candidate.length_px,  # type: ignore[attr-defined]
        }

    for candidate in raw_openings:
        geometry = opening_geometry(candidate)
        if geometry is None:
            rejected_openings += 1
            continue
        if candidate.kind == "door" and 0.60 <= geometry["width"] <= 1.40 and geometry["confidence"] >= 0.45:
            doors.append({
                "id": f"door-{len(doors) + 1}", "wallId": candidate.wall_id,
                "center": geometry["center"], "width": round(geometry["width"], 3), "height": 2.08,
                "hinge": geometry["hinge"], "swing": geometry["swing"],
                "confidence": round(geometry["confidence"], 3),
                "alongWall": round(geometry["along"], 3), "evidence": geometry["evidence"],
                "sourceCandidateId": candidate.id,
            })
        elif candidate.kind == "window" and 0.30 <= geometry["width"] <= 4.5 and geometry["confidence"] >= 0.42:
            windows.append({
                "id": f"window-{len(windows) + 1}", "wallId": candidate.wall_id,
                "center": geometry["center"], "width": round(geometry["width"], 3), "height": 1.3,
                "sillHeight": 0.9, "divisions": max(1, min(3, int(geometry["width"] / 1.2))),
                "confidence": round(geometry["confidence"], 3),
                "alongWall": round(geometry["along"], 3), "evidence": geometry["evidence"],
                "sourceCandidateId": candidate.id,
            })
        else:
            rejected_openings += 1
            uncertain.append({
                "id": candidate.id, "wallId": candidate.wall_id,
                "center": geometry["center"], "widthPx": round(geometry["widthPx"], 1),
                "reason": f"{candidate.kind} (confidence {geometry['confidence']:.2f}, width {geometry['width']:.2f} m)",
            })

    # Replay 2D-editor decisions. Accepted candidates are emitted even when
    # their symbol confidence was below the automatic threshold; rejected ones
    # are removed from the automatic result and shown as unresolved.
    manual_corrections = (corrections or {}).get("openings") or []
    candidate_map = {candidate.id: candidate for candidate in raw_openings}
    for correction in manual_corrections:
        if not isinstance(correction, dict):
            continue
        candidate_id = str(correction.get("id") or "")
        decision = correction.get("decision")
        candidate = candidate_map.get(candidate_id)
        if candidate is None or decision not in ("accept", "reject"):
            continue
        doors = [item for item in doors if item.get("sourceCandidateId") != candidate_id]
        windows = [item for item in windows if item.get("sourceCandidateId") != candidate_id]
        uncertain = [item for item in uncertain if item["id"] != candidate_id]
        geometry = opening_geometry(candidate)
        if geometry is None:
            continue
        rejected_openings = max(0, rejected_openings - 1)
        if decision == "reject":
            rejected_openings += 1
            uncertain.append({
                "id": candidate.id, "wallId": candidate.wall_id,
                "center": geometry["center"], "widthPx": round(geometry["widthPx"], 1),
                "reason": "manually rejected in the 2D editor",
            })
            continue
        requested_kind = correction.get("kind") or candidate.kind
        if requested_kind not in ("door", "window"):
            rejected_openings += 1
            uncertain.append({
                "id": candidate.id, "wallId": candidate.wall_id,
                "center": geometry["center"], "widthPx": round(geometry["widthPx"], 1),
                "reason": "accepted without a door/window classification",
            })
            continue
        width = min(geometry["width"], geometry["wallLength"])
        evidence = geometry["evidence"] + ["manually accepted in 2D editor"]
        if requested_kind == "door" and width >= 0.35:
            doors.append({
                "id": f"door-{len(doors) + 1}", "wallId": candidate.wall_id,
                "center": geometry["center"], "width": round(width, 3), "height": 2.08,
                "hinge": geometry["hinge"], "swing": geometry["swing"],
                "confidence": 1.0, "alongWall": round(geometry["along"], 3),
                "evidence": evidence, "sourceCandidateId": candidate_id,
            })
        elif requested_kind == "window" and width >= 0.25:
            windows.append({
                "id": f"window-{len(windows) + 1}", "wallId": candidate.wall_id,
                "center": geometry["center"], "width": round(width, 3), "height": 1.3,
                "sillHeight": 0.9, "divisions": max(1, min(3, int(width / 1.2))),
                "confidence": 1.0, "alongWall": round(geometry["along"], 3),
                "evidence": evidence, "sourceCandidateId": candidate_id,
            })
        else:
            rejected_openings += 1
            uncertain.append({
                "id": candidate.id, "wallId": candidate.wall_id,
                "center": geometry["center"], "widthPx": round(geometry["widthPx"], 1),
                "reason": "manual opening width is not physically plausible",
            })
    def dedupe_openings(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Drop two detections of the same physical opening on one wall."""
        unique: list[dict[str, Any]] = []
        for item in items:
            duplicate = False
            for existing in unique:
                if item["wallId"] != existing["wallId"]:
                    continue
                if abs(float(item["alongWall"]) - float(existing["alongWall"])) <= 0.18:
                    duplicate = True
                    break
            if not duplicate:
                unique.append(item)
        return unique

    doors = dedupe_openings(doors)
    windows = dedupe_openings(windows)
    for index, opening in enumerate(doors, start=1):
        opening["id"] = f"door-{index}"
    for index, opening in enumerate(windows, start=1):
        opening["id"] = f"window-{index}"
    _stage(metrics, "opening-validation", t, len(doors) + len(windows), rejected_openings,
           detail=f"doors={len(doors)}, windows={len(windows)}, uncertain={len(uncertain)}")

    t = time.perf_counter()
    rooms: list[dict[str, Any]] = []
    for raw in raw_rooms:
        polygon = [_world(p, (cx, cy), mpp) for p in raw["polygonPx"]]
        shape = Polygon(polygon)
        if not shape.is_valid or shape.area <= 0:
            continue
        metrics_room = polygon_metrics(shape)
        ocr_area = None
        for area_m2, centre, text in ocr.areas_m2:
            if distance(centre, raw["centroidPx"]) < 0.04 * math.sqrt(max(1.0, footprint_area_px)):
                ocr_area = f"{text} ({area_m2:.2f} m2)"
                break
        rooms.append({
            "id": raw["id"], "name": raw["name"], "type": raw["type"],
            "polygon": [[round(p[0], 4), round(p[1], 4)] for p in polygon],
            "width": round(metrics_room["width"], 3), "length": round(metrics_room["length"], 3),
            "area": round(metrics_room["area"], 3),
            "centroid": [round(metrics_room["centroid"][0], 4), round(metrics_room["centroid"][1], 4)],
            "wallIds": [], "doorIds": [], "windowIds": [],
            "confidence": round(raw["confidence"], 3), "labelSource": raw["labelSource"],
            "areaSource": ocr_area,
        })
    manual_room_corrections = (corrections or {}).get("rooms") or []
    room_map = {room["id"]: room for room in rooms}
    for correction in manual_room_corrections:
        if not isinstance(correction, dict):
            continue
        room = room_map.get(str(correction.get("roomId") or ""))
        if room is None:
            continue
        name = str(correction.get("name") or "").strip()
        kind = correction.get("type")
        if name:
            room["name"] = name[:80]
            room["labelSource"] = "manual"
        if kind in {"bedroom", "living", "dining", "kitchen", "bathroom", "toilet",
                   "utility", "balcony", "porch", "hallway", "store", "unknown"}:
            room["type"] = kind
            room["labelSource"] = "manual"
    _associate_rooms(rooms, walls, doors, windows, (cx, cy), mpp)
    _stage(metrics, "room-finalisation", t, len(rooms), 0,
           detail=f"labelled={sum(1 for r in rooms if r['labelSource'] == 'ocr')}")

    t = time.perf_counter()
    warnings: list[str] = []
    furniture = place_furniture(rooms, walls, doors, windows, warnings)
    _stage(metrics, "furniture-placement", t, len(furniture), 0,
           detail=f"{len(furniture)} procedurally placed items" + (f"; {warnings[0]}" if warnings else ""))

    wall_thickness_exterior = max([w["thickness"] for w in walls if w["kind"] == "exterior"] or
                                  [walls[0]["thickness"]])
    wall_thickness_interior = float(np.median([w["thickness"] for w in walls if w["kind"] == "interior"] or
                                              [walls[0]["thickness"]]))
    debug_artifacts: list[dict[str, str]] = []
    if debug_dir:
        debug_artifacts = _draw_debug(Path(debug_dir), pre, detected_walls, detected_walls,
                                      raw_rooms, [
                                          {"startPx": c.start_px, "endPx": c.end_px, "kind": c.kind}
                                          for c in raw_openings
                                      ], [], {"footprint": footprint_world})

    model: dict[str, Any] = {
        "schemaVersion": 1,
        "engine": "deterministic-opencv-v1",
        "units": "m",
        "coordinateSystem": "x=east, y=up, z=north",
        "source": {
            "width": int(full.source_size[0]), "height": int(full.source_size[1]),  # type: ignore[attr-defined]
            "workingWidth": int(full.ink.shape[1]), "workingHeight": int(full.ink.shape[0]),  # type: ignore[attr-defined]
            "crop": [int(v) for v in full.crop],  # type: ignore[attr-defined]
            "downscale": float(pre.downscale),  # type: ignore[attr-defined]
        },
        "scale": {
            "metersPerPixel": round(mpp, 8), "source": scale.source,
            "confidence": round(scale.confidence, 3),
            "candidates": scale.candidates,
            "note": scale.note,
        },
        "footprint": [[round(p[0], 4), round(p[1], 4)] for p in footprint_world],
        "wallThickness": {"exterior": round(wall_thickness_exterior, 3),
                          "interior": round(wall_thickness_interior, 3)},
        "walls": walls, "rooms": rooms, "doors": doors, "windows": windows,
        "furniture": furniture,
        "detection": {
            "walls": len(walls), "rooms": len(rooms), "doors": len(doors), "windows": len(windows),
            "furniture": len(furniture), "rejectedWalls": wall_result["rejected"],
            "rejectedDoors": rejected_openings, "rejectedWindows": 0,
            "meanConfidence": round(float(np.mean([
                *[w["confidence"] for w in walls], *[r["confidence"] for r in rooms],
            ])), 3),
        },
        "validation": validate_geometry({
            "units": "m", "scale": {"metersPerPixel": mpp, "source": scale.source},
            "footprint": footprint_world, "walls": walls, "rooms": rooms,
            "doors": doors, "windows": windows, "furniture": furniture,
        }),
        "compliance": assess_compliance({
            "scale": {"source": scale.source}, "rooms": rooms, "doors": doors,
            "windows": windows, "footprint": footprint_world, "wallHeight": wall_height_m,
            "declaredData": dict(getattr(ocr, "declared", {})),
        }),
        "stages": metrics,
        "debugArtifacts": debug_artifacts,
        "uncertainOpenings": uncertain,
    }
    return model
