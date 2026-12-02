"""Room boundary reconstruction from the validated wall network.

Walls are rasterised as solid barriers (door/window interruptions are closed
only for this segmentation pass), the building footprint is flood-filled, and
each connected free region becomes one room polygon.  OCR labels are assigned
by point-in-polygon; unlabelled rooms fall back to conservative heuristics and
are marked 'unknown' rather than being assigned a speculative type.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from shapely.validation import make_valid

from .geometry import (angle_difference, distance, dominant_axes, orthogonalise,
                       point_segment_distance, polygon_metrics, simplify_polygon)
from .ocr_text import match_room_labels


def _room_shape(points: Sequence[Sequence[float]]) -> Polygon | None:
    ring = [(float(p[0]), float(p[1])) for p in points]
    if len(ring) < 3:
        return None
    try:
        shape = Polygon(ring)
        if not shape.is_valid:
            fixed = make_valid(shape)
            shapes = [g for g in getattr(fixed, "geoms", [fixed]) if g.geom_type == "Polygon"]
            shape = max(shapes, key=lambda g: g.area) if shapes else shape
        return shape if not shape.is_empty else None
    except Exception:
        return None


def _merge_labelled_slivers(regions: list[dict[str, Any]], ocr: object,
                            rough_m_per_px: float) -> list[dict[str, Any]]:
    """Absorb unlabelled double-line slivers into their labelled room.

    Thick walls are drawn as two parallel strokes.  Flood filling therefore
    leaves thin strips between the strokes which look like tiny rooms.  A strip
    is absorbed only when it touches a room that has both an OCR label and a
    printed area, and the merged area is closer to that printed area.
    """
    printed_areas = getattr(ocr, "areas_m2", [])
    if not regions or not printed_areas:
        return regions
    shapes: list[Polygon | None] = [_room_shape(r["polygonPx"]) for r in regions]
    found = match_room_labels(getattr(ocr, "room_labels", []), [r["polygonPx"] for r in regions])
    labelled = {index for index, matches in found.items() if matches}
    removed: set[int] = set()
    for index in sorted(labelled, key=lambda i: regions[i]["areaPx"], reverse=True):
        shape = shapes[index]
        if shape is None or index in removed:
            continue
        area_m2 = None
        for value, centre, _ in printed_areas:
            if shape.distance(Point(centre)) <= max(18.0, 0.60 / max(rough_m_per_px, 1e-6) * 0.25):
                area_m2 = float(value)
                break
        if area_m2 is None or area_m2 <= 0:
            continue
        current_m2 = shape.area * rough_m_per_px ** 2
        error = abs(math.log(max(current_m2, 1e-6) / area_m2))
        for other in range(len(regions)):
            candidate = shapes[other]
            if (other in removed or other == index or other in labelled or candidate is None or
                    candidate.area >= 0.60 * shape.area or not shape.buffer(6).intersects(candidate)):
                continue
            if shape.distance(candidate) > max(20.0, 0.9 / max(rough_m_per_px, 1e-6) * 0.25):
                continue
            # Bridge the 3-8 px gap left by the drawn wall thickness, then
            # shrink back so the merged outline follows the room, not the wall.
            merged = shape.buffer(4).union(candidate.buffer(4)).buffer(-4)
            if merged.geom_type != "Polygon":
                polygons = [g for g in getattr(merged, "geoms", []) if g.geom_type == "Polygon"]
                merged = max(polygons, key=lambda g: g.area) if polygons else None
            if merged is None or merged.geom_type != "Polygon":
                continue
            merged_m2 = merged.area * rough_m_per_px ** 2
            merged_error = abs(math.log(max(merged_m2, 1e-6) / area_m2))
            if merged_error + 0.01 < error:
                shape = merged
                shapes[index] = merged
                removed.add(other)
                error = merged_error
    output: list[dict[str, Any]] = []
    for index, region in enumerate(regions):
        if index in removed:
            continue
        shape = shapes[index]
        if shape is None or shape.geom_type != "Polygon":
            continue
        ring = [(float(x), float(y)) for x, y in shape.exterior.coords]
        if len(ring) > 1 and distance(ring[0], ring[-1]) < 1e-6:
            ring = ring[:-1]
        minx, miny, maxx, maxy = shape.bounds
        region["polygonPx"] = ring
        region["areaPx"] = shape.area
        region["centroidPx"] = (shape.centroid.x, shape.centroid.y)
        region["bbox"] = (int(minx), int(miny), int(maxx), int(maxy))
        output.append(region)
    return output


def detect_rooms(pre: object, walls: Sequence[object], ocr: object, rough_m_per_px: float) -> dict:
    ink = pre.ink  # type: ignore[attr-defined]
    footprint = pre.footprint  # type: ignore[attr-defined]
    h, w = ink.shape
    barrier = np.zeros((h, w), dtype=np.uint8)
    for wall in walls:
        thickness = max(2, int(round(float(getattr(wall, "thickness_px", 2.0)) + 2)))
        cv2.line(barrier,
                 (int(round(wall.start[0])), int(round(wall.start[1]))),  # type: ignore[attr-defined]
                 (int(round(wall.end[0])), int(round(wall.end[1]))),  # type: ignore[attr-defined]
                 255, thickness=thickness, lineType=cv2.LINE_8)
    interior = np.zeros((h, w), dtype=np.uint8)
    if footprint is not None and len(footprint) >= 3:
        cv2.fillPoly(interior, [footprint.reshape(-1, 1, 2).astype(np.int32)], 1)
    else:
        interior[:] = 1
    # Close verified door/window interruptions ONLY between wall ends.
    # A global morphological close would merge neighbouring rooms and is never
    # used here.
    proximity_gap = max(8.0, 1.15 / max(rough_m_per_px, 1e-6))
    # Collinear stubs are the two sides of one wall.  Bridging them completes a
    # door or cased opening and cannot create a wall across a corridor, so a
    # wider limit is safe here.  Wide open-plan openings are closed as well:
    # room labels and furniture belong to the zones they name, and the 3D
    # viewer still renders the opening as an open gap between wall ends.
    collinear_gap = max(proximity_gap, 3.20 / max(rough_m_per_px, 1e-6))
    # A door jamb often meets the *side* of a perpendicular wall, so one side of
    # the gap is collinear with the wall and the other is a jamb.  Allow a wider
    # bridge than a plain proximity gap, but stay below a 1.5 m corridor.
    jamb_gap = max(proximity_gap, 1.45 / max(rough_m_per_px, 1e-6))
    # Exterior windows and doors near a corner leave a gap wider than a door
    # between the two wall ends (the short corner stub may not be detected).
    # Sealing gaps whose ends both lie on the outer wall envelope keeps the room
    # from flooding into the exterior strip; the opening is still reconstructed
    # from its own symbol.  Use the wall network's bounding box (the page/frame
    # footprint is much larger than the building).
    envelope_gap = 4.0 / max(rough_m_per_px, 1e-6)
    if walls:
        xs = [float(c) for wall in walls for c in (wall.start[0], wall.end[0])]  # type: ignore[attr-defined]
        ys = [float(c) for wall in walls for c in (wall.start[1], wall.end[1])]  # type: ignore[attr-defined]
        min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    else:
        min_x = max_x = min_y = max_y = 0.0

    def on_envelope(point: tuple[float, float]) -> bool:
        tolerance = 12.0
        return (abs(point[0] - min_x) <= tolerance or abs(point[0] - max_x) <= tolerance or
                abs(point[1] - min_y) <= tolerance or abs(point[1] - max_y) <= tolerance)

    def collinear_endpoints(first: object, second: object, p1: tuple[float, float],
                            p2: tuple[float, float], tolerance: float) -> bool:
        if angle_difference(first.angle, second.angle) > math.radians(5):  # type: ignore[attr-defined]
            return False
        angle = float(first.angle)  # type: ignore[attr-defined]
        ux, uy = math.cos(angle), math.sin(angle)
        for point in (p1, p2):
            vx = point[0] - first.start[0]  # type: ignore[attr-defined]
            vy = point[1] - first.start[1]  # type: ignore[attr-defined]
            if abs(ux * vy - uy * vx) > tolerance:
                return False
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return False
        return abs((dx * ux + dy * uy) / length) >= 0.92

    for i, first in enumerate(walls):
        for second in list(walls)[i + 1:]:
            # A door break can join the end of a vertical partition to the side
            # of a horizontal wall, so the gap is closed for every endpoint
            # pair, not just collinear pairs.  Doors are geometry, not room
            # boundaries: a room must stay enclosed even where a door leads out.
            endpoints = [first.start, first.end]
            other_endpoints = [second.start, second.end]
            pairs = [(endpoints[0], other_endpoints[0]), (endpoints[0], other_endpoints[1]),
                     (endpoints[1], other_endpoints[0]), (endpoints[1], other_endpoints[1])]
            gap, p1, p2 = min((math.hypot(a[0] - b[0], a[1] - b[1]), a, b) for a, b in pairs)
            if gap <= 1.0:
                continue
            line_tolerance = max(6.0, (float(getattr(first, "thickness_px", 2.0)) +
                                       float(getattr(second, "thickness_px", 2.0))) * 0.5)
            allowed = proximity_gap
            if gap > proximity_gap and gap <= collinear_gap and \
                    collinear_endpoints(first, second, p1, p2, line_tolerance):
                allowed = collinear_gap
            if gap > allowed and gap <= jamb_gap:
                gap_angle = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
                for host in (first, second):
                    angle = float(host.angle)  # type: ignore[attr-defined]
                    ux, uy = math.cos(angle), math.sin(angle)
                    if angle_difference(angle, gap_angle) > math.radians(8):
                        continue
                    if all(abs(ux * (point[1] - host.start[1]) -  # type: ignore[attr-defined]
                               uy * (point[0] - host.start[0])) <= line_tolerance  # type: ignore[attr-defined]
                           for point in (p1, p2)):
                        allowed = jamb_gap
                        break
            if gap > allowed and gap <= envelope_gap:
                gap_angle = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
                parallel = (angle_difference(first.angle, gap_angle) <= math.radians(15) or
                            angle_difference(second.angle, gap_angle) <= math.radians(15))
                if parallel and on_envelope((float(p1[0]), float(p1[1]))) and \
                        on_envelope((float(p2[0]), float(p2[1]))):
                    allowed = envelope_gap
            if gap <= allowed:
                thickness = max(2, int(round(float(getattr(first, "thickness_px", 2.0)) + 2)))
                cv2.line(barrier, (int(round(p1[0])), int(round(p1[1]))),
                         (int(round(p2[0])), int(round(p2[1]))), 255, thickness=thickness, lineType=cv2.LINE_8)
    # A partition frequently stops at the *side* of another wall (a door jamb),
    # not at its endpoint.  Endpoint pairing above cannot see that gap, so the
    # two rooms flood together through the doorway.  Close perpendicular
    # endpoint-to-segment junctions as well.
    for first in walls:
        for second in walls:
            if first is second:
                continue
            if angle_difference(first.angle, second.angle) < math.radians(40):  # type: ignore[attr-defined]
                continue
            for endpoint in (first.start, first.end):  # type: ignore[attr-defined]
                offset, t = point_segment_distance(endpoint, second.start, second.end)  # type: ignore[attr-defined]
                if offset <= 1.0 or offset > proximity_gap:
                    continue
                # Only interior projections are T-junctions; values clamped at
                # 0/1 are endpoint pairs already handled above.
                if not (0.05 <= t <= 0.95):
                    continue
                projection = (second.start[0] + t * (second.end[0] - second.start[0]),  # type: ignore[attr-defined]
                              second.start[1] + t * (second.end[1] - second.start[1]))  # type: ignore[attr-defined]
                thickness = max(2, int(round(float(getattr(first, "thickness_px", 2.0)) + 2)))
                cv2.line(barrier, (int(round(endpoint[0])), int(round(endpoint[1]))),
                         (int(round(projection[0])), int(round(projection[1]))),
                         255, thickness=thickness, lineType=cv2.LINE_8)
    barrier_closed = cv2.morphologyEx(barrier, cv2.MORPH_CLOSE,
                                      cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    free = (interior > 0) & (barrier_closed == 0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), 8)
    # The footprint contour is the *outer* edge of the exterior wall, while the
    # wall barrier is drawn on its centre-line.  The strip between them is free
    # space and therefore a connected component, but it is the outside of the
    # building, not a room.  Its contour is the whole footprint, so keeping it
    # produced one giant "room" covering every real room and every wall; that
    # in turn made ``openings._furniture_wall`` reject all openings.  Drop any
    # component that touches the footprint boundary: real rooms are separated
    # from it by at least half a wall thickness plus the barrier margin.
    boundary = np.zeros((h, w), dtype=np.uint8)
    if footprint is not None and len(footprint) >= 3:
        cv2.polylines(boundary, [footprint.reshape(-1, 1, 2).astype(np.int32)],
                      True, 1, 1, cv2.LINE_8)
        boundary = cv2.dilate(boundary, np.ones((3, 3), np.uint8))
    boundary_hits = boundary > 0
    # Keep non-boundary small strips for now: ``_merge_labelled_slivers``
    # decides whether a strip belongs to a labelled room or is wall noise.
    min_area = max(80.0, 0.006 * float(np.count_nonzero(interior)))
    raw_regions: list[dict[str, Any]] = []
    for label in range(1, count):
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, cw, ch, _ = stats[label]
        component = (labels == label).astype(np.uint8)
        if boundary_hits.any() and np.any((component > 0) & boundary_hits):
            # The footprint contour is the outer edge of the exterior wall, so
            # the free strip outside the wall barrier touches the boundary.  It
            # is a thin ring (low fill ratio or a very narrow bbox), not a room.
            # A real room can also graze the boundary by a pixel, so keep
            # compact components even when they touch it.
            thin = min(cw, ch) <= 6
            ring = area / max(1.0, float(cw * ch)) < 0.25
            if thin or ring:
                continue
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        if cw < 8 or ch < 8:
            continue
        epsilon = max(1.2, 0.006 * max(cw, ch))
        ring = simplify_polygon(contour[:, 0, :], epsilon)
        if len(ring) < 3:
            continue
        shape = _room_shape(ring)
        if shape is None or shape.area < min_area * 0.8:
            continue
        metrics = polygon_metrics(shape)
        if metrics["area"] / max(1.0, cw * ch) < 0.22:
            continue
        raw_regions.append({
            "polygonPx": ring, "areaPx": metrics["area"],
            "centroidPx": metrics["centroid"], "metrics": metrics,
            "bbox": (int(x), int(y), int(x + cw), int(y + ch)),
        })
    raw_regions.sort(key=lambda r: r["areaPx"], reverse=True)
    raw_regions = _merge_labelled_slivers(raw_regions, ocr, rough_m_per_px)
    # Unlabelled strips left after absorption are wall-thickness artefacts, not
    # rooms.  A genuinely unlabelled room is still large (>2% of the footprint).
    labelled_now = match_room_labels(getattr(ocr, "room_labels", []),
                                     [r["polygonPx"] for r in raw_regions])
    labelled_regions = {index for index, matches in labelled_now.items() if matches}
    interior_pixels = max(1, float(np.count_nonzero(interior)))
    raw_regions = [r for i, r in enumerate(raw_regions)
                   if i in labelled_regions or r["areaPx"] >= 0.020 * interior_pixels]
    axes_raw: list[tuple[tuple[float, float], tuple[float, float], float]] = []
    for wall in walls:
        axes_raw.append((wall.start, wall.end, float(np.hypot(wall.end[0] - wall.start[0],
                                                              wall.end[1] - wall.start[1]))))  # type: ignore[attr-defined]
    axes = dominant_axes(axes_raw)
    for region in raw_regions:
        region["polygonPx"] = orthogonalise(region["polygonPx"], axes, math.radians(6))
        shape = _room_shape(region["polygonPx"])
        if shape is not None:
            region["areaPx"] = shape.area
            region["centroidPx"] = (shape.centroid.x, shape.centroid.y)
    labels_by_room = match_room_labels(getattr(ocr, "room_labels", []),
                                       [r["polygonPx"] for r in raw_regions])
    rooms: list[dict[str, Any]] = []
    for index, region in enumerate(raw_regions):
        found = labels_by_room.get(index, [])
        room_type = "unknown"
        name = "Unknown Room"
        confidence = 0.35
        label_source = "heuristic"
        if found:
            # Prefer the closest label with a recognised room type.
            room_type, text, distance = min(found, key=lambda item: (item[2], item[0]))
            name = text.strip().title()
            confidence = min(0.95, 0.78 + max(0.0, 1.0 - distance / 30.0) * 0.17)
            label_source = "ocr"
        rooms.append({
            "id": f"room-{index + 1}",
            "name": name,
            "type": room_type,
            "polygonPx": region["polygonPx"],
            "areaPx": region["areaPx"],
            "centroidPx": region["centroidPx"],
            "bbox": region["bbox"],
            "confidence": confidence,
            "labelSource": label_source,
            "wallIds": [],
            "doorIds": [],
            "windowIds": [],
        })
    return {"rooms": rooms, "rejected": count - 1 - len(rooms), "barrier": barrier_closed}
