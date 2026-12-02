"""Door and window candidate detection.

Openings are only accepted when they interrupt a *validated* wall and carry
symbol evidence (swing arc / leaf / double glazing line).  Ambiguous interruptions
are returned as uncertain candidates for the 2D editor rather than generated as
geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from .geometry import angle_difference, distance, normalise, segment_angle, simplify_polygon

Point = tuple[float, float]


@dataclass
class OpeningCandidate:
    id: str
    wall_id: str
    center_px: Point
    length_px: float
    kind: str                       # door | window | uncertain
    confidence: float
    hinge: str = "left"
    swing: str = "in"
    side: float = 1.0
    evidence: list[str] = field(default_factory=list)
    start_px: Point = (0.0, 0.0)
    end_px: Point = (0.0, 0.0)
    from_stub: bool = False


def _wall_profile(ink: np.ndarray, wall: object, band: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (occupancy along the wall's strongest stroke, wall normal).

    A wall centre-line may be derived from one face of a double-line wall or,
    on scans, from an adjacent glazing line.  Sampling every offset and keeping
    the best-supported stroke prevents a short glazing line from filling a
    window gap, while still reporting a real interruption as missing ink.
    """
    binary = (ink > 0).astype(np.uint8)
    h, w = binary.shape
    start, end = wall.start, wall.end  # type: ignore[attr-defined]
    length = distance(start, end)
    direction = normalise((end[0] - start[0], end[1] - start[1]))
    normal = (-direction[1], direction[0])
    count = max(12, int(length / 2))
    offsets = np.linspace(-band, band, max(5, int(2 * band) + 1))
    profiles = np.zeros((len(offsets), count), dtype=bool)
    for oi, offset in enumerate(offsets):
        for i in range(count):
            t = (i + 0.5) / count
            cx = start[0] * (1 - t) + end[0] * t + normal[0] * offset
            cy = start[1] * (1 - t) + end[1] * t + normal[1] * offset
            x, y = int(round(cx)), int(round(cy))
            if 0 <= y < h and 0 <= x < w:
                profiles[oi, i] = binary[max(0, y - 1):y + 2,
                                         max(0, x - 1):x + 2].any()
    best = int(np.argmax(profiles.mean(axis=1)))
    return profiles[best], normal, float(offsets[best])


def _or_profile(ink: np.ndarray, wall: object, band: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Original any-offset profile: an interruption counts only if every nearby
    offset is empty.  Kept alongside the best-stroke profile because scanned
    walls with several parallel faces can hide gaps from a single offset."""
    binary = (ink > 0).astype(np.uint8)
    h, w = binary.shape
    start, end = wall.start, wall.end  # type: ignore[attr-defined]
    length = distance(start, end)
    direction = normalise((end[0] - start[0], end[1] - start[1]))
    normal = (-direction[1], direction[0])
    count = max(12, int(length / 2))
    occupancy = np.zeros(count, dtype=bool)
    for i in range(count):
        t = (i + 0.5) / count
        cx = start[0] * (1 - t) + end[0] * t
        cy = start[1] * (1 - t) + end[1] * t
        for offset in np.linspace(-band, band, max(3, int(2 * band))):
            x = int(round(cx + normal[0] * offset))
            y = int(round(cy + normal[1] * offset))
            if 0 <= y < h and 0 <= x < w and binary[y, x]:
                occupancy[i] = True
                break
    return occupancy, normal, 0.0


def _gap_runs(occupancy: np.ndarray, min_run: int, max_run: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    i = 0
    while i < len(occupancy):
        if occupancy[i]:
            i += 1
            continue
        j = i
        while j < len(occupancy) and not occupancy[j]:
            j += 1
        if min_run <= j - i <= max_run:
            runs.append((i, j))
        i = j
    return runs


def _swing_evidence(ink: np.ndarray, hinge: Point, other: Point, normal: Point, radius: float,
                    probe_shifts: Sequence[float] = (-8.0, -4.0, 0.0, 4.0, 8.0)) -> tuple[float, str]:
    """Check for a quarter-circle door swing arc and return (score, side)."""
    h, w = ink.shape
    binary = (ink > 0).astype(np.uint8)
    direction = normalise((other[0] - hinge[0], other[1] - hinge[1]))
    if direction == (0.0, 0.0):
        return 0.0, "in"
    best = (0.0, "in")
    for side_sign in (1.0, -1.0):
        inward = (normal[0] * side_sign, normal[1] * side_sign)
        hits = 0
        total = 0
        # The measured gap endpoint can sit a few pixels inside the true hinge
        # after anti-aliasing, so probe a small band along the wall as well as
        # several plausible arc radii.  The wider probe is reserved for gaps
        # between separate wall stubs where the detected endpoint may be much
        # farther from the drawn symbol.
        for shift in probe_shifts:
            hx = hinge[0] + direction[0] * shift
            hy = hinge[1] + direction[1] * shift
            for radius_factor in (0.72, 0.88, 1.0, 1.10, 1.22, 1.35):
                r = radius * radius_factor
                for angle in np.linspace(math.radians(8), math.radians(82), 18):
                    px = hx + direction[0] * r * math.cos(angle) + inward[0] * r * math.sin(angle)
                    py = hy + direction[1] * r * math.cos(angle) + inward[1] * r * math.sin(angle)
                    x, y = int(round(px)), int(round(py))
                    if not (0 <= x < w and 0 <= y < h):
                        continue
                    total += 1
                    patch = binary[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
                    if patch.any():
                        hits += 1
        score = hits / total if total else 0.0
        if score > best[0]:
            best = (score, "in" if side_sign > 0 else "out")
    return best


def _leaf_evidence(ink: np.ndarray, hinge: Point, other: Point, normal: Point, radius: float) -> tuple[float, str]:
    """Look for a door leaf drawn perpendicular to a wall at a gap endpoint."""
    binary = (ink > 0).astype(np.uint8)
    h, w = binary.shape
    direction = normalise((other[0] - hinge[0], other[1] - hinge[1]))
    if direction == (0.0, 0.0):
        return 0.0, "in"
    best = (0.0, "in")
    along_range = min(48.0, max(16.0, radius * 0.45))
    for side_sign in (1.0, -1.0):
        inward = (normal[0] * side_sign, normal[1] * side_sign)
        for along in np.linspace(-along_range, along_range, 13):
            for across in np.linspace(-8.0, 8.0, 5):
                hx = hinge[0] + direction[0] * along + normal[0] * across
                hy = hinge[1] + direction[1] * along + normal[1] * across
                hits = 0
                total = 0
                for t in np.linspace(0.25 * radius, 1.05 * radius, 12):
                    x = int(round(hx + inward[0] * t))
                    y = int(round(hy + inward[1] * t))
                    if not (0 <= x < w and 0 <= y < h):
                        continue
                    total += 1
                    if binary[max(0, y - 1):y + 2, max(0, x - 1):x + 2].any():
                        hits += 1
                if total and hits / total > best[0]:
                    best = (hits / total, "in" if side_sign > 0 else "out")
    return best


def _continuation_evidence(ink: np.ndarray, hinge: Point, other: Point, normal: Point,
                           radius: float, side: str) -> float:
    """Check whether a leaf-like stroke continues past the opening.

    A real door leaf stops at the swing radius; a perpendicular wall crossing
    the gap continues and must not be mistaken for a door symbol.
    """
    binary = (ink > 0).astype(np.uint8)
    h, w = binary.shape
    direction = normalise((other[0] - hinge[0], other[1] - hinge[1]))
    if direction == (0.0, 0.0):
        return 0.0
    inward = (normal[0] if side == "in" else -normal[0],
              normal[1] if side == "in" else -normal[1])
    best = 0.0
    along_range = min(48.0, max(16.0, radius * 0.45))
    for along in np.linspace(-along_range, along_range, 13):
        for across in np.linspace(-8.0, 8.0, 5):
            hx = hinge[0] + direction[0] * along + normal[0] * across
            hy = hinge[1] + direction[1] * along + normal[1] * across
            hits = 0
            total = 0
            for t in np.linspace(1.18 * radius, 1.65 * radius, 8):
                x = int(round(hx + inward[0] * t))
                y = int(round(hy + inward[1] * t))
                if not (0 <= x < w and 0 <= y < h):
                    continue
                total += 1
                if binary[max(0, y - 1):y + 2, max(0, x - 1):x + 2].any():
                    hits += 1
            if total:
                best = max(best, hits / total)
    return best


def _glazing_evidence(ink: np.ndarray, start: Point, end: Point, normal: Point,
                      thickness: float, both_sides: bool = False) -> float:
    """Two parallel strokes with a clean centre are characteristic of a window."""
    binary = (ink > 0).astype(np.uint8)
    h, w = binary.shape
    length = distance(start, end)
    if length < 4:
        return 0.0
    direction = normalise((end[0] - start[0], end[1] - start[1]))
    offsets = [thickness * 0.6, thickness * 1.1]
    if both_sides:
        offsets.extend([-thickness * 0.6, -thickness * 1.1])
    scores = []
    for offset in offsets:
        hits = 0
        total = 0
        for i in range(12):
            t = (i + 0.5) / 12
            cx = start[0] * (1 - t) + end[0] * t + normal[0] * offset
            cy = start[1] * (1 - t) + end[1] * t + normal[1] * offset
            x, y = int(round(cx)), int(round(cy))
            if 0 <= y < h and 0 <= x < w:
                total += 1
                patch = binary[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
                if patch.any():
                    hits += 1
        scores.append(hits / total if total else 0.0)
    centre_hits = 0
    for i in range(12):
        t = (i + 0.5) / 12
        cx = start[0] * (1 - t) + end[0] * t
        cy = start[1] * (1 - t) + end[1] * t
        x, y = int(round(cx)), int(round(cy))
        if 0 <= y < h and 0 <= x < w and binary[y, x]:
            centre_hits += 1
    return float(max(scores) * (1.0 - centre_hits / 12.0))


def _isolated_glazing(ink: np.ndarray, start: Point, end: Point, normal: Point,
                      thickness: float) -> bool:
    """True when a glazing stroke spans the gap but stops at both ends.

    Double-line exterior walls also produce parallel strokes.  Requiring the
    strokes to terminate at the wall stubs prevents those continuous faces from
    being reported as windows.
    """
    binary = (ink > 0).astype(np.uint8)
    h, w = binary.shape
    length = distance(start, end)
    if length < 4:
        return False
    offsets = [thickness * 0.6, thickness * 1.1,
               -thickness * 0.6, -thickness * 1.1]

    def occupancy(offset: float, lo: float, hi: float) -> float:
        hits = 0
        total = 0
        for i in range(12):
            t = lo + (hi - lo) * (i + 0.5) / 12
            x = int(round(start[0] + (end[0] - start[0]) * t + normal[0] * offset))
            y = int(round(start[1] + (end[1] - start[1]) * t + normal[1] * offset))
            if not (0 <= y < h and 0 <= x < w):
                continue
            total += 1
            if binary[max(0, y - 1):y + 2, max(0, x - 1):x + 2].any():
                hits += 1
        return hits / total if total else 0.0

    for offset in offsets:
        if (occupancy(offset, 0.05, 0.95) >= 0.70 and
                occupancy(offset, -0.35, -0.03) <= 0.35 and
                occupancy(offset, 1.03, 1.35) <= 0.35):
            return True
    return False


def _furniture_wall(wall: object, room_polygons: Sequence[Sequence[float]],
                    rough_m_per_px: float) -> bool:
    """True when a line lies deep inside a room instead of on its boundary."""
    if not room_polygons:
        return False
    midpoint = ((wall.start[0] + wall.end[0]) / 2,  # type: ignore[attr-defined]
                (wall.start[1] + wall.end[1]) / 2)  # type: ignore[attr-defined]
    depth_limit = max(6.0, 0.35 / max(rough_m_per_px, 1e-6))
    for polygon in room_polygons:
        if len(polygon) < 3:
            continue
        contour = np.asarray([(float(p[0]), float(p[1])) for p in polygon],
                             dtype=np.float32).reshape(-1, 1, 2)
        signed = cv2.pointPolygonTest(contour, (float(midpoint[0]), float(midpoint[1])), True)
        if signed > depth_limit:
            return True
    return False


def _stub_gap_candidates(ink: np.ndarray, walls: Sequence[object], min_len: float,
                         max_len: float) -> list[OpeningCandidate]:
    """Find symbol-backed gaps between two collinear wall stubs.

    Clean vector drawings often split a wall at a door/window rather than
    leaving a gap inside one Hough line.  Those stubs cannot produce a profile
    interruption on a single wall, so pair them here.  A pair is only accepted
    when it carries an actual door leaf (which stops at the swing radius) or a
    double glazing line; arbitrary structural gaps are left uncertain instead.
    """
    found: list[OpeningCandidate] = []
    for i in range(len(walls)):
        for j in range(i + 1, len(walls)):
            a, b = walls[i], walls[j]
            if angle_difference(a.angle, b.angle) > math.radians(4):  # type: ignore[attr-defined]
                continue
            direction = normalise((a.end[0] - a.start[0], a.end[1] - a.start[1]))  # type: ignore[attr-defined]
            if direction == (0.0, 0.0):
                continue
            normal = (-direction[1], direction[0])
            line_tol = max(4.0, (a.thickness_px + b.thickness_px) * 0.35)  # type: ignore[attr-defined]
            offsets = [(b.start[0] - a.start[0]) * normal[0] + (b.start[1] - a.start[1]) * normal[1],  # type: ignore[attr-defined]
                       (b.end[0] - a.start[0]) * normal[0] + (b.end[1] - a.start[1]) * normal[1]]  # type: ignore[attr-defined]
            if max(abs(value) for value in offsets) > line_tol:
                continue
            a_length = float(a.length)  # type: ignore[attr-defined]
            b_start_t = ((b.start[0] - a.start[0]) * direction[0] +  # type: ignore[attr-defined]
                         (b.start[1] - a.start[1]) * direction[1])  # type: ignore[attr-defined]
            b_end_t = ((b.end[0] - a.start[0]) * direction[0] +  # type: ignore[attr-defined]
                       (b.end[1] - a.start[1]) * direction[1])  # type: ignore[attr-defined]
            b_lo_t, b_hi_t = sorted((b_start_t, b_end_t))
            b_lo = b.start if b_start_t <= b_end_t else b.end  # type: ignore[attr-defined]
            b_hi = b.end if b_start_t <= b_end_t else b.start  # type: ignore[attr-defined]
            if b_lo_t >= a_length - 6.0:
                gap_start, gap_end = a.end, b_lo  # type: ignore[attr-defined]
                projected_gap = b_lo_t - a_length
            elif b_hi_t <= 6.0:
                gap_start, gap_end = a.start, b_hi  # type: ignore[attr-defined]
                projected_gap = -b_hi_t
            else:
                continue
            if projected_gap < -6.0:
                continue
            gap_px = distance(gap_start, gap_end)
            if gap_px < min_len or gap_px > max_len:
                continue
            gap_direction = normalise((gap_end[0] - gap_start[0], gap_end[1] - gap_start[1]))
            if gap_direction == (0.0, 0.0):
                continue
            gap_normal = (-gap_direction[1], gap_direction[0])
            band = max(4.0, max(a.thickness_px, b.thickness_px) / 2 + 8.0)  # type: ignore[attr-defined]
            swing_left, side_left = _swing_evidence(ink, gap_start, gap_end, gap_normal, gap_px)
            swing_right, side_right = _swing_evidence(ink, gap_end, gap_start, gap_normal, gap_px)
            swing_score = max(swing_left, swing_right)
            leaf_left, leaf_side_left = _leaf_evidence(ink, gap_start, gap_end, gap_normal, gap_px)
            leaf_right, leaf_side_right = _leaf_evidence(ink, gap_end, gap_start, gap_normal, gap_px)

            continuation_left = _continuation_evidence(ink, gap_start, gap_end,
                                                       gap_normal, gap_px, leaf_side_left)
            continuation_right = _continuation_evidence(ink, gap_end, gap_start,
                                                        gap_normal, gap_px, leaf_side_right)
            leaf = max(leaf_left, leaf_right)
            continuation = min(continuation_left, continuation_right)
            glazing = _glazing_evidence(ink, gap_start, gap_end, gap_normal, band, both_sides=True)
            isolated_glazing = _isolated_glazing(ink, gap_start, gap_end, gap_normal, band)
            if leaf >= 0.75 and continuation <= 0.15 and swing_score >= 0.12:
                if leaf_left >= leaf_right:
                    kind, hinge, swing = "door", "left", leaf_side_left
                else:
                    kind, hinge, swing = "door", "right", leaf_side_right
                confidence = min(0.9, 0.55 + leaf * 0.25 + swing_score * 0.15)
                evidence = [f"leaf-stopping-at-gap:{leaf:.2f}", f"swing-arc:{swing_score:.2f}"]
            elif glazing >= 0.65 and isolated_glazing:
                kind, hinge, swing = "window", "left", "in"
                confidence = min(0.9, 0.55 + glazing * 0.3)
                evidence = [f"parallel-glazing:{glazing:.2f}", "glazing-stops-at-wall-stubs"]
            else:
                continue
            anchor = a if a.length >= b.length else b  # type: ignore[attr-defined]
            anchor_point = gap_start if anchor is a else gap_end
            found.append(OpeningCandidate(
                id="", wall_id=anchor.id, center_px=anchor_point,  # type: ignore[attr-defined]
                length_px=gap_px, kind=kind, confidence=confidence,
                hinge=hinge, swing=swing, side=1.0 if swing == "in" else -1.0,
                evidence=evidence, start_px=gap_start, end_px=gap_end, from_stub=True,
            ))
    return found


def _segment_hits_wall(first: Point, second: Point, walls: Sequence[object],
                       ignore: set[int], tolerance: float) -> bool:
    """True when the gap segment crosses a wall other than its two endpoints.

    A pair of free endpoints on opposite sides of a wall fragment is not a
    single opening; the fragment lies between them.
    """
    for index, wall in enumerate(walls):
        if index in ignore:
            continue
        # A thin stroke lying along the gap is window glazing (or a mullion),
        # not a wall crossing the opening.  Only crossing walls invalidate the
        # endpoint pair; otherwise a glazing line detected as a short wall hides
        # the window it belongs to.
        gap_angle = math.atan2(second[1] - first[1], second[0] - first[0])
        if angle_difference(wall.angle, gap_angle) <= math.radians(20):
            continue
        a = wall.start  # type: ignore[attr-defined]
        b = wall.end  # type: ignore[attr-defined]
        for t in np.linspace(0.06, 0.94, 12):
            px = first[0] + (second[0] - first[0]) * t
            py = first[1] + (second[1] - first[1]) * t
            # Perpendicular distance to the wall segment.
            ax, ay = float(a[0]), float(a[1])
            bx, by = float(b[0]), float(b[1])
            dx, dy = bx - ax, by - ay
            length_sq = dx * dx + dy * dy
            if length_sq < 1e-9:
                perpendicular = math.hypot(px - ax, py - ay)
            else:
                u = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_sq))
                perpendicular = math.hypot(px - (ax + u * dx), py - (ay + u * dy))
            if perpendicular <= tolerance:
                return True
    return False


def _endpoint_gap_candidates(ink: np.ndarray, walls: Sequence[object], min_len: float,
                             max_len: float) -> list[OpeningCandidate]:
    """Find door/window openings between free wall endpoints.

    On vector plans a door is usually cut at the *end* of a wall and the
    opposite jamb is an endpoint of a perpendicular wall, so collinear-stub
    pairing alone misses most doors.  Any two free endpoints separated by a
    plausible opening width are checked for leaf/swing or glazing evidence.
    """
    endpoints: list[tuple[int, int, Point, float, float]] = []
    for index, wall in enumerate(walls):
        for end_index, point in enumerate((wall.start, wall.end)):  # type: ignore[attr-defined]
            # Connected endpoints (corners/T-junctions) are not openings.
            near_other = False
            for other_index, other in enumerate(walls):
                if other_index == index:
                    continue
                tol = max(6.0, (float(getattr(wall, "thickness_px", 2.0)) +
                                float(getattr(other, "thickness_px", 2.0))) * 0.45)
                ax, ay = float(other.start[0]), float(other.start[1])  # type: ignore[attr-defined]
                bx, by = float(other.end[0]), float(other.end[1])  # type: ignore[attr-defined]
                dx, dy = bx - ax, by - ay
                length_sq = dx * dx + dy * dy
                u = 0.0 if length_sq < 1e-9 else max(
                    0.0, min(1.0, ((point[0] - ax) * dx + (point[1] - ay) * dy) / length_sq))
                if math.hypot(point[0] - (ax + u * dx), point[1] - (ay + u * dy)) <= tol:
                    near_other = True
                    break
            if not near_other:
                endpoints.append((index, end_index, (float(point[0]), float(point[1])),
                                  float(wall.angle), float(getattr(wall, "thickness_px", 2.0))))  # type: ignore[attr-defined]

    found: list[OpeningCandidate] = []
    for a in range(len(endpoints)):
        for b in range(a + 1, len(endpoints)):
            first_wall, _, p1, _, t1 = endpoints[a]
            second_wall, _, p2, _, t2 = endpoints[b]
            if first_wall == second_wall:
                continue
            gap_px = distance(p1, p2)
            if gap_px < min_len or gap_px > max_len:
                continue
            if _segment_hits_wall(p1, p2, walls, {first_wall, second_wall},
                                  max(4.0, (t1 + t2) * 0.35)):
                continue
            gap_direction = normalise((p2[0] - p1[0], p2[1] - p1[1]))
            if gap_direction == (0.0, 0.0):
                continue
            gap_normal = (-gap_direction[1], gap_direction[0])
            band = max(4.0, max(t1, t2) / 2 + 8.0)
            swing_left, side_left = _swing_evidence(ink, p1, p2, gap_normal, gap_px)
            swing_right, side_right = _swing_evidence(ink, p2, p1, gap_normal, gap_px)
            swing_score = max(swing_left, swing_right)
            leaf_left, leaf_side_left = _leaf_evidence(ink, p1, p2, gap_normal, gap_px)
            leaf_right, leaf_side_right = _leaf_evidence(ink, p2, p1, gap_normal, gap_px)
            continuation_left = _continuation_evidence(ink, p1, p2, gap_normal, gap_px, leaf_side_left)
            continuation_right = _continuation_evidence(ink, p2, p1, gap_normal, gap_px, leaf_side_right)
            leaf = max(leaf_left, leaf_right)
            continuation = min(continuation_left, continuation_right)
            glazing = _glazing_evidence(ink, p1, p2, gap_normal, band, both_sides=True)
            isolated_glazing = _isolated_glazing(ink, p1, p2, gap_normal, band)

            kind = ""
            confidence = 0.0
            evidence: list[str] = []
            hinge, swing = "left", "in"
            if ((leaf >= 0.50 and swing_score >= 0.06 and continuation <= 0.55) or
                    (swing_score >= 0.45 and leaf >= 0.25 and continuation <= 0.55)):
                kind = "door"
                if leaf_left >= leaf_right:
                    hinge, swing = "left", leaf_side_left
                else:
                    hinge, swing = "right", leaf_side_right
                confidence = min(0.92, 0.50 + leaf * 0.25 + swing_score * 0.20)
                evidence = [f"leaf-stopping-at-gap:{leaf:.2f}", f"swing-arc:{swing_score:.2f}"]
            elif glazing >= 0.50 and isolated_glazing:
                kind = "window"
                confidence = min(0.88, 0.52 + glazing * 0.30)
                evidence = [f"parallel-glazing:{glazing:.2f}", "glazing-stops-at-wall-stubs"]
            elif leaf >= 0.32 or swing_score >= 0.12 or glazing >= 0.40:
                # Keep weak symbol evidence visible in the 2D correction editor.
                kind = "uncertain"
                confidence = min(0.45, 0.22 + max(leaf * 0.2, swing_score * 0.25, glazing * 0.2))
                evidence = [f"weak-leaf:{leaf:.2f}", f"weak-swing:{swing_score:.2f}"]
            else:
                continue

            # Anchor the opening to a wall parallel with the gap, so the
            # renderer cuts the wall that actually contains the door/window.
            # Diagonal jamb pairs across a room are not openings: a real
            # opening lies along the wall it interrupts.
            candidates = []
            for wall_index in (first_wall, second_wall):
                wall = walls[wall_index]
                wall_direction = (math.cos(float(wall.angle)), math.sin(float(wall.angle)))  # type: ignore[attr-defined]
                alignment = abs(gap_direction[0] * wall_direction[0] +
                                gap_direction[1] * wall_direction[1])
                candidates.append((alignment, float(wall.length), wall_index))  # type: ignore[attr-defined]
            best_alignment = max(value[0] for value in candidates)
            if best_alignment < 0.82:
                continue
            eligible = [value for value in candidates if value[0] >= best_alignment - 0.08]
            _, _, anchor_index = max(eligible, key=lambda value: value[1])
            anchor = walls[anchor_index]
            found.append(OpeningCandidate(
                id="", wall_id=anchor.id, center_px=((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2),  # type: ignore[attr-defined]
                length_px=gap_px, kind=kind, confidence=confidence,
                hinge=hinge, swing=swing, side=1.0 if swing == "in" else -1.0,
                evidence=evidence, start_px=p1, end_px=p2, from_stub=True,
            ))
    return found


def detect_opening_candidates(
    ink: np.ndarray, walls: Sequence[object], rough_m_per_px: float,
    room_polygons: Sequence[Sequence[float]] | None = None,
    wall_mask: np.ndarray | None = None,
) -> dict:
    """Find interruptions on validated walls; classify them with symbol evidence."""
    candidates: list[OpeningCandidate] = []
    rejected = 0
    min_len = max(5.0, 0.55 / max(rough_m_per_px, 1e-6))
    max_len = max(12.0, 2.0 / max(rough_m_per_px, 1e-6))
    for wall in walls:
        wall_id = wall.id  # type: ignore[attr-defined]
        if _furniture_wall(wall, room_polygons or [], rough_m_per_px):
            rejected += 1
            continue
        thickness = float(getattr(wall, "thickness_px", 2.0))
        # Two complementary profiles: the best-supported stroke sees through a
        # nearby glazing line, while the any-offset profile handles scanned
        # walls with several parallel faces.  Unioning their gaps preserves the
        # behaviour on real drawings without hiding synthetic window symbols.
        wide_band = max(4.0, thickness / 2 + 8.0)
        narrow_band = max(2.0, thickness / 2 + 2.0)
        profiles = [
            _wall_profile(ink, wall, wide_band),
            _or_profile(ink, wall, narrow_band),
        ]
        length = distance(wall.start, wall.end)  # type: ignore[attr-defined]
        for occupancy, normal, wall_offset in profiles:
            # Sample glazing at the wide band regardless of which profile found
            # the gap: thin 4 px walls make narrow_band ~4 px, while the window
            # symbol sits ~7 px off the centre-line, so the glazing would be
            # missed and the window downgraded to uncertain.
            evidence_band = wide_band
            sample_count = len(occupancy)
            for lo, hi in _gap_runs(occupancy, max(2, int(min_len / length * sample_count)),
                                    max(3, int(max_len / length * sample_count))):
                t0, t1 = lo / sample_count, hi / sample_count
                # Openings sometimes sit right next to a corner.  The occupancy
                # profile already proves this is a real wall interruption, so
                # only reject gaps that consume the entire wall.
                if t1 - t0 >= 0.98:
                    rejected += 1
                    continue
                gap_px = (t1 - t0) * length
                # Move the gap endpoints onto the structural stroke found by
                # the profile search; the wall centre-line itself may be a
                # glazing line on clean vector-like drawings.
                start = (
                    wall.start[0] + (wall.end[0] - wall.start[0]) * t0 + normal[0] * wall_offset,  # type: ignore[attr-defined]
                    wall.start[1] + (wall.end[1] - wall.start[1]) * t0 + normal[1] * wall_offset,  # type: ignore[attr-defined]
                )
                end = (
                    wall.start[0] + (wall.end[0] - wall.start[0]) * t1 + normal[0] * wall_offset,  # type: ignore[attr-defined]
                    wall.start[1] + (wall.end[1] - wall.start[1]) * t1 + normal[1] * wall_offset,  # type: ignore[attr-defined]
                )
                center = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
                swing_left, side_left = _swing_evidence(ink, start, end, normal, gap_px)
                swing_right, side_right = _swing_evidence(ink, end, start, normal, gap_px)
                swing_score = max(swing_left, swing_right)
                leaf_left, leaf_side_left = _leaf_evidence(ink, start, end, normal, gap_px)
                leaf_right, leaf_side_right = _leaf_evidence(ink, end, start, normal, gap_px)
                leaf_score = max(leaf_left, leaf_right)
                continuation_left = _continuation_evidence(ink, start, end, normal,
                                                           gap_px, leaf_side_left)
                continuation_right = _continuation_evidence(ink, end, start, normal,
                                                            gap_px, leaf_side_right)
                continuation_score = min(continuation_left, continuation_right)
                hinge = "left" if (leaf_left, swing_left) >= (leaf_right, swing_right) else "right"
                swing = leaf_side_left if hinge == "left" else leaf_side_right
                side = 1.0 if swing == "in" else -1.0
                glazing = _glazing_evidence(ink, start, end, normal, evidence_band,
                                            both_sides=True)
                evidence: list[str] = []
                kind = "uncertain"
                confidence = 0.25
                # Strong swing arcs mean doors.  A full door leaf that stops at
                # the opening (and does not continue as a crossing wall) is the
                # other reliable door signal; on solid-poche plans the arc is
                # often drawn faintly, so leaf-first classification is needed.
                # Strong parallel strokes with only a weak arc mean windows.
                if (leaf_score >= 0.75 and swing_score >= 0.08 and
                        continuation_score <= 0.55):
                    kind = "door"
                    confidence = min(0.92, 0.52 + leaf_score * 0.25 + swing_score * 0.15)
                    evidence.append(f"leaf-stopping-at-gap:{leaf_score:.2f}")
                    evidence.append(f"swing-arc:{swing_score:.2f}")
                elif swing_score >= 0.45:
                    kind = "door"
                    confidence = min(0.95, 0.55 + swing_score * 0.4)
                    evidence.append(f"swing-arc:{swing_score:.2f}")
                elif glazing >= 0.60 and 0.28 <= gap_px * rough_m_per_px <= 3.6:
                    kind = "window"
                    confidence = min(0.9, 0.5 + glazing * 0.4)
                    evidence.append(f"parallel-glazing:{glazing:.2f}")
                elif swing_score >= 0.30:
                    kind = "door"
                    confidence = min(0.85, 0.50 + swing_score * 0.4)
                    evidence.append(f"weak-swing-arc:{swing_score:.2f}")
                else:
                    evidence.append("unclassified-wall-interruption")
                candidates.append(OpeningCandidate(
                    id=f"op-{len(candidates) + 1}", wall_id=wall_id, center_px=center,
                    length_px=gap_px, kind=kind, confidence=confidence,
                    hinge=hinge, swing=swing, side=side, evidence=evidence,
                    start_px=start, end_px=end,
                ))
    # Clean vector plans split walls at openings instead of leaving an
    # interruption inside a single detected line.  Add symbol-backed stub gaps
    # after the per-wall candidates so the existing candidate IDs stay stable.
    for stub in _stub_gap_candidates(ink, walls, min_len, max_len):
        stub.id = f"op-{len(candidates) + 1}"
        candidates.append(stub)
    # Vector plans usually terminate a wall at each door jamb, so the jamb
    # endpoints (not collinear stubs) are the real opening evidence.
    endpoint_min = max(5.0, 0.35 / max(rough_m_per_px, 1e-6))
    endpoint_max = max(12.0, 2.40 / max(rough_m_per_px, 1e-6))
    for endpoint in _endpoint_gap_candidates(ink, walls, endpoint_min, endpoint_max):
        endpoint.id = f"op-{len(candidates) + 1}"
        candidates.append(endpoint)
    # A real opening sits on a room boundary.  Gaps between furniture outlines
    # (beds, sofas, counters) are deep inside a room and produce convincing but
    # false leaf/swing evidence; reject those.
    if room_polygons:
        depth_limit = max(6.0, 0.35 / max(rough_m_per_px, 1e-6))
        kept_candidates: list[OpeningCandidate] = []
        for candidate in candidates:
            inside = False
            for polygon in room_polygons:
                if len(polygon) < 3:
                    continue
                contour = np.asarray([(float(p[0]), float(p[1])) for p in polygon],
                                     dtype=np.float32).reshape(-1, 1, 2)
                if cv2.pointPolygonTest(contour, candidate.center_px, True) > depth_limit:
                    inside = True
                    break
            if inside:
                rejected += 1
            else:
                kept_candidates.append(candidate)
        candidates = kept_candidates
    # Remove duplicate detections of the same physical opening.  Doors found
    # from adjacent wall fragments can overlap without sharing a wall id.
    candidates.sort(key=lambda c: c.confidence, reverse=True)
    unique: list[OpeningCandidate] = []
    for candidate in candidates:
        duplicate = False
        for existing in unique:
            if distance(existing.center_px, candidate.center_px) < max(
                    10.0, 0.42 * max(candidate.length_px, existing.length_px)):
                duplicate = True
                break
        if duplicate:
            rejected += 1
            continue
        unique.append(candidate)
    # Restore stable reading order for the 2D editor.
    unique.sort(key=lambda c: (c.center_px[1], c.center_px[0]))
    for index, candidate in enumerate(unique, start=1):
        candidate.id = f"op-{index}"
    return {"candidates": unique, "rejected": rejected}
