"""Wall reconstruction: detect, filter, merge, snap and connect wall centre-lines.

Only segments with architectural evidence survive: long axis-consistent strokes
with ink coverage along their whole length and graph connectivity to another
wall or to the building boundary.  Furniture outlines, text remnants, dimension
arrows and texture hatching fail one of those tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import cv2
import numpy as np

from .geometry import (
    angle_difference,
    cluster_values,
    distance,
    dominant_axes,
    hough_segments,
    line_coverage,
    line_intersection,
    merge_intervals,
    normalise,
    point_segment_distance,
    segment_angle,
)

Point = tuple[float, float]


@dataclass
class WallSegment:
    start: Point
    end: Point
    angle: float
    thickness_px: float
    coverage: float
    support: float
    kind: str = "interior"
    confidence: float = 0.0
    source: str = ""
    id: str = ""

    @property
    def length(self) -> float:
        return distance(self.start, self.end)


def _raw_segments(ink: np.ndarray, seed: np.ndarray) -> list[tuple[Point, Point, float, str]]:
    binary = (ink > 0).astype(np.uint8)
    result: list[tuple[Point, Point, float, str]] = []
    # Line Segment Detector is more precise on scanned drawings than Hough alone.
    try:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        detected = lsd.detect((binary * 255))[0]
        if detected is not None:
            for x1, y1, x2, y2 in hough_segments(detected):
                result.append(((x1, y1), (x2, y2), math.hypot(x2 - x1, y2 - y1), "lsd"))
    except Exception:
        pass
    lines = cv2.HoughLinesP(binary, 1, np.pi / 720,
                            threshold=max(10, int(0.010 * min(binary.shape))),
                            minLineLength=max(12, int(0.018 * max(binary.shape))),
                            maxLineGap=10)
    if lines is not None:
        for x1, y1, x2, y2 in hough_segments(lines):
            result.append(((float(x1), float(y1)), (float(x2), float(y2)),
                           float(math.hypot(x2 - x1, y2 - y1)), "hough"))
    # Thin strokes sometimes only survive in the long-stroke seed mask.
    seed_lines = cv2.HoughLinesP((seed > 0).astype(np.uint8), 1, np.pi / 720,
                                 threshold=max(10, int(0.012 * min(binary.shape))),
                                 minLineLength=max(14, int(0.025 * max(binary.shape))),
                                 maxLineGap=12)
    if seed_lines is not None:
        for x1, y1, x2, y2 in hough_segments(seed_lines):
            result.append(((float(x1), float(y1)), (float(x2), float(y2)),
                           float(math.hypot(x2 - x1, y2 - y1)), "seed"))
    return result


def _centerline_segments(centerline: np.ndarray) -> list[tuple[Point, Point, float, str]]:
    """Vectorise the 1 px skeleton of solid wall bands.

    Hough is used directly instead of LSD: the skeleton is already a single
    pixel wide, and LSD tends to split its junctions into many tiny segments.
    """
    binary = (centerline > 0).astype(np.uint8)
    h, w = binary.shape
    lines = cv2.HoughLinesP(binary, 1, np.pi / 720,
                            threshold=max(10, int(0.006 * min(h, w))),
                            minLineLength=max(18, int(0.018 * max(h, w))),
                            maxLineGap=max(6, int(0.007 * max(h, w))))
    result: list[tuple[Point, Point, float, str]] = []
    for x1, y1, x2, y2 in hough_segments(lines):
        result.append(((x1, y1), (x2, y2), float(math.hypot(x2 - x1, y2 - y1)), "skeleton"))
    return result


def _merge_collinear(candidates: list[WallSegment], ink: np.ndarray, tolerance: float) -> list[WallSegment]:
    """Group collinear/overlapping centre-lines and merge their intervals."""
    groups: list[list[WallSegment]] = []
    for segment in candidates:
        placed = False
        for group in groups:
            reference = group[0]
            if angle_difference(reference.angle, segment.angle) > math.radians(4):
                continue
            mid = ((segment.start[0] + segment.end[0]) / 2, (segment.start[1] + segment.end[1]) / 2)
            offset, _ = point_segment_distance(mid, reference.start, reference.end)
            if offset <= tolerance:
                group.append(segment)
                placed = True
                break
        if not placed:
            groups.append([segment])
    merged: list[WallSegment] = []
    for group in groups:
        reference = group[0]
        direction = (math.cos(reference.angle), math.sin(reference.angle))
        origin = reference.start
        intervals = []
        for segment in group:
            t1 = (segment.start[0] - origin[0]) * direction[0] + (segment.start[1] - origin[1]) * direction[1]
            t2 = (segment.end[0] - origin[0]) * direction[0] + (segment.end[1] - origin[1]) * direction[1]
            intervals.append((min(t1, t2), max(t1, t2)))
        spans = merge_intervals(intervals, gap=tolerance * 2)
        for lo, hi in spans:
            if hi - lo < tolerance * 2:
                continue
            start = (origin[0] + direction[0] * lo, origin[1] + direction[1] * lo)
            end = (origin[0] + direction[0] * hi, origin[1] + direction[1] * hi)
            coverage = max(s.coverage for s in group)
            support = min(1.0, sum(s.support for s in group) / len(group) + 0.15)
            merged.append(WallSegment(
                start=start, end=end, angle=reference.angle,
                thickness_px=float(np.median([s.thickness_px for s in group])),
                coverage=coverage, support=support,
                confidence=min(1.0, max(s.confidence for s in group) + 0.05),
                source="+".join(sorted({s.source for s in group})),
            ))
    return merged


def _merge_collinear_runs(segments: list[WallSegment], angle_tolerance: float,
                          line_tolerance: float, gap_limit: float,
                          min_length: float) -> list[WallSegment]:
    """Merge fragments of the same wall line across door/window gaps.

    A door is an opening in a wall, not a break in the architectural wall
    concept.  Keeping the two jambs as unrelated walls makes room segmentation
    leak through every door and leaves openings without a host wall.  Solid
    wall skeletons are especially prone to this because the opening is a real
    gap in the thick ink.  Only near-collinear fragments on the same line are
    joined, and only when the gap is short enough to be a real opening.
    """
    groups: list[list[WallSegment]] = []
    for segment in segments:
        mid = ((segment.start[0] + segment.end[0]) / 2,
               (segment.start[1] + segment.end[1]) / 2)
        placed = False
        for group in groups:
            reference = group[0]
            if angle_difference(reference.angle, segment.angle) > angle_tolerance:
                continue
            ux, uy = math.cos(reference.angle), math.sin(reference.angle)
            vx = mid[0] - reference.start[0]
            vy = mid[1] - reference.start[1]
            if abs(ux * vy - uy * vx) <= line_tolerance:
                group.append(segment)
                placed = True
                break
        if not placed:
            groups.append([segment])

    merged: list[WallSegment] = []
    for group in groups:
        reference = group[0]
        direction = (math.cos(reference.angle), math.sin(reference.angle))
        origin = reference.start
        intervals: list[tuple[float, float]] = []
        for segment in group:
            t1 = (segment.start[0] - origin[0]) * direction[0] + (segment.start[1] - origin[1]) * direction[1]
            t2 = (segment.end[0] - origin[0]) * direction[0] + (segment.end[1] - origin[1]) * direction[1]
            intervals.append((min(t1, t2), max(t1, t2)))
        for lo, hi in merge_intervals(intervals, gap=gap_limit):
            if hi - lo < min_length:
                continue
            start = (origin[0] + direction[0] * lo, origin[1] + direction[1] * lo)
            end = (origin[0] + direction[0] * hi, origin[1] + direction[1] * hi)
            merged.append(WallSegment(
                start=start, end=end, angle=reference.angle,
                thickness_px=float(np.median([s.thickness_px for s in group])),
                coverage=max(s.coverage for s in group),
                support=max(s.support for s in group),
                confidence=min(1.0, max(s.confidence for s in group)),
                source="+".join(sorted({s.source for s in group})),
            ))
    return merged


def _snap_and_split(segments: list[WallSegment], snap_radius: float) -> list[WallSegment]:
    """Snap endpoints to shared junctions and split walls at intersections."""
    points: list[Point] = []
    for segment in segments:
        points.extend([segment.start, segment.end])
    clusters = []  # type: list[tuple[Point, list[Point]]]
    for point in points:
        for cluster in clusters:
            if distance(cluster[0], point) <= snap_radius:
                cluster[1].append(point)
                break
        else:
            clusters.append((point, [point]))
    snapped = []
    for cluster in clusters:
        cx = float(np.median([p[0] for p in cluster[1]]))
        cy = float(np.median([p[1] for p in cluster[1]]))
        snapped.append(((cx, cy), cluster[1]))
    lookup: dict[Point, Point] = {}
    for centre, members in snapped:
        for member in members:
            lookup[member] = centre
    working: list[WallSegment] = []
    for segment in segments:
        start = lookup.get(segment.start, segment.start)
        end = lookup.get(segment.end, segment.end)
        if distance(start, end) < 2:
            continue
        working.append(WallSegment(
            start=start, end=end, angle=segment_angle(start, end),
            thickness_px=segment.thickness_px, coverage=segment.coverage,
            support=segment.support, kind=segment.kind,
            confidence=segment.confidence, source=segment.source,
        ))
    split_points: list[list[Point]] = [[] for _ in working]
    for i in range(len(working)):
        for j in range(i + 1, len(working)):
            if angle_difference(working[i].angle, working[j].angle) < math.radians(8):
                continue
            point = line_intersection(working[i].start, working[i].end,
                                      working[j].start, working[j].end, extend=3.0)
            if point is None:
                continue
            for index in (i, j):
                _, t = point_segment_distance(point, working[index].start, working[index].end)
                if 0.05 < t < 0.95:
                    split_points[index].append(point)
    result: list[WallSegment] = []
    for segment, points_on_it in zip(working, split_points):
        ts = [0.0, 1.0]
        # ``segment.angle`` is an undirected axis wrapped to [-pi/2, pi/2);
        # for downward vertical strokes its cosine/sine vector points opposite
        # to start->end.  Always project along the actual endpoint vector.
        direction = normalise((segment.end[0] - segment.start[0],
                               segment.end[1] - segment.start[1]))
        length = segment.length or 1.0
        for point in points_on_it:
            t = ((point[0] - segment.start[0]) * direction[0] +
                 (point[1] - segment.start[1]) * direction[1]) / length
            if 0.05 < t < 0.95:
                ts.append(float(t))
        ts = sorted(set(round(t, 5) for t in ts))
        for t0, t1 in zip(ts[:-1], ts[1:]):
            if t1 - t0 < 0.02:
                continue
            start = (segment.start[0] + direction[0] * length * t0,
                     segment.start[1] + direction[1] * length * t0)
            end = (segment.start[0] + direction[0] * length * t1,
                   segment.start[1] + direction[1] * length * t1)
            if distance(start, end) < 3:
                continue
            result.append(WallSegment(
                start=start, end=end, angle=segment.angle,
                thickness_px=segment.thickness_px, coverage=segment.coverage,
                support=segment.support, kind=segment.kind,
                confidence=segment.confidence, source=segment.source,
            ))
    return result


def _thickness(mask: np.ndarray, segment: WallSegment) -> float:
    binary = (mask > 0).astype(np.uint8)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    normal = (-math.sin(segment.angle), math.cos(segment.angle))
    samples: list[float] = []
    steps = max(3, min(80, int(segment.length / 3)))
    for i in range(steps):
        t = (i + 0.5) / steps
        if t < 0.08 or t > 0.92:  # avoid junctions and door gaps
            continue
        cx = segment.start[0] * (1 - t) + segment.end[0] * t
        cy = segment.start[1] * (1 - t) + segment.end[1] * t
        best = 0.0
        for offset in np.linspace(-6, 6, 13):
            x = int(round(cx + normal[0] * offset))
            y = int(round(cy + normal[1] * offset))
            if 0 <= y < dist.shape[0] and 0 <= x < dist.shape[1]:
                best = max(best, float(dist[y, x]))
        if best > 0:
            samples.append(best)
    if not samples:
        return 2.0
    return float(np.clip(np.median(samples) * 2.0, 1.0, 20.0))


def _connectivity(segments: list[WallSegment], footprint: np.ndarray, tol: float) -> tuple[list[WallSegment], int]:
    """Keep wall segments with real structural connections.

    A free endpoint is accepted when another collinear wall ends nearby: that is
    the signature of a door or window interruption in an otherwise continuous
    wall, not a floating fragment.
    """
    def collinear_neighbour(index: int, point: Point) -> bool:
        current = segments[index]
        for j, other in enumerate(segments):
            if j == index or angle_difference(current.angle, other.angle) > math.radians(8):
                continue
            d, _ = point_segment_distance(point, other.start, other.end)
            if d <= tol * 0.6:
                return True
            endpoint_gap = min(distance(point, other.start), distance(point, other.end))
            if endpoint_gap <= tol * 2.5:
                return True
        return False

    def touches_footprint(point: Point) -> bool:
        if footprint is None or len(footprint) < 2:
            return False
        pts = footprint.reshape(-1, 2)
        if len(pts) > 5000:
            pts = pts[:: max(1, len(pts) // 5000)]
        for p in pts:
            if distance(point, (float(p[0]), float(p[1]))) <= tol:
                return True
        return False

    keep = [True] * len(segments)
    for _ in range(3):
        changed = False
        for i, segment in enumerate(segments):
            if not keep[i]:
                continue
            endpoints = [segment.start, segment.end]
            connected = []
            for point in endpoints:
                linked = touches_footprint(point) or collinear_neighbour(i, point) or any(
                    keep[j] and j != i and (
                        distance(point, other.start) <= tol or distance(point, other.end) <= tol or
                        point_segment_distance(point, other.start, other.end)[0] <= tol
                    )
                    for j, other in enumerate(segments)
                )
                connected.append(linked)
            if not all(connected):
                keep[i] = False
                changed = True
        if not changed:
            break
    kept = [s for s, flag in zip(segments, keep) if flag]
    return kept, len(segments) - len(kept)


def _combine_walls(primary: list[WallSegment], secondary: list[WallSegment],
                   scale_px: float) -> list[WallSegment]:
    """Add secondary (thin-line) walls without duplicating primary walls.

    Thin edges of a solid wall band can survive the mask subtraction and be
    detected again; they sit within a wall thickness of the primary centre-line
    and must be dropped instead of becoming a second, parallel wall.
    """
    combined = list(primary)
    tolerance = min(24.0, max(10.0, 0.025 * scale_px))
    for segment in secondary:
        midpoint = ((segment.start[0] + segment.end[0]) / 2,
                    (segment.start[1] + segment.end[1]) / 2)
        duplicate = False
        for existing in combined:
            # Slightly skewed scans produce edge lines a few degrees off the
            # thick-wall centre-line; allow that so they do not become a second
            # parallel wall (and a false opening host).
            if angle_difference(segment.angle, existing.angle) > math.radians(12):
                continue
            offset, t = point_segment_distance(midpoint, existing.start, existing.end)
            if offset <= tolerance and -0.08 <= t <= 1.08:
                duplicate = True
                break
            # A short fragment entirely inside the host wall is also a duplicate.
            d0, _ = point_segment_distance(segment.start, existing.start, existing.end)
            d1, _ = point_segment_distance(segment.end, existing.start, existing.end)
            if max(d0, d1) <= tolerance and -0.15 <= t <= 1.15:
                duplicate = True
                break
            # A window glazing line often survives as a thin, collinear
            # continuation just beyond the end of the exterior wall (the wall
            # itself was split at the window).  It is a symbol, not a second
            # wall: drop collinear fragments separated by less than a door
            # width.  A real wall after a door is ~0.9 m away and survives.
            ex, ey = existing.end[0] - existing.start[0], existing.end[1] - existing.start[1]
            existing_len2 = ex * ex + ey * ey
            if existing_len2 > 1e-9 and \
                    angle_difference(segment.angle, existing.angle) <= math.radians(5):
                vx, vy = midpoint[0] - existing.start[0], midpoint[1] - existing.start[1]
                line_offset = abs(vx * -ey + vy * ex) / math.sqrt(existing_len2)
                u = (vx * ex + vy * ey) / existing_len2
                if line_offset <= tolerance and (u < -0.02 or u > 1.02):
                    endpoint_gap = min(
                        distance(segment.start, existing.start),
                        distance(segment.start, existing.end),
                        distance(segment.end, existing.start),
                        distance(segment.end, existing.end),
                    )
                    if endpoint_gap <= max(12.0, tolerance * 2.0):
                        duplicate = True
                        break
        if not duplicate:
            combined.append(segment)
    return combined


def detect_walls(pre: object, min_length_px: float = 18.0, *,
                 line_only: bool = False,
                 ink_override: np.ndarray | None = None,
                 seed_override: np.ndarray | None = None) -> dict:
    """Return reconstructed wall centre-lines plus diagnostics.

    ``line_only`` is used internally for a second pass over thin interior
    partitions on plans whose exterior walls are drawn as solid bands.
    """
    ink = pre.ink if ink_override is None else ink_override  # type: ignore[attr-defined]
    seed = pre.wall_seed if seed_override is None else seed_override  # type: ignore[attr-defined]
    footprint = pre.footprint  # type: ignore[attr-defined]
    h, w = ink.shape
    scale_px = max(h, w)
    centerline = getattr(pre, "wall_centerline", None)
    solid_mode = bool(
        not line_only and centerline is not None and centerline.any() and
        float(getattr(pre, "solid_wall_fraction", 0.0)) >= 0.22
    )
    if solid_mode:
        # Solid wall bands: their skeleton is already the wall centre-line and
        # furniture/text strokes were removed before thinning.
        raw = _centerline_segments(centerline)  # type: ignore[arg-type]
        min_length = max(min_length_px * 0.6, 0.020 * scale_px)
        merge_tolerance = max(4.0, 0.004 * scale_px)
        evidence = centerline  # type: ignore[assignment]
    else:
        raw = _raw_segments(ink, seed)
        min_length = max(min_length_px, 0.055 * scale_px)
        merge_tolerance = max(5.0, 0.010 * scale_px)
        evidence = seed
    raw_count = len(raw)
    long_segments: list[tuple[Point, Point, float]] = [
        (a, b, length) for a, b, length, _ in raw if length >= min_length * 1.6
    ]
    axes = dominant_axes(long_segments)
    if not axes:
        axes = [0.0, math.pi / 2]
    candidates: list[WallSegment] = []
    rejected = 0
    seen: set[tuple[float, float, float, float]] = set()
    for a, b, length, source in raw:
        if length < min_length:
            rejected += 1
            continue
        angle = segment_angle(a, b)
        deviations = [angle_difference(angle, axis) for axis in axes]
        best_axis_index = int(np.argmin(deviations))
        deviation = deviations[best_axis_index]
        is_diagonal = deviation > math.radians(9)
        if is_diagonal and length < 0.10 * scale_px:
            rejected += 1
            continue
        if deviation <= math.radians(6):
            # Snap genuine near-orthogonal strokes to the detected building axes.
            snapped_angle = axes[best_axis_index]
            direction = (math.cos(snapped_angle), math.sin(snapped_angle))
            centre = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            half = length / 2
            a = (centre[0] - direction[0] * half, centre[1] - direction[1] * half)
            b = (centre[0] + direction[0] * half, centre[1] + direction[1] * half)
            angle = snapped_angle
        coverage = line_coverage(ink, a, b, width=2 if solid_mode else 1)
        support = line_coverage(evidence, a, b, width=2) if evidence.any() else coverage  # type: ignore[attr-defined]
        if solid_mode:
            # The skeleton only exists because a thick wall band was there;
            # keep lines that follow it and drop short junction spurs.
            if support < 0.48:
                rejected += 1
                continue
        elif is_diagonal:
            # A genuine diagonal wall needs long-stroke evidence; dimension
            # leaders and decorative diagonals do not have it.
            if support < 0.55 or coverage < 0.7:
                rejected += 1
                continue
        elif coverage < 0.58 and support < 0.65:
            rejected += 1
            continue
        key = (round(a[0] / 3), round(a[1] / 3), round(b[0] / 3), round(b[1] / 3))
        reverse_key = (key[2], key[3], key[0], key[1])
        if key in seen or reverse_key in seen:
            rejected += 1
            continue
        seen.add(key)
        thickness = _thickness(ink, WallSegment(a, b, angle, 2.0, coverage, support, source=source))
        confidence = min(1.0, 0.35 + 0.35 * coverage + 0.20 * support +
                         min(0.10, length / (8 * scale_px)))
        candidates.append(WallSegment(a, b, angle, thickness, coverage, support,
                                      confidence=confidence, source=source))
    merged = _merge_collinear(candidates, ink, tolerance=merge_tolerance)
    if solid_mode:
        # Reconnect the two jambs of every door/window into one wall run.  The
        # opening is then an interruption inside a host wall, which is what the
        # room barrier, opening profile and renderer all expect.
        merged = _merge_collinear_runs(
            merged, angle_tolerance=math.radians(2.5),
            line_tolerance=max(4.0, 0.003 * scale_px),
            gap_limit=max(0.0, 0.18 * scale_px), min_length=min_length,
        )
    # Keep maximal collinear runs.  Splitting every crossing into short pieces
    # makes genuine walls fail the minimum-length filter and lets rooms merge.
    # Crossings are still represented in the raster barrier used by room
    # detection, and openings are detected from ink gaps along the full run.
    snapped = _merge_collinear(merged, ink, tolerance=merge_tolerance)
    if solid_mode:
        # The skeleton is already a structural map: a free endpoint caused by a
        # door/window opening must not be treated as a floating fragment.
        kept, disconnected = snapped, 0
    else:
        kept, disconnected = _connectivity(snapped, footprint, tol=max(7.0, 0.009 * scale_px))
    for segment in kept:
        d, _ = point_segment_distance(
            ((segment.start[0] + segment.end[0]) / 2, (segment.start[1] + segment.end[1]) / 2),
            footprint.reshape(-1, 2)[0] if footprint is not None and len(footprint) else (0, 0),
            footprint.reshape(-1, 2)[1] if footprint is not None and len(footprint) > 1 else (0, 0),
        )
        segment.kind = "exterior" if _near_footprint(segment, footprint, max(10.0, 0.012 * scale_px)) else "interior"
    # Short interior fragments survive only when they are anchored to the
    # footprint or are unusually well supported; this removes furniture edges
    # that happen to form closed rectangles.
    final: list[WallSegment] = []
    for segment in kept:
        if solid_mode:
            # Thick-stroke filtering already removed furniture, text and
            # dimension lines; connectivity proved this segment belongs to the
            # wall graph.  Only discard tiny junction spurs.
            if segment.length >= min_length:
                final.append(segment)
            continue
        long_enough = segment.length >= min_length
        anchored = segment.length >= 0.075 * scale_px and _near_footprint(segment, footprint, max(10.0, 0.012 * scale_px))
        substantial = segment.length >= 0.09 * scale_px and segment.support >= 0.7
        if long_enough and (anchored or substantial):
            final.append(segment)
    kept = final
    if solid_mode:
        # Many real plans use solid poche for exterior walls but thin single
        # strokes for interior partitions.  The thick-stroke skeleton cannot
        # see those partitions, so run the line-based detector as a second pass
        # and merge both sets.  The line pass sees the full ink, which keeps its
        # connectivity test valid (partitions touch the solid walls), and
        # duplicate wall edges are removed by ``_combine_walls``.
        thin = detect_walls(pre, min_length_px, line_only=True)
        kept = _combine_walls(kept, thin["walls"], scale_px)
        rejected += thin["rejected"]
        raw_count += thin["rawCount"]
    return {
        "walls": kept,
        "axes": axes,
        "rejected": rejected + disconnected,
        "rawCount": raw_count,
        "candidateCount": len(candidates),
        "mergedCount": len(merged),
    }


def _near_footprint(segment: WallSegment, footprint: np.ndarray, tol: float) -> bool:
    if footprint is None or len(footprint) < 3:
        return False
    points = footprint.reshape(-1, 2)[:: max(1, len(footprint.reshape(-1, 2)) // 800)]
    for point in points:
        d, _ = point_segment_distance((float(point[0]), float(point[1])), segment.start, segment.end)
        if d <= tol:
            return True
    return False
