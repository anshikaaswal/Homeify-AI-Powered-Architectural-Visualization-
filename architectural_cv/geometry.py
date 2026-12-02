"""Small, dependency-light 2D geometry helpers used by the reconstruction stages.

All functions operate on plain ``(x, y)`` tuples.  In image space ``y`` grows
downwards; in world space the same axis is called ``z`` and grows upwards
(image-up), so conversion is handled once in :mod:`architectural_cv.pipeline`.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

Point = tuple[float, float]


def distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def normalise(v: Sequence[float]) -> tuple[float, float]:
    length = math.hypot(float(v[0]), float(v[1]))
    if length < 1e-9:
        return (0.0, 0.0)
    return (float(v[0]) / length, float(v[1]) / length)


def segment_angle(a: Sequence[float], b: Sequence[float]) -> float:
    """Angle in radians, wrapped to [-pi/2, pi/2) (undirected line)."""
    angle = math.atan2(float(b[1]) - float(a[1]), float(b[0]) - float(a[0]))
    while angle < -math.pi / 2:
        angle += math.pi
    while angle >= math.pi / 2:
        angle -= math.pi
    return angle


def angle_difference(a: float, b: float) -> float:
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)


def point_segment_distance(p: Sequence[float], a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Return (perpendicular distance, fraction along segment)."""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    px, py = float(p[0]), float(p[1])
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    if length_sq < 1e-12:
        return distance(p, a), 0.0
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_sq))
    closest = (ax + t * dx, ay + t * dy)
    return distance(p, closest), t


def line_intersection(
    a: Sequence[float], b: Sequence[float], c: Sequence[float], d: Sequence[float],
    extend: float = 0.0,
) -> Point | None:
    """Intersection of two infinite lines, accepted only within both segments (plus extend)."""
    r = (float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))
    s = (float(d[0]) - float(c[0]), float(d[1]) - float(c[1]))
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(denom) < 1e-9:
        return None
    qp = (float(c[0]) - float(a[0]), float(c[1]) - float(a[1]))
    t = (qp[0] * s[1] - qp[1] * s[0]) / denom
    u = (qp[0] * r[1] - qp[1] * r[0]) / denom
    la = math.hypot(*r) or 1.0
    lb = math.hypot(*s) or 1.0
    if not (-extend / la <= t <= 1 + extend / la and -extend / lb <= u <= 1 + extend / lb):
        return None
    return (float(a[0]) + t * r[0], float(a[1]) + t * r[1])


def simplify_polygon(points: Iterable[Sequence[float]], epsilon: float) -> list[Point]:
    """Close and simplify a ring, removing consecutive duplicates."""
    ring = [(float(p[0]), float(p[1])) for p in points]
    if len(ring) >= 2 and distance(ring[0], ring[-1]) < 1e-6:
        ring = ring[:-1]
    if len(ring) < 3:
        return []
    poly = Polygon(ring)
    if not poly.is_valid:
        from shapely.validation import make_valid
        fixed = make_valid(poly)
        poly = max(
            (g for g in getattr(fixed, "geoms", [fixed]) if g.geom_type == "Polygon"),
            key=lambda g: g.area,
            default=poly,
        )
    simplified = poly.simplify(epsilon, preserve_topology=True)
    if simplified.is_empty:
        return ring
    coords = list(simplified.exterior.coords) if simplified.geom_type == "Polygon" else []
    result: list[Point] = []
    for p in coords:
        point = (float(p[0]), float(p[1]))
        if not result or distance(result[-1], point) > 1e-6:
            result.append(point)
    return result


def orthogonalise(ring: Sequence[Sequence[float]], axes: Sequence[float], tolerance: float = math.radians(7)) -> list[Point]:
    """Snap near-axis-aligned edges to the detected building axes; keep diagonals."""
    if not axes:
        return [(float(p[0]), float(p[1])) for p in ring]
    points = [(float(p[0]), float(p[1])) for p in ring]
    if len(points) >= 2 and distance(points[0], points[-1]) < 1e-6:
        points = points[:-1]
    moved: list[Point] = []
    for i, p in enumerate(points):
        prev_p = points[i - 1]
        next_p = points[(i + 1) % len(points)]
        angle = segment_angle(prev_p, p)
        candidates = sorted(axes, key=lambda axis: angle_difference(angle, axis))
        if candidates and angle_difference(angle, candidates[0]) <= tolerance:
            axis = candidates[0]
            anchor = np.array(prev_p, dtype=float)
            direction = np.array([math.cos(axis), math.sin(axis)])
            rel = np.array(p, dtype=float) - anchor
            projected = anchor + direction * float(np.dot(rel, direction))
            # Keep the orthogonal component only if it is tiny (avoids erasing genuine offsets).
            if distance(tuple(projected), p) < 12.0:
                p = (float(projected[0]), float(projected[1]))
        moved.append(p)
    return moved


def polygon_metrics(poly: Polygon) -> dict:
    minx, miny, maxx, maxy = poly.bounds
    return {
        "area": float(poly.area),
        "width": float(maxx - minx),
        "length": float(maxy - miny),
        "centroid": (float(poly.centroid.x), float(poly.centroid.y)),
    }


def merge_intervals(intervals: Iterable[tuple[float, float]], gap: float = 0.0) -> list[tuple[float, float]]:
    items = sorted((float(a), float(b)) for a, b in intervals if b >= a)
    if not items:
        return []
    merged: list[list[float]] = [[items[0][0], items[0][1]]]
    for start, end in items[1:]:
        if start <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(a, b) for a, b in merged]


def hough_segments(lines: np.ndarray | None) -> list[tuple[float, float, float, float]]:
    """Normalise HoughLinesP output across OpenCV versions (N,1,4) and (N,4)."""
    if lines is None:
        return []
    array = np.asarray(lines)
    if array.ndim == 3:
        array = array.reshape(-1, array.shape[-1])
    if array.ndim != 2 or array.shape[1] < 4:
        return []
    return [(float(a), float(b), float(c), float(d)) for a, b, c, d in array[:, :4]]


def cluster_values(values: Sequence[float], tolerance: float) -> list[float]:
    """1-D clustering -> representative values."""
    if not values:
        return []
    ordered = sorted(float(v) for v in values)
    groups: list[list[float]] = [[ordered[0]]]
    for value in ordered[1:]:
        if value - groups[-1][-1] <= tolerance:
            groups[-1].append(value)
        else:
            groups.append([value])
    return [float(np.median(g)) for g in groups]


def line_coverage(mask: np.ndarray, a: Sequence[float], b: Sequence[float], width: int = 1, samples: int = 64) -> float:
    """Fraction of samples whose local neighbourhood contains an ink pixel."""
    if mask.size == 0:
        return 0.0
    h, w = mask.shape
    total = 0
    hits = 0
    radius = max(0, int(width))
    for i in range(samples):
        t = (i + 0.5) / samples
        x = float(a[0]) * (1 - t) + float(b[0]) * t
        y = float(a[1]) * (1 - t) + float(b[1]) * t
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < w and 0 <= yi < h):
            continue
        total += 1
        patch = mask[max(0, yi - radius):min(h, yi + radius + 1), max(0, xi - radius):min(w, xi + radius + 1)]
        if patch.any():
            hits += 1
    return hits / total if total else 0.0


def dominant_axes(segments: Sequence[tuple[Sequence[float], Sequence[float], float]], max_axes: int = 2) -> list[float]:
    """Weighted circular mean of long segment orientations."""
    if not segments:
        return []
    bins = 360
    histogram = np.zeros(bins, dtype=np.float64)
    for a, b, weight in segments:
        angle = segment_angle(a, b)
        weight = max(0.0, float(weight))
        if weight <= 0:
            continue
        # Undirected axis: period pi. Doubling maps it to a 2*pi circle, then
        # folding to [0, pi) gives two peaks for orthogonal walls that do NOT
        # cancel (unlike a plain circular mean).
        doubled = (2.0 * angle) % math.pi
        index = int(doubled / math.pi * bins) % bins
        histogram[index] += weight
    if histogram.sum() <= 0:
        return []
    smoothed = np.convolve(np.concatenate([histogram, histogram, histogram]),
                           np.ones(9) / 9.0, mode="same")[bins:2 * bins]
    peak = int(np.argmax(smoothed))
    axis = (peak + 0.5) * math.pi / bins / 2.0
    axes = [axis]
    if max_axes > 1:
        axes.append(axis + math.pi / 2)
    return axes


def rectangle_from_wall(center: Sequence[float], angle: float, length: float, width: float) -> Polygon:
    """Shapely rectangle aligned with a wall (length along the wall)."""
    direction = np.array([math.cos(angle), math.sin(angle)])
    normal = np.array([-direction[1], direction[0]])
    c = np.array(center, dtype=float)
    corners = [
        c - direction * length / 2 - normal * width / 2,
        c + direction * length / 2 - normal * width / 2,
        c + direction * length / 2 + normal * width / 2,
        c - direction * length / 2 + normal * width / 2,
    ]
    return Polygon([tuple(p) for p in corners])


def union_polygons(polygons: Iterable[Polygon]) -> Polygon | None:
    parts = [p for p in polygons if p is not None and not p.is_empty]
    if not parts:
        return None
    merged = unary_union(parts)
    if merged.geom_type == "Polygon":
        return merged
    candidates = [g for g in getattr(merged, "geoms", []) if g.geom_type == "Polygon"]
    return max(candidates, key=lambda g: g.area) if candidates else None
