#!/usr/bin/env python3
"""Raster-level wall and opening reconstruction for uploaded floor plans.

The segmentation network supplies the semantic classes, but its wall strokes
are often one pixel wide, broken at every door, and its door class also lights
up swing arcs and text. This module turns those noisy classes plus the
normalised ink image into a coherent structural network:

* reinforce wall lines that are visible in the raster but missed by the model,
* keep only structural ink (long/thin strokes) instead of furniture or labels,
* recover door openings from the gaps between wall endpoints, and
* measure the drawn wall thickness so the extrusion is not given an arbitrary
  fixed width.

All coordinates are in the 512x512 model-input space unless stated otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from interior import _fill_wall_footprint, _thin_walls

# Class ids used by infer.py / interior.py.
WALL = 1
DOOR = 2
WINDOW = 3

# Physical targets used to judge whether a gap is a real doorway.
DOOR_WIDTH_MIN_M = 0.62
DOOR_WIDTH_MAX_M = 1.45
DOOR_WIDTH_TYPICAL_M = 0.90


@dataclass(frozen=True)
class DoorGap:
    """A doorway recovered from a break in the wall network."""

    start: tuple[float, float]
    end: tuple[float, float]
    centre: tuple[float, float]
    axis: tuple[float, float]
    length_m: float
    thickness_px: float
    score: float


@dataclass(frozen=True)
class PreparedGeometry:
    """The refined semantic mask plus measurements shared by the extrusion."""

    mask: np.ndarray
    envelope: np.ndarray
    wall: np.ndarray
    bounds: tuple[float, float, float, float]
    metres_per_px: float
    interior_thickness_m: float
    exterior_thickness_m: float
    gaps: list[DoorGap]


def _wall_bounds(wall: np.ndarray) -> tuple[float, float, float, float] | None:
    """Bounds of the structural wall network, ignoring isolated speckles."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (wall > 0).astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return None
    largest = max(int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, count))
    kept = np.zeros_like(wall)
    for index in range(1, count):
        if int(stats[index, cv2.CC_STAT_AREA]) >= max(8, largest * 0.01):
            kept[labels == index] = 255
    ys, xs = np.nonzero(kept)
    if xs.size == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def _binary(mask: np.ndarray, class_id: int) -> np.ndarray:
    return (mask == class_id).astype(np.uint8) * 255


def _component_filter(binary: np.ndarray, min_area: int = 9) -> np.ndarray:
    """Drop isolated specks while keeping long, thin structural strokes."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (binary > 0).astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return binary
    kept = np.zeros_like(binary)
    largest = max(int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, count))
    threshold = max(min_area, int(largest * 0.002))
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        width = int(stats[index, cv2.CC_STAT_WIDTH])
        height = int(stats[index, cv2.CC_STAT_HEIGHT])
        long_side = max(width, height)
        short_side = min(width, height)
        if area >= threshold or (long_side >= 12 and long_side >= short_side * 2.2):
            kept[labels == index] = 255
    return kept


def ink_wall_candidates(ink: np.ndarray) -> np.ndarray:
    """Extract long structural strokes from the normalised ink image."""
    ink_bin = ((ink < 96) * 255).astype(np.uint8)
    closed = cv2.morphologyEx(
        ink_bin,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    opened = cv2.morphologyEx(
        closed,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    candidates = np.zeros_like(opened)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (opened > 0).astype(np.uint8), connectivity=8
    )
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        width = int(stats[index, cv2.CC_STAT_WIDTH])
        height = int(stats[index, cv2.CC_STAT_HEIGHT])
        long_side = max(width, height)
        short_side = min(width, height)
        if long_side < 14:
            continue
        # Walls are long and slim; text blocks, dimension notes and furniture
        # silhouettes are compact or only a few pixels tall.
        if short_side <= 10 and long_side >= short_side * 2.0:
            candidates[labels == index] = 255
            continue
        if area >= 90 and long_side >= 18 and short_side <= 22:
            candidates[labels == index] = 255
    return candidates


def building_envelope(mask: np.ndarray, ink: np.ndarray) -> np.ndarray:
    """Flood-filled building silhouette with doors/windows used as a seal."""
    wall = _binary(mask, WALL)
    if not wall.any():
        return np.zeros_like(wall)
    openings = cv2.bitwise_or(_binary(mask, DOOR), _binary(mask, WINDOW))
    ink_lines = ink_wall_candidates(ink)
    seal = cv2.bitwise_or(openings, ink_lines)
    return _fill_wall_footprint(wall, seal=seal)


def refine_wall_mask(
    mask: np.ndarray, ink: np.ndarray, envelope: np.ndarray
) -> np.ndarray:
    """Combine model walls with the structural strokes visible in the raster.

    Ink lines are only added where the network already exists or where they run
    along the inside of the building envelope. This restores missed interior
    partitions without promoting labels or furniture into walls.
    """
    wall = _component_filter(_binary(mask, WALL))
    ink_lines = ink_wall_candidates(ink)

    # Require structural ink to touch the wall network (allowing for a one or
    # two pixel segmentation gap) or to run along the building shell.
    nearby = cv2.dilate(wall, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    shell = cv2.morphologyEx(
        envelope, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    shell = cv2.dilate(shell, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    supported = cv2.bitwise_and(ink_lines, cv2.bitwise_or(nearby, shell))

    combined = cv2.bitwise_or(wall, supported)
    combined = cv2.morphologyEx(
        combined,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    combined = _component_filter(combined)
    return combined


def _wall_distance(wall: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform((wall > 0).astype(np.uint8), cv2.DIST_L2, 5)


def measure_wall_thickness(
    wall: np.ndarray, envelope: np.ndarray
) -> tuple[float, float]:
    """Return the interior/exterior wall width in model-input pixels.

    The median of the in-wall distance transform is robust to corners and to
    the extra dilation of a few noisy pixels. A one-pixel line has a distance
    of one, so ``2 * median - 1`` is the drawn stroke width.
    """
    distance = _wall_distance(wall)
    inside = (wall > 0) & (distance > 0) & (envelope > 0)
    values = distance[inside]
    if values.size < 8:
        return 2.0, 2.0

    median = float(np.median(values))
    interior_px = max(1.0, 2.0 * median - 1.0)

    # Exterior walls are the strokes touching the flood-filled shell.
    shell = cv2.morphologyEx(
        envelope, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    boundary = cv2.dilate(shell, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    exterior_values = distance[inside & (boundary > 0)]
    exterior_px = interior_px
    if exterior_values.size >= 8:
        exterior_px = max(1.0, 2.0 * float(np.median(exterior_values)) - 1.0)
    return min(interior_px, 14.0), min(max(exterior_px, interior_px), 18.0)


def _endpoint_tangents(skeleton: np.ndarray, points: Sequence[tuple[int, int]]) -> list[np.ndarray]:
    """Principal direction of the wall leaving each endpoint."""
    coords = np.column_stack(np.nonzero(skeleton > 0))[:, ::-1].astype(float)
    tangents: list[np.ndarray] = []
    for x, y in points:
        dx = coords[:, 0] - x
        dy = coords[:, 1] - y
        nearby = (dx * dx + dy * dy) <= 14.0 * 14.0
        local = coords[nearby]
        if len(local) < 3:
            tangents.append(np.zeros(2, dtype=float))
            continue
        centred = local - local.mean(axis=0)
        _values, vectors = np.linalg.eigh(centred.T @ centred)
        axis = vectors[:, -1]
        # Point away from the endpoint, along the surviving wall segment.
        if float(np.dot(axis, local.mean(axis=0) - np.array([x, y], dtype=float))) < 0:
            axis = -axis
        tangents.append(axis)
    return tangents


def detect_door_gaps(
    wall: np.ndarray,
    envelope: np.ndarray,
    door_mask: np.ndarray,
    ink: np.ndarray,
    metres_per_px: float,
) -> list[DoorGap]:
    """Find door-width breaks between wall endpoints.

    The model's door class is used only as a confidence hint: a clean geometric
    gap with no door pixels is still accepted, while a door arc floating in the
    middle of a room is not.
    """
    if metres_per_px <= 0:
        return []
    skeleton = _thin_walls(wall)
    kernel = np.ones((3, 3), dtype=np.uint8)
    neighbours = cv2.filter2D(
        (skeleton > 0).astype(np.uint8), -1, kernel, borderType=cv2.BORDER_CONSTANT
    )
    candidates = np.argwhere((skeleton > 0) & (neighbours <= 2))
    if len(candidates) < 2:
        return []

    height, width = skeleton.shape
    eroded = cv2.erode(
        (envelope > 0).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    points: list[tuple[float, float]] = []
    for y, x in candidates:
        if not (0 <= y < height and 0 <= x < width):
            continue
        if eroded[y, x] == 0:
            continue
        px, py = float(x), float(y)
        if all((px - ox) ** 2 + (py - oy) ** 2 > 16 for ox, oy in points):
            points.append((px, py))
    if len(points) < 2:
        return []

    tangents = _endpoint_tangents(skeleton, [(int(round(x)), int(round(y))) for x, y in points])
    door_near = cv2.dilate(
        (door_mask > 0).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
    )
    ink_bin = (ink < 96).astype(np.uint8)

    minimum_px = DOOR_WIDTH_MIN_M / metres_per_px
    maximum_px = DOOR_WIDTH_MAX_M / metres_per_px
    gaps: list[DoorGap] = []
    for i, (x1, y1) in enumerate(points):
        for j in range(i + 1, len(points)):
            x2, y2 = points[j]
            distance = math.hypot(x2 - x1, y2 - y1)
            if distance < minimum_px or distance > maximum_px:
                continue
            ux, uy = (x2 - x1) / distance, (y2 - y1) / distance
            # Each tangent points away from its endpoint along the surviving
            # wall. At a doorway those two directions face *outwards* from the
            # gap: -u at the first endpoint and +u at the second.
            start_dot = float(np.dot(tangents[i], (ux, uy)))
            end_dot = float(np.dot(tangents[j], (ux, uy)))
            if start_dot > -0.45 or end_dot < 0.45:
                continue
            alignment = min(-start_dot, end_dot)

            midpoint = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            samples = [
                (
                    int(round(x1 + (x2 - x1) * t)),
                    int(round(y1 + (y2 - y1) * t)),
                )
                for t in (0.35, 0.5, 0.65)
            ]
            if any(
                not (0 <= sy < height and 0 <= sx < width)
                or eroded[sy, sx] == 0
                or wall[sy, sx] > 0
                for sx, sy in samples
            ):
                continue

            mx, my = int(round(midpoint[0])), int(round(midpoint[1]))
            hint = float(door_near[my, mx]) if 0 <= my < height and 0 <= mx < width else 0.0
            # A swing arc is a thin curved stroke beside the opening, unlike a
            # filled wall. Count ink near the gap but outside the wall itself.
            arc_score = 0.0
            for radius in (7, 11, 15):
                x0, x1r = max(0, mx - radius), min(width, mx + radius + 1)
                y0, y1r = max(0, my - radius), min(height, my + radius + 1)
                patch = ink_bin[y0:y1r, x0:x1r]
                yy, xx = np.ogrid[y0:y1r, x0:x1r]
                annulus = ((xx - mx) ** 2 + (yy - my) ** 2 >= (radius - 2) ** 2) & (
                    (xx - mx) ** 2 + (yy - my) ** 2 <= radius**2
                )
                arc_score += float(np.count_nonzero(patch & annulus))
            length_m = distance * metres_per_px
            # Geometry alone is enough to accept a clean wall break: the model
            # frequently misses doors entirely and the swing arc may be drawn
            # in a colour that normalises away. Hints only raise confidence.
            length_penalty = min(1.0, 1.5 * abs(length_m - DOOR_WIDTH_TYPICAL_M))
            score = (
                2.0
                + 4.0 * alignment
                + 2.0 * hint
                + min(arc_score, 24.0) / 24.0
                - length_penalty
            )
            gaps.append(
                DoorGap(
                    start=(x1, y1),
                    end=(x2, y2),
                    centre=midpoint,
                    axis=(ux, uy),
                    length_m=length_m,
                    thickness_px=0.0,
                    score=score,
                )
            )

    gaps.sort(key=lambda gap: -gap.score)
    unique: list[DoorGap] = []
    # A swing arc produces several endpoint pairs around one physical opening.
    # Requiring at least 75 cm between openings keeps those pairs from becoming
    # three doors in the same spot.
    minimum_separation = max(16.0, 0.75 / metres_per_px)
    for gap in gaps:
        if gap.score < 0.5:
            continue
        if any(
            math.hypot(gap.centre[0] - other.centre[0], gap.centre[1] - other.centre[1])
            < minimum_separation
            for other in unique
        ):
            continue
        unique.append(gap)
    return unique


def filter_model_doors(
    mask: np.ndarray, wall: np.ndarray, gaps: Sequence[DoorGap], metres_per_px: float
) -> np.ndarray:
    """Reject door-class speckles not attached to a plausible wall opening."""
    door = _binary(mask, DOOR)
    if not door.any():
        return np.zeros_like(door)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (door > 0).astype(np.uint8), connectivity=8
    )
    near_wall = cv2.dilate(wall, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    kept = np.zeros_like(door)
    for index in range(1, count):
        component = labels == index
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < 6:
            continue
        width = int(stats[index, cv2.CC_STAT_WIDTH])
        height = int(stats[index, cv2.CC_STAT_HEIGHT])
        long_side = max(width, height) * metres_per_px
        centre_x, centre_y = stats[index, cv2.CC_STAT_LEFT] + width / 2.0, stats[
            index, cv2.CC_STAT_TOP
        ] + height / 2.0
        if any(
            math.hypot(centre_x - gap.centre[0], centre_y - gap.centre[1])
            < max(12.0, 0.45 / metres_per_px)
            for gap in gaps
        ):
            # The geometric gap is a better measurement than the door blob.
            continue
        cy_i = int(min(max(0, centre_y), door.shape[0] - 1))
        cx_i = int(min(max(0, centre_x), door.shape[1] - 1))
        if not near_wall[cy_i, cx_i]:
            continue
        if long_side < 0.45 or long_side > 1.5:
            continue
        kept[component] = 255
    return kept


def rasterize_gaps(shape: tuple[int, int], gaps: Sequence[DoorGap]) -> np.ndarray:
    """Draw recovered openings back into the semantic mask.

    Five pixels wide so the polygon tracer keeps a measurable rectangle rather
    than simplifying a one-pixel line away.
    """
    raster = np.zeros(shape, dtype=np.uint8)
    for gap in gaps:
        cv2.line(
            raster,
            (int(round(gap.start[0])), int(round(gap.start[1]))),
            (int(round(gap.end[0])), int(round(gap.end[1]))),
            255,
            5,
            lineType=cv2.LINE_8,
        )
    return raster


def prepare(
    mask: np.ndarray,
    ink: np.ndarray,
    plan_longest_m: float,
    min_wall_m: float = 0.09,
    max_wall_m: float = 0.26,
) -> PreparedGeometry:
    """Run the full raster reconstruction pass on a semantic mask.

    ``plan_longest_m`` keeps the conversion consistent with the existing
    normalisation (the plan's longest axis is a fixed real-world span). The
    measured stroke width is clamped to architectural bounds so one stray
    dilated pixel cannot turn a partition into a metre-thick slab.
    """
    envelope = building_envelope(mask, ink)
    wall = refine_wall_mask(mask, ink, envelope)
    bounds = _wall_bounds(wall)
    if bounds is None:
        raise ValueError("no structural walls detected")

    x0, y0, x1, y1 = bounds
    span = max(x1 - x0, y1 - y0)
    if span <= 0:
        raise ValueError("degenerate wall bounds")
    metres_per_px = float(plan_longest_m) / float(span)

    interior_px, exterior_px = measure_wall_thickness(wall, envelope)
    interior_m = float(np.clip(interior_px * metres_per_px, min_wall_m, max_wall_m))
    exterior_m = float(
        np.clip(exterior_px * metres_per_px, interior_m, max(min_wall_m + 0.04, max_wall_m))
    )

    door_mask = _binary(mask, DOOR)
    gaps = detect_door_gaps(wall, envelope, door_mask, ink, metres_per_px)
    doors = cv2.bitwise_or(
        filter_model_doors(mask, wall, gaps, metres_per_px),
        rasterize_gaps(wall.shape, gaps),
    )

    refined = mask.copy()
    refined[refined == WALL] = 0
    refined[refined == DOOR] = 0
    refined[wall > 0] = WALL
    refined[doors > 0] = DOOR
    # Openings take precedence over a wall stroke that crosses their symbol.
    refined[_binary(mask, WINDOW) > 0] = WINDOW

    return PreparedGeometry(
        mask=refined,
        envelope=envelope,
        wall=wall,
        bounds=bounds,
        metres_per_px=metres_per_px,
        interior_thickness_m=interior_m,
        exterior_thickness_m=exterior_m,
        gaps=gaps,
    )
