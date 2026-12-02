#!/usr/bin/env python3
"""Deterministic, geometry-driven furniture placement for reconstructed rooms.

The pipeline supplies rooms, walls, doors and windows in *world metres*
(``x`` east, ``z`` north / image-up, ``y`` height).  This module turns those
dicts into the ``FurnitureItem`` records declared in ``lib/architecture.ts``.

Algorithm
---------
1. Every room polygon is shrunk by an 8 cm wall clearance.  A candidate
   footprint is accepted only when that inset polygon *covers* it.
2. Candidates are sampled along each wall edge at ~20 cm steps (with the item
   backed up against the wall face) and on a ~24 cm centre grid.  Grid
   candidates are tried at the dominant wall axis and at 90 degree increments.
   Variants are attempted largest-first, so an item that only fits in a compact
   size degrades gracefully instead of disappearing.
3. A candidate is rejected when it overlaps an already placed floor item
   (5 cm buffer), a door swing sector (quarter circle whose radius is the door
   width, built at the correct hinge / in-out side) or, for tall pieces, a
   window approach zone.
4. Room-type plans place essential pieces first.  Optional pieces (rugs,
   plants, dressing/study tables, extra storage) are skipped once the free
   floor area drops below 40% of the room.  Rooms below 1.8 m2 are skipped, and
   a ceiling light is added at the centroid of rooms of at least 6 m2.

Everything is deterministic: candidate order comes from geometry only and a
single ``random.Random(7)`` generator is available for tie-breaking (it is not
needed by the default plan, but it is seeded here so no unseeded RNG can leak
into the engine).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from shapely.geometry import Point, Polygon
from shapely.validation import make_valid

# ---------------------------------------------------------------------------
# Tunable geometry constants (all metres / radians)
# ---------------------------------------------------------------------------
MIN_ROOM_AREA_M2 = 1.8
CEILING_LIGHT_MIN_AREA_M2 = 6.0
WALL_CLEARANCE_M = 0.08
FURNITURE_GAP_M = 0.05
DOOR_BUFFER_M = 0.05
WINDOW_ZONE_DEPTH_M = 0.28
EDGE_STEP_M = 0.20
GRID_STEP_M = 0.24
MAX_GRID_PER_AXIS = 26
OPTIONAL_FREE_AREA_RATIO = 0.40
CEILING_LIGHT_Y_M = 2.5

ALLOWED_MATERIALS = frozenset(
    {
        "wood", "fabric", "marble", "ceramic", "glass",
        "metal", "plastic", "plant", "leather",
    }
)

# A single seeded generator: if a future layout needs jitter it must come from
# here, never from the module-level ``random`` functions.
_RNG = random.Random(7)


def _entry(
    sizes: Sequence[Sequence[float]],
    material: str,
    *,
    tall: bool = False,
    essential: bool = True,
    wall: bool = False,
    directional: bool = True,
    note: str = "",
) -> dict[str, Any]:
    """Build one documented ITEM_LIBRARY row.

    ``size`` is ``[width, height, depth]`` with width along local +x and depth
    along local +z; ``sizes`` lists practical variants, largest first.
    """
    variants = [[float(v) for v in size] for size in sizes]
    if material not in ALLOWED_MATERIALS:
        raise ValueError(f"unknown furniture material: {material}")
    return {
        "size": list(variants[0]),
        "sizes": variants,
        "material": material,
        "tall": tall,
        "essential": essential,
        "wall": wall,
        "directional": directional,
        "note": note,
    }


#: Catalogued nominal sizes for every ``FurnitureType`` in architecture.ts.
ITEM_LIBRARY: dict[str, dict[str, Any]] = {
    "bed": _entry(
        [[1.8, 0.6, 2.0], [1.6, 0.55, 2.0], [1.4, 0.5, 2.0]],
        "wood", wall=True, note="double/single bed; headboard against a wall",
    ),
    "wardrobe": _entry(
        [[0.9, 1.9, 0.6], [0.6, 1.8, 0.55]],
        "wood", tall=True, wall=True, note="two-door wardrobe",
    ),
    "nightstand": _entry(
        [[0.45, 0.55, 0.45], [0.4, 0.5, 0.4]],
        "wood", wall=True, note="bedside table",
    ),
    "dressing_table": _entry(
        [[0.9, 0.75, 0.45]], "wood", essential=False, wall=True,
        note="dressing table with mirror clearance",
    ),
    "study_table": _entry(
        [[1.0, 0.75, 0.6], [0.8, 0.74, 0.55]],
        "wood", essential=False, wall=True, note="desk",
    ),
    "sofa": _entry(
        [[2.4, 0.82, 0.9], [2.0, 0.82, 0.85], [1.8, 0.8, 0.85]],
        "fabric", wall=True, note="two/three seat sofa",
    ),
    "coffee_table": _entry(
        [[1.1, 0.42, 0.6], [1.0, 0.4, 0.55], [0.8, 0.38, 0.5]],
        "wood", note="low table in front of the sofa",
    ),
    "tv_unit": _entry(
        [[1.8, 0.5, 0.4], [1.6, 0.48, 0.4]],
        "wood", wall=True, note="low media cabinet",
    ),
    "television": _entry(
        [[1.25, 0.72, 0.08], [1.0, 0.6, 0.07]],
        "glass", essential=False, wall=True, note="wall/unit mounted panel",
    ),
    "rug": _entry(
        [[2.4, 0.02, 1.6], [1.8, 0.02, 1.2]],
        "fabric", essential=False, directional=False, note="flat floor rug",
    ),
    "plant": _entry(
        [[0.45, 1.0, 0.45], [0.35, 0.8, 0.35]],
        "plant", essential=False, directional=False, note="potted plant",
    ),
    "dining_table": _entry(
        [[1.8, 0.75, 0.9], [1.6, 0.74, 0.85], [1.4, 0.73, 0.8]],
        "wood", note="four to six seat dining table",
    ),
    "dining_chair": _entry(
        [[0.45, 0.9, 0.45]], "wood", note="upholstered dining chair",
    ),
    "storage_unit": _entry(
        [[0.9, 1.8, 0.4], [0.6, 1.6, 0.35]],
        "wood", tall=True, essential=False, wall=True, note="shelving / cupboard",
    ),
    "kitchen_counter": _entry(
        [[1.8, 0.9, 0.6], [1.4, 0.9, 0.6], [1.0, 0.9, 0.6]],
        "marble", wall=True, note="base cabinets with countertop",
    ),
    "refrigerator": _entry(
        [[0.7, 1.8, 0.7]], "metal", tall=True, wall=True, note="fridge",
    ),
    "sink": _entry(
        [[0.6, 0.2, 0.45]], "ceramic", wall=True, note="inset sink bowl",
    ),
    "stove": _entry(
        [[0.6, 0.06, 0.6]], "metal", wall=True, note="inset cooktop",
    ),
    "toilet": _entry(
        [[0.4, 0.75, 0.7]], "ceramic", wall=True, note="WC with cistern",
    ),
    "washbasin": _entry(
        [[0.55, 0.85, 0.45], [0.5, 0.82, 0.45]],
        "ceramic", wall=True, note="basin with pedestal",
    ),
    "shower": _entry(
        [[0.9, 1.9, 0.9]], "glass", tall=True, wall=True, note="square shower",
    ),
    "mirror": _entry(
        [[0.6, 0.8, 0.06]], "glass", wall=True, note="wall mirror above basin",
    ),
    "bathroom_storage": _entry(
        [[0.4, 1.6, 0.3]], "wood", tall=True, wall=True, note="bathroom cabinet",
    ),
    "washing_machine": _entry(
        [[0.6, 0.85, 0.6]], "plastic", wall=True, note="front-load washer",
    ),
    "utility_sink": _entry(
        [[0.6, 0.85, 0.5]], "ceramic", wall=True, note="deep utility sink",
    ),
    "ceiling_light": _entry(
        [[0.3, 0.12, 0.3]], "glass", note="centroid pendant, y = 2.5 m",
    ),
}

#: Placement order for each room type (``toilet`` is a distinct RoomType in TS).
ROOM_PLANS: dict[str, tuple[str, ...]] = {
    "bedroom": ("bed", "wardrobe", "dressing_table", "study_table"),
    "living": ("sofa", "tv_unit", "coffee_table"),
    "dining": ("dining_table", "storage_unit"),
    "kitchen": ("kitchen_counter", "refrigerator"),
    "bathroom": ("shower", "toilet", "washbasin", "bathroom_storage"),
    "toilet": ("toilet", "washbasin"),
    "utility": ("washing_machine", "utility_sink", "storage_unit"),
    "balcony": ("plant",),
    "porch": ("plant",),
    "hallway": ("storage_unit",),
    "store": ("storage_unit",),
    "unknown": ("storage_unit",),
}

# Items whose XZ footprint deliberately coincides with another item: rugs lie
# under furniture, and wall-mounted pieces sit above their supporting unit.
NON_FLOOR_BLOCKING = frozenset(
    {"rug", "television", "mirror", "sink", "stove", "ceiling_light"}
)


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------
def _as_point(value: Any) -> tuple[float, float] | None:
    try:
        x, z = float(value[0]), float(value[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    return (x, z) if math.isfinite(x) and math.isfinite(z) else None


def _as_polygon(points: Any) -> Polygon | None:
    coords: list[tuple[float, float]] = []
    for item in points or ():
        point = _as_point(item)
        if point is not None:
            coords.append(point)
    if len(coords) < 3:
        return None
    try:
        poly = Polygon(coords)
        if not poly.is_valid:
            poly = make_valid(poly)
        if isinstance(poly, Polygon):
            return poly if not poly.is_empty and poly.area > 1e-6 else None
        parts = [g for g in getattr(poly, "geoms", ()) if isinstance(g, Polygon) and g.area > 1e-6]
        return max(parts, key=lambda g: g.area) if parts else None
    except Exception:
        return None


def _rect(centre: Sequence[float], width: float, depth: float, yaw: float) -> Polygon:
    """Footprint of a local ``width x depth`` box rotated around world Y.

    Matches Three.js yaw: local +x -> (cos, -sin), local +z -> (sin, cos).
    """
    c, s = math.cos(yaw), math.sin(yaw)
    hw, hd = width / 2.0, depth / 2.0
    return Polygon(
        [
            (centre[0] + lx * c + lz * s, centre[1] - lx * s + lz * c)
            for lx, lz in ((-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd))
        ]
    )


def _yaw_for_direction(direction: Sequence[float]) -> float:
    """Yaw that maps local +x onto ``direction``."""
    return math.atan2(-direction[1], direction[0])


def _yaw_for_front(normal: Sequence[float]) -> float:
    """Yaw that maps local +z (the item front) onto ``normal``."""
    return math.atan2(normal[0], normal[1])


def _local_axes(yaw: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """World directions of local +x and local +z for ``yaw``."""
    return (math.cos(yaw), -math.sin(yaw)), (math.sin(yaw), math.cos(yaw))


def _wall_segment(wall: Any) -> tuple[tuple[float, float], tuple[float, float]] | None:
    if not isinstance(wall, dict):
        return None
    start, end = _as_point(wall.get("start")), _as_point(wall.get("end"))
    if start is None or end is None:
        return None
    return start, end


def _wall_direction(wall: Any) -> tuple[tuple[float, float], float] | None:
    segment = _wall_segment(wall)
    if segment is None:
        return None
    (ax, az), (bx, bz) = segment
    length = math.hypot(bx - ax, bz - az)
    if length < 1e-6:
        return None
    return ((bx - ax) / length, (bz - az) / length), length


def _toward_centroid(
    poly: Polygon, centre: Sequence[float], direction: Sequence[float]
) -> tuple[float, float]:
    """Perpendicular to ``direction`` that faces the room interior."""
    normal = (-direction[1], direction[0])
    target = poly.centroid
    if (target.x - centre[0]) * normal[0] + (target.y - centre[1]) * normal[1] < 0:
        normal = (-normal[0], -normal[1])
    return normal


# ---------------------------------------------------------------------------
# Door swing and window approach zones
# ---------------------------------------------------------------------------
def _door_zones_for_room(
    room: dict[str, Any],
    poly: Polygon,
    doors: Sequence[Any],
    walls_by_id: dict[str, Any],
) -> list[Polygon]:
    """Quarter-circle swing sectors plus a threshold strip for one room."""
    room_id = str(room.get("id", ""))
    room_doors = {str(d) for d in (room.get("doorIds") or ())}
    room_walls = {str(w) for w in (room.get("wallIds") or ())}
    zones: list[Polygon] = []

    for door in doors:
        if not isinstance(door, dict):
            continue
        door_id = str(door.get("id", ""))
        centre = _as_point(door.get("center"))
        if centre is None:
            continue
        belongs = door_id in room_doors
        wall_id = str(door.get("wallId", ""))
        if not belongs and wall_id not in room_walls:
            continue

        width = float(door.get("width") or 0.9)
        width = min(max(width, 0.6), 1.4)
        info = _wall_direction(walls_by_id.get(wall_id))
        direction = info[0] if info is not None else (1.0, 0.0)
        inward = _toward_centroid(poly, centre, direction)

        swing = str(door.get("swing", "in")).lower()
        # A door that opens *out* of its own room opens *into* a room that only
        # shares the wall; invert the side in that case.
        out_of_this_room = (swing == "out") if belongs else (swing != "out")
        if out_of_this_room:
            inward = (-inward[0], -inward[1])

        hinge = str(door.get("hinge", "left")).lower()
        hinge_sign = -1.0 if hinge != "right" else 1.0
        hinge_pt = (
            centre[0] + hinge_sign * direction[0] * width / 2.0,
            centre[1] + hinge_sign * direction[1] * width / 2.0,
        )
        # Closed leaf points from the hinge back across the opening.
        closed = (-hinge_sign * direction[0], -hinge_sign * direction[1])
        arc = [hinge_pt]
        steps = 12
        for i in range(steps + 1):
            angle = 0.5 * math.pi * i / steps
            ca, sa = math.cos(angle), math.sin(angle)
            vx = closed[0] * ca + inward[0] * sa
            vz = closed[1] * ca + inward[1] * sa
            arc.append((hinge_pt[0] + vx * width, hinge_pt[1] + vz * width))
        try:
            sector = Polygon(arc).buffer(DOOR_BUFFER_M)
            threshold = _rect(
                centre, width + 0.1, 0.18, _yaw_for_direction(direction)
            ).buffer(DOOR_BUFFER_M)
            if not sector.is_empty:
                zones.append(sector)
            zones.append(threshold)
        except Exception:
            continue
    return zones


def _window_zones_for_room(
    room: dict[str, Any],
    poly: Polygon,
    windows: Sequence[Any],
    walls_by_id: dict[str, Any],
) -> list[Polygon]:
    """Shallow floor-level strips in front of glazing, for tall furniture."""
    room_windows = {str(w) for w in (room.get("windowIds") or ())}
    room_walls = {str(w) for w in (room.get("wallIds") or ())}
    zones: list[Polygon] = []
    for window in windows:
        if not isinstance(window, dict):
            continue
        window_id = str(window.get("id", ""))
        wall_id = str(window.get("wallId", ""))
        if window_id not in room_windows and wall_id not in room_walls:
            continue
        centre = _as_point(window.get("center"))
        if centre is None:
            continue
        width = float(window.get("width") or 1.0)
        width = min(max(width, 0.4), 3.0)
        info = _wall_direction(walls_by_id.get(wall_id))
        direction = info[0] if info is not None else (1.0, 0.0)
        inward = _toward_centroid(poly, centre, direction)
        offset = WINDOW_ZONE_DEPTH_M / 2.0 + 0.02
        zones.append(
            _rect(
                (centre[0] + inward[0] * offset, centre[1] + inward[1] * offset),
                width + 0.12,
                WINDOW_ZONE_DEPTH_M,
                _yaw_for_direction(direction),
            )
        )
    return zones


# ---------------------------------------------------------------------------
# Internal records
# ---------------------------------------------------------------------------
@dataclass
class _Placed:
    item_type: str
    room_id: str
    centre: tuple[float, float]
    y: float
    rotation: float
    size: list[float]
    material: str
    confidence: float
    footprint: Polygon | None
    blocks_floor: bool
    index: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": f"{self.room_id}-{self.item_type}-{self.index}",
            "roomId": self.room_id,
            "type": self.item_type,
            "position": [self.centre[0], self.y, self.centre[1]],
            "rotation": self.rotation,
            "size": list(self.size),
            "material": self.material,
            "confidence": round(self.confidence, 3),
        }


@dataclass
class _RoomContext:
    room_id: str
    poly: Polygon
    area: float
    bounds: tuple[float, float, float, float]
    inner: Polygon
    dominant_yaw: float
    swing_zones: list[Polygon]
    window_zones: list[Polygon]
    placed: list[_Placed] = field(default_factory=list)
    occupied: list[Polygon] = field(default_factory=list)
    counters: dict[str, int] = field(default_factory=dict)

    def free_ratio(self) -> float:
        used = sum(fp.area for fp in self.occupied)
        return max(0.0, 1.0 - used / max(self.area, 1e-6))

    def next_index(self, item_type: str) -> int:
        value = self.counters.get(item_type, 0) + 1
        self.counters[item_type] = value
        return value


def _build_context(
    room: dict[str, Any],
    poly: Polygon,
    walls_by_id: dict[str, Any],
    doors: Sequence[Any],
    windows: Sequence[Any],
) -> _RoomContext | None:
    inner = poly.buffer(-WALL_CLEARANCE_M, join_style=2)
    if inner.is_empty or inner.area < 0.05:
        return None

    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for wall_id in room.get("wallIds") or ():
        segment = _wall_segment(walls_by_id.get(str(wall_id)))
        if segment is not None:
            segments.append(segment)
    if not segments:
        coords = list(poly.exterior.coords)
        segments = list(zip(coords[:-1], coords[1:]))
    if segments:
        longest = max(
            segments,
            key=lambda seg: math.hypot(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1]),
        )
        dx = longest[1][0] - longest[0][0]
        dz = longest[1][1] - longest[0][1]
        yaw = _yaw_for_direction((dx, dz)) if math.hypot(dx, dz) > 1e-6 else 0.0
    else:
        yaw = 0.0

    area = float(room.get("area") or poly.area)
    return _RoomContext(
        room_id=str(room.get("id", "room")),
        poly=poly,
        area=area,
        bounds=tuple(poly.bounds),
        inner=inner,
        dominant_yaw=yaw,
        swing_zones=_door_zones_for_room(room, poly, doors, walls_by_id),
        window_zones=_window_zones_for_room(room, poly, windows, walls_by_id),
    )


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------
def _wall_candidates(
    ctx: _RoomContext, width: float, depth: float
) -> Iterable[tuple[float, float, float, float]]:
    coords = list(ctx.poly.exterior.coords)
    for start, end in zip(coords[:-1], coords[1:]):
        length = math.hypot(end[0] - start[0], end[1] - start[1])
        if length < width + 0.16:
            continue
        dx = (end[0] - start[0]) / length
        dz = (end[1] - start[1]) / length
        nx, nz = -dz, dx
        mx, mz = (start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0
        if not ctx.poly.contains(Point(mx + nx * 0.03, mz + nz * 0.03)):
            nx, nz = -nx, -nz
        yaw = _yaw_for_front((nx, nz))
        offset = depth / 2.0 + WALL_CLEARANCE_M + 0.012
        first = width / 2.0 + 0.06
        last = length - width / 2.0 - 0.06
        if last < first:
            continue
        steps = max(1, int(round((last - first) / EDGE_STEP_M)))
        for i in range(steps + 1):
            t = first + (last - first) * i / steps
            cx = start[0] + dx * t + nx * offset
            cz = start[1] + dz * t + nz * offset
            centre_bias = 1.0 - abs(t - length / 2.0) / length
            priority = 5.0 + length * 0.1 + centre_bias
            yield cx, cz, yaw, priority


def _grid_candidates(
    ctx: _RoomContext,
) -> Iterable[tuple[float, float, float, float]]:
    minx, minz, maxx, maxz = ctx.bounds
    representative = ctx.poly.representative_point()
    diagonal = max(math.hypot(maxx - minx, maxz - minz), 1e-6)

    rotations: list[float] = []
    for k in range(4):
        yaw = ctx.dominant_yaw + k * 0.5 * math.pi
        yaw = (yaw + math.pi) % (2.0 * math.pi) - math.pi
        if not any(abs(yaw - existing) < 1e-6 for existing in rotations):
            rotations.append(yaw)

    points: list[tuple[float, float, float]] = [
        (representative.x, representative.y, 2.0),
        (ctx.poly.centroid.x, ctx.poly.centroid.y, 1.8),
    ]
    nx = min(MAX_GRID_PER_AXIS, max(2, int(math.ceil((maxx - minx) / GRID_STEP_M))))
    nz = min(MAX_GRID_PER_AXIS, max(2, int(math.ceil((maxz - minz) / GRID_STEP_M))))
    for i in range(nx + 1):
        x = minx + (maxx - minx) * i / nx
        for j in range(nz + 1):
            z = minz + (maxz - minz) * j / nz
            priority = 1.0 - min(
                1.0, math.hypot(x - representative.x, z - representative.y) / diagonal
            )
            points.append((x, z, priority))

    for x, z, priority in points:
        for yaw in rotations:
            yield x, z, yaw, priority


def _confidence(ctx: _RoomContext, footprint: Polygon, variant_index: int) -> float:
    distance = float(footprint.distance(ctx.poly.exterior))
    score = 0.70
    if distance <= 0.12:
        score += 0.10
    elif distance <= 0.45:
        score += 0.05
    if variant_index == 0:
        score += 0.04
    score += 0.04 * min(1.0, ctx.area / 18.0)
    if ctx.free_ratio() < 0.35:
        score -= 0.04
    return max(0.6, min(0.9, score))


def _place(
    ctx: _RoomContext,
    item_type: str,
    *,
    preferred: Sequence[tuple[Sequence[float], float]] = (),
    target: Sequence[float] | None = None,
    elevation: float | None = None,
    blocks_floor: bool | None = None,
) -> _Placed | None:
    """Place one item of ``item_type`` using deterministic wall/grid sampling."""
    spec = ITEM_LIBRARY[item_type]
    if not spec["essential"] and ctx.free_ratio() < OPTIONAL_FREE_AREA_RATIO:
        return None

    tall = bool(spec["tall"])
    # Every floor-standing item reserves its footprint, including optional
    # ones; ``essential`` only controls the overcrowding skip above.
    blocks = True if blocks_floor is None else blocks_floor
    for variant_index, size in enumerate(spec["sizes"]):
        width, height, depth = size
        candidates: list[tuple[float, float, float, float]] = []
        for centre, yaw in preferred:
            candidates.append((float(centre[0]), float(centre[1]), float(yaw), 100.0))
        candidates.extend(_wall_candidates(ctx, width, depth))
        candidates.extend(_grid_candidates(ctx))
        if target is not None:
            tx, tz = float(target[0]), float(target[1])
            candidates.sort(
                key=lambda c: -(c[3] - 1.5 * math.hypot(c[0] - tx, c[1] - tz))
            )
        else:
            candidates.sort(key=lambda c: -c[3])

        for cx, cz, yaw, priority in candidates:
            footprint = _rect((cx, cz), width, depth, yaw)
            if ctx.inner.is_empty or not ctx.inner.covers(footprint):
                continue
            if blocks:
                if any(
                    footprint.buffer(FURNITURE_GAP_M).intersects(other)
                    for other in ctx.occupied
                ):
                    continue
            if any(footprint.intersects(zone) for zone in ctx.swing_zones):
                continue
            if tall and any(footprint.intersects(zone) for zone in ctx.window_zones):
                continue

            y = float(elevation) if elevation is not None else height / 2.0
            placed = _Placed(
                item_type=item_type,
                room_id=ctx.room_id,
                centre=(cx, cz),
                y=y,
                rotation=yaw,
                size=list(size),
                material=str(spec["material"]),
                confidence=_confidence(ctx, footprint, variant_index),
                footprint=footprint,
                blocks_floor=blocks,
                index=ctx.next_index(item_type),
            )
            ctx.placed.append(placed)
            if blocks:
                ctx.occupied.append(footprint)
            # ``priority`` is deliberately consumed here: it keeps the sort
            # stable and documents that candidate order is a fit-quality signal.
            _ = priority
            return placed
    return None


# ---------------------------------------------------------------------------
# Room layouts
# ---------------------------------------------------------------------------
def _layout_bedroom(ctx: _RoomContext) -> None:
    bed = _place(ctx, "bed")
    if bed is not None:
        lx, _lz = _local_axes(bed.rotation)
        spacing = bed.size[0] / 2.0 + 0.45 / 2.0 + 0.06
        for sign in (-1.0, 1.0):
            point = (
                bed.centre[0] + sign * spacing * lx[0],
                bed.centre[1] + sign * spacing * lx[1],
            )
            _place(ctx, "nightstand", preferred=[(point, bed.rotation)])
    _place(ctx, "wardrobe")
    _place(ctx, "dressing_table")
    _place(ctx, "study_table")


def _layout_living(ctx: _RoomContext) -> None:
    sofa = _place(ctx, "sofa")
    _lx, front = _local_axes(sofa.rotation) if sofa is not None else ((1.0, 0.0), (0.0, 1.0))
    if sofa is not None:
        rug_point = (
            sofa.centre[0] + front[0] * (sofa.size[2] / 2.0 + 0.85),
            sofa.centre[1] + front[1] * (sofa.size[2] / 2.0 + 0.85),
        )
        _place(ctx, "rug", preferred=[(rug_point, sofa.rotation)], blocks_floor=False)
    target = (
        ctx.poly.centroid.x + front[0] * 1.5,
        ctx.poly.centroid.y + front[1] * 1.5,
    ) if sofa is not None else None
    tv = _place(ctx, "tv_unit", target=target)
    if tv is not None:
        _place(
            ctx, "television",
            preferred=[(tv.centre, tv.rotation)],
            blocks_floor=False,
            elevation=1.28,
        )
    if sofa is not None:
        table_point = (
            sofa.centre[0] + front[0] * (sofa.size[2] / 2.0 + 0.55),
            sofa.centre[1] + front[1] * (sofa.size[2] / 2.0 + 0.55),
        )
        _place(ctx, "coffee_table", preferred=[(table_point, sofa.rotation)], target=table_point)
    _place(ctx, "plant")
    _place(ctx, "plant")


def _layout_dining(ctx: _RoomContext) -> None:
    table = _place(ctx, "dining_table")
    if table is not None:
        lx, lz = _local_axes(table.rotation)
        half_w, half_d = table.size[0] / 2.0, table.size[2] / 2.0
        gap = 0.30
        six = ctx.area >= 16.0
        seats: list[tuple[tuple[float, float], float]] = []
        # Two seats on each long side, facing the table.
        x_offsets = (-half_w * 0.55, half_w * 0.55) if six else (0.0, 0.0)
        for xo in x_offsets:
            for sign in (-1.0, 1.0):
                fx, fz = -sign * lz[0], -sign * lz[1]
                point = (
                    table.centre[0] + xo * lx[0] + sign * (half_d + gap) * lz[0],
                    table.centre[1] + xo * lx[1] + sign * (half_d + gap) * lz[1],
                )
                seats.append((point, math.atan2(fx, fz)))
        # One seat at each short end.
        for sign in (-1.0, 1.0):
            fx, fz = -sign * lx[0], -sign * lx[1]
            point = (
                table.centre[0] + sign * (half_w + gap) * lx[0],
                table.centre[1] + sign * (half_w + gap) * lx[1],
            )
            seats.append((point, math.atan2(fx, fz)))
        for point, yaw in seats:
            _place(ctx, "dining_chair", preferred=[(point, yaw)])
    _place(ctx, "storage_unit")
    _place(ctx, "plant")


def _layout_kitchen(ctx: _RoomContext) -> None:
    counter = _place(ctx, "kitchen_counter")
    _place(ctx, "refrigerator")
    if counter is not None:
        lx, _lz = _local_axes(counter.rotation)
        span = max(0.15, counter.size[0] / 2.0 - 0.35)
        for item_type, fraction, elevation in (
            ("sink", -0.6, 0.92),
            ("stove", 0.6, 0.94),
        ):
            offset = span * fraction
            point = (
                counter.centre[0] + offset * lx[0],
                counter.centre[1] + offset * lx[1],
            )
            _place(
                ctx, item_type,
                preferred=[(point, counter.rotation)],
                blocks_floor=False,
                elevation=elevation,
            )
    else:
        _place(ctx, "sink")
        _place(ctx, "stove")


def _layout_bathroom(ctx: _RoomContext) -> None:
    _place(ctx, "shower")
    _place(ctx, "toilet")
    basin = _place(ctx, "washbasin")
    preferred = [(basin.centre, basin.rotation)] if basin is not None else ()
    _place(
        ctx, "mirror", preferred=preferred, blocks_floor=False, elevation=1.55
    )
    _place(ctx, "bathroom_storage")


def _layout_toilet(ctx: _RoomContext) -> None:
    _place(ctx, "toilet")
    basin = _place(ctx, "washbasin")
    preferred = [(basin.centre, basin.rotation)] if basin is not None else ()
    _place(
        ctx, "mirror", preferred=preferred, blocks_floor=False, elevation=1.55
    )


def _layout_utility(ctx: _RoomContext) -> None:
    _place(ctx, "washing_machine")
    _place(ctx, "utility_sink")
    _place(ctx, "storage_unit")


def _layout_balcony(ctx: _RoomContext) -> None:
    _place(ctx, "plant")
    if ctx.area >= 3.0 and ctx.free_ratio() > 0.75:
        _place(ctx, "dining_chair")  # compact outdoor seating
    _place(ctx, "plant")


def _layout_storage_only(ctx: _RoomContext) -> None:
    if ctx.area >= 2.5 and ctx.free_ratio() > 0.65:
        _place(ctx, "storage_unit")


_LAYOUTS = {
    "bedroom": _layout_bedroom,
    "living": _layout_living,
    "dining": _layout_dining,
    "kitchen": _layout_kitchen,
    "bathroom": _layout_bathroom,
    "toilet": _layout_toilet,
    "utility": _layout_utility,
    "balcony": _layout_balcony,
    "porch": _layout_balcony,
    "hallway": _layout_storage_only,
    "store": _layout_storage_only,
    "unknown": _layout_storage_only,
}


def _add_ceiling_light(ctx: _RoomContext, room: dict[str, Any]) -> None:
    centre = _as_point(room.get("centroid"))
    if centre is None or not ctx.poly.covers(Point(centre[0], centre[1])):
        point = ctx.poly.representative_point()
        centre = (point.x, point.y)
    spec = ITEM_LIBRARY["ceiling_light"]
    ctx.placed.append(
        _Placed(
            item_type="ceiling_light",
            room_id=ctx.room_id,
            centre=centre,
            y=CEILING_LIGHT_Y_M,
            rotation=0.0,
            size=list(spec["size"]),
            material=str(spec["material"]),
            confidence=0.85,
            footprint=None,
            blocks_floor=False,
            index=ctx.next_index("ceiling_light"),
        )
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def place_furniture(
    rooms: Sequence[Any],
    walls: Sequence[Any],
    doors: Sequence[Any],
    windows: Sequence[Any],
    warnings: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return ``FurnitureItem`` dicts for every furnishable room.

    ``warnings`` is appended to in place (when supplied) so the caller's
    diagnostics collect skipped-room reasons.
    """
    if warnings is None:
        warnings = []

    walls_by_id: dict[str, Any] = {}
    for wall in walls or ():
        if isinstance(wall, dict):
            walls_by_id[str(wall.get("id", ""))] = wall

    furniture: list[dict[str, Any]] = []
    for room in rooms or ():
        if not isinstance(room, dict):
            continue
        room_id = str(room.get("id", "room"))
        poly = _as_polygon(room.get("polygon"))
        if poly is None:
            warnings.append(f"{room_id}: invalid room polygon; furnishing skipped")
            continue
        area = float(room.get("area") or poly.area)
        if area < MIN_ROOM_AREA_M2 or poly.area < MIN_ROOM_AREA_M2:
            warnings.append(
                f"{room_id}: area {area:.2f} m2 below {MIN_ROOM_AREA_M2:.1f} m2; furnishing skipped"
            )
            continue

        ctx = _build_context(room, poly, walls_by_id, doors or (), windows or ())
        if ctx is None:
            warnings.append(f"{room_id}: no usable interior after wall clearance; furnishing skipped")
            continue

        kind = str(room.get("type", "unknown")).strip().lower()
        layout = _LAYOUTS.get(kind, _layout_storage_only)
        layout(ctx)
        if area >= CEILING_LIGHT_MIN_AREA_M2:
            _add_ceiling_light(ctx, room)

        furniture.extend(placed.to_dict() for placed in ctx.placed)
    return furniture


__all__ = ["ITEM_LIBRARY", "ROOM_PLANS", "place_furniture"]
