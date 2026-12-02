#!/usr/bin/env python3
"""Interior reconstruction and automatic furnishing for the local 3D engine.

The segmentation network only knows floor / wall / door / window. This module
turns those rasters into an architectural model (connected wall network, room
floors, ceilings, openings) and then furnishes every detected room with
procedural, correctly scaled furniture.

All geometry is produced in world metres:
    x = east/west       y = up       z = north/south

The scene is exported by :mod:`infer` as a single GLB.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import LineString, Point, Polygon, box as shapely_box
from shapely.ops import unary_union
from shapely.validation import make_valid
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------
WALL_HEIGHT_M = 2.8
WALL_TOP_M = 2.8
DOOR_HEIGHT_M = 2.08
WINDOW_SILL_M = 0.9
WINDOW_TOP_M = 2.2
CEILING_HEIGHT_M = 2.78
EXTERIOR_WALL_M = 0.18
INTERIOR_WALL_M = 0.13
FLOOR_THICKNESS_M = 0.03
ROOM_WALL_GAP_M = 0.045

# Room purpose colours used by the debug overlay.
ROOM_COLOURS = {
    "living": (224, 180, 120),
    "bedroom": (150, 178, 210),
    "kitchen": (170, 200, 150),
    "bathroom": (160, 200, 205),
    "dining": (215, 165, 165),
}


def _srgb(value: int) -> float:
    channel = value / 255.0
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def linear_rgba(colour: Sequence[int]) -> list[float]:
    r, g, b = colour[:3]
    alpha = (colour[3] if len(colour) > 3 else 255) / 255.0
    return [_srgb(int(r)), _srgb(int(g)), _srgb(int(b)), alpha]


def make_material(
    name: str,
    colour: Sequence[int],
    roughness: float = 0.7,
    metallic: float = 0.0,
    alpha: float = 1.0,
    emissive: Sequence[float] | None = None,
    texture: Image.Image | None = None,
    normal: Image.Image | None = None,
) -> PBRMaterial:
    rgba = linear_rgba(colour)
    rgba[3] = alpha
    kwargs: dict = {
        "name": name,
        "baseColorFactor": rgba,
        "metallicFactor": metallic,
        "roughnessFactor": roughness,
        "doubleSided": True,
    }
    if alpha < 1.0:
        kwargs["alphaMode"] = "BLEND"
    if emissive is not None:
        kwargs["emissiveFactor"] = list(emissive)
    if texture is not None:
        kwargs["baseColorTexture"] = texture
    if normal is not None:
        kwargs["normalTexture"] = normal
    return PBRMaterial(**kwargs)


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
class Materials:
    """Small shared palette. Reusing materials *and* textures keeps the GLB compact."""

    _WOOD_KEYS = frozenset({"oak", "oak_light", "walnut", "walnut_dark", "frame"})
    _FABRIC_KEYS = frozenset(
        {
            "fabric_cream", "fabric_grey", "fabric_blue", "fabric_rust",
            "fabric_green", "linen", "duvet", "duvet_accent", "pillow",
            "rug", "rug_border", "canvas",
        }
    )
    _PLASTER_KEYS = frozenset({"wall", "wall_cap", "skirting"})

    def __init__(self) -> None:
        self._cache: dict[str, PBRMaterial] = {}
        self._textures: dict[str, Image.Image] = {}
        self._plaster: tuple[Image.Image, Image.Image] | None = None

    def _texture(self, kind: str) -> Image.Image:
        texture = self._textures.get(kind)
        if texture is None:
            texture = (
                make_wood_grain_texture(17) if kind == "wood"
                else make_fabric_texture(41)
            )
            self._textures[kind] = texture
        return texture

    def _plaster_maps(self) -> tuple[Image.Image, Image.Image]:
        if self._plaster is None:
            self._plaster = make_plaster_texture(29)
        return self._plaster

    def get(self, key: str) -> PBRMaterial:
        m = self._cache.get(key)
        if m is not None:
            return m
        m = self._create(key)
        self._cache[key] = m
        return m

    def _create(self, key: str) -> PBRMaterial:
        table: dict[str, tuple] = {
            # walls / structure
            "wall": ((232, 226, 214), 0.93, 0.0, 1.0),
            "wall_cap": ((208, 201, 189), 0.95, 0.0, 1.0),
            "skirting": ((238, 235, 228), 0.7, 0.0, 1.0),
            "concrete": ((176, 171, 162), 0.96, 0.0, 1.0),
            # woods
            "oak": ((177, 128, 79), 0.62, 0.0, 1.0),
            "oak_light": ((205, 165, 116), 0.6, 0.0, 1.0),
            "walnut": ((96, 63, 42), 0.55, 0.0, 1.0),
            "walnut_dark": ((66, 43, 31), 0.58, 0.0, 1.0),
            "painted_white": ((238, 236, 231), 0.55, 0.0, 1.0),
            "painted_grey": ((188, 190, 190), 0.55, 0.0, 1.0),
            # fabrics
            "fabric_cream": ((216, 208, 193), 0.96, 0.0, 1.0),
            "fabric_grey": ((142, 145, 147), 0.97, 0.0, 1.0),
            "fabric_blue": ((80, 102, 122), 0.95, 0.0, 1.0),
            "fabric_rust": ((166, 94, 63), 0.95, 0.0, 1.0),
            "fabric_green": ((92, 110, 84), 0.95, 0.0, 1.0),
            "leather": ((105, 72, 51), 0.48, 0.0, 1.0),
            "linen": ((236, 232, 224), 0.96, 0.0, 1.0),
            "duvet": ((246, 244, 239), 0.98, 0.0, 1.0),
            "duvet_accent": ((176, 156, 130), 0.98, 0.0, 1.0),
            "pillow": ((250, 248, 244), 0.97, 0.0, 1.0),
            "rug": ((201, 188, 168), 0.99, 0.0, 1.0),
            "rug_border": ((167, 149, 124), 0.99, 0.0, 1.0),
            # kitchen / bath
            "counter": ((214, 210, 202), 0.34, 0.02, 1.0),
            "counter_dark": ((68, 70, 71), 0.3, 0.05, 1.0),
            "cabinet": ((236, 234, 228), 0.42, 0.0, 1.0),
            "cabinet_lower": ((150, 144, 134), 0.48, 0.0, 1.0),
            "steel": ((176, 180, 183), 0.26, 0.85, 1.0),
            "steel_dark": ((92, 95, 98), 0.3, 0.8, 1.0),
            "black": ((30, 31, 33), 0.45, 0.1, 1.0),
            "screen": ((18, 20, 24), 0.16, 0.2, 1.0),
            "ceramic": ((247, 247, 244), 0.18, 0.0, 1.0),
            "marble": ((226, 223, 216), 0.22, 0.0, 1.0),
            "mirror": ((214, 222, 226), 0.05, 1.0, 1.0),
            "glass": ((176, 205, 216), 0.06, 0.0, 0.28),
            "water": ((124, 176, 196), 0.1, 0.0, 0.55),
            "tile": ((205, 207, 203), 0.45, 0.0, 1.0),
            # decor
            "green": ((64, 104, 62), 0.85, 0.0, 1.0),
            "green_light": ((92, 130, 78), 0.85, 0.0, 1.0),
            "terracotta": ((164, 96, 66), 0.75, 0.0, 1.0),
            "brass": ((186, 148, 78), 0.32, 0.75, 1.0),
            "book_red": ((132, 58, 51), 0.8, 0.0, 1.0),
            "book_blue": ((52, 78, 106), 0.8, 0.0, 1.0),
            "book_green": ((78, 100, 66), 0.8, 0.0, 1.0),
            "lamp": ((252, 240, 212), 0.4, 0.0, 1.0),
            "lamp_shade": ((244, 226, 192), 0.75, 0.0, 1.0),
            "tv": ((22, 23, 26), 0.14, 0.3, 1.0),
            "frame": ((58, 44, 31), 0.55, 0.0, 1.0),
            "canvas": ((214, 198, 172), 0.9, 0.0, 1.0),
        }
        if key not in table:
            table[key] = ((200, 200, 200), 0.7, 0.0, 1.0)
        colour, roughness, metallic, alpha = table[key]
        if key == "glass":
            return make_material(key, colour, roughness, metallic, alpha=alpha)
        if key == "lamp":
            return make_material(
                key,
                colour,
                roughness,
                metallic,
                emissive=(1.0, 0.82, 0.58),
            )
        texture = None
        normal = None
        if key in self._WOOD_KEYS:
            texture = self._texture("wood")
        elif key in self._FABRIC_KEYS:
            texture = self._texture("fabric")
        elif key in self._PLASTER_KEYS:
            texture, normal = self._plaster_maps()
        return make_material(
            key, colour, roughness, metallic, alpha=alpha,
            texture=texture, normal=normal,
        )


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class WallEdge:
    start: np.ndarray
    end: np.ndarray
    normal: np.ndarray
    length: float

    @property
    def direction(self) -> np.ndarray:
        return (self.end - self.start) / max(self.length, 1e-9)

    @property
    def midpoint(self) -> np.ndarray:
        return (self.start + self.end) / 2.0


@dataclass
class Opening:
    kind: str  # "door" | "window"
    polygon: Polygon
    centre: np.ndarray
    axis: np.ndarray  # along the wall
    normal: np.ndarray
    length: float
    thickness: float
    rooms: list[int] = field(default_factory=list)


@dataclass
class Room:
    index: int
    kind: str
    polygon: Polygon
    area: float
    centroid: np.ndarray
    edges: list[WallEdge]
    doors: list[Opening] = field(default_factory=list)
    windows: list[Opening] = field(default_factory=list)
    zones: set[str] = field(default_factory=set)

    @property
    def interior(self) -> Polygon:
        shrunk = self.polygon.buffer(-ROOM_WALL_GAP_M, join_style=2)
        if shrunk.is_empty:
            return self.polygon
        return shrunk

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return self.polygon.bounds

    def debug_color(self) -> tuple[int, int, int]:
        return ROOM_COLOURS.get(self.kind, (200, 200, 200))


@dataclass
class ScenePart:
    mesh: trimesh.Trimesh
    material: PBRMaterial
    name: str


@dataclass
class Placement:
    name: str
    footprint: Polygon
    centre: np.ndarray
    yaw: float
    depth: float
    normal: np.ndarray | None = None
    wall_point: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Polygon helpers
# ---------------------------------------------------------------------------
def _world_polygon(points: np.ndarray) -> Polygon | None:
    pts = [(float(x), float(z)) for x, z in points]
    if len(pts) < 3:
        return None
    try:
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = make_valid(poly)
    except Exception:
        return None
    if isinstance(poly, Polygon):
        if poly.area <= 1e-4:
            return None
        return poly
    parts = [g for g in getattr(poly, "geoms", []) if isinstance(g, Polygon)]
    if not parts:
        return None
    return max(parts, key=lambda g: g.area)


def build_edges(polygon: Polygon) -> list[WallEdge]:
    coords = list(polygon.exterior.coords)
    edges: list[WallEdge] = []
    for a, b in zip(coords[:-1], coords[1:]):
        start = np.array(a, dtype=float)
        end = np.array(b, dtype=float)
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length < 0.55:
            continue
        direction = delta / length
        # Shapely exteriors are CCW; interior lies to the left of the edge.
        normal = np.array([-direction[1], direction[0]], dtype=float)
        edges.append(WallEdge(start, end, normal, length))
    return edges


def rect_polygon(centre: np.ndarray, width: float, depth: float, yaw: float) -> Polygon:
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for lx, lz in (
        (-width / 2, -depth / 2),
        (width / 2, -depth / 2),
        (width / 2, depth / 2),
        (-width / 2, depth / 2),
    ):
        pts.append(
            (
                float(centre[0] + lx * c + lz * s),
                float(centre[1] - lx * s + lz * c),
            )
        )
    return Polygon(pts)


def yaw_for_outward(x_axis: np.ndarray) -> float:
    """Yaw so local +x follows the given world XZ direction."""
    return math.atan2(-x_axis[1], x_axis[0])


def yaw_for_front(normal: np.ndarray) -> float:
    """Yaw so local +z points along the given world XZ direction."""
    return math.atan2(normal[0], normal[1])


def oriented_rect(polygon: Polygon) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    rect = polygon.minimum_rotated_rectangle
    coords = list(rect.exterior.coords)[:4]
    longest = 0.0
    axis = np.array([1.0, 0.0])
    for a, b in zip(coords, coords[1:] + coords[:1]):
        d = np.array(b) - np.array(a)
        length = float(np.linalg.norm(d))
        if length > longest:
            longest = length
            axis = d / max(length, 1e-9)
    centre = np.array(rect.centroid.coords[0])
    shortest = rect.area / max(longest, 1e-9)
    return centre, axis, np.array([-axis[1], axis[0]]), longest, shortest


def distance_to_wall(room: Room, polygon: Polygon) -> float:
    return float(polygon.distance(room.polygon.exterior))


# ---------------------------------------------------------------------------
# Room extraction
# ---------------------------------------------------------------------------
def _largest_component(binary: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (binary > 0).astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return np.zeros_like(binary, dtype=np.uint8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(np.argmax(areas)) + 1
    return (labels == largest).astype(np.uint8)


def _fill_wall_footprint(
    wall: np.ndarray, seal: np.ndarray | None = None
) -> np.ndarray:
    """Return the actual building envelope, not the plan's bounding box.

    Flood-filling the background from outside the drawing follows the exterior
    wall silhouette, including L-shaped wings, chamfers and recessed porches.
    Doors and windows are part of the exterior shell, so include their masks
    while sealing it; otherwise the fill leaks through a wide opening and
    labels the rooms on the far side as outdoors.
    """
    wall_binary = (wall > 0).astype(np.uint8)
    shell = wall_binary.copy()
    if seal is not None:
        shell = cv2.bitwise_or(shell, (seal > 0).astype(np.uint8))
    if not shell.any():
        return shell

    height, width = shell.shape
    bbox_area = max(1.0, float(height * width))
    # Remove tiny speckle before sealing the exterior; otherwise a distant
    # false-positive wall can become part of the envelope.
    num, components, stats, _ = cv2.connectedComponentsWithStats(shell, connectivity=8)
    cleaned = np.zeros_like(shell)
    for index in range(1, num):
        if stats[index, cv2.CC_STAT_AREA] >= 12:
            cleaned[components == index] = 1
    shell = cleaned
    if not shell.any():
        return shell

    ys, xs = np.where(wall_binary > 0)
    hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(
        np.column_stack([xs, ys]).astype(np.int32)
    ))))

    best: np.ndarray | None = None
    for radius in (3, 4, 5, 7, 9, 12, 16):
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)
        )
        sealed = cv2.dilate(shell, kernel)
        padded = np.pad(sealed, 8, mode="constant", constant_values=0)
        flood = padded.copy()
        flood_mask = np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), dtype=np.uint8)
        cv2.floodFill(flood, flood_mask, (0, 0), 2)
        inside = (flood != 2).astype(np.uint8)[8:-8, 8:-8]
        inside = cv2.erode(inside, kernel)
        inside = _largest_component(inside)
        if int(inside.sum()) < bbox_area * 0.10:
            continue

        # Only put the actual wall mask back, not the temporary ink/opening
        # seal. Otherwise dimension lines and furniture strokes become part of
        # the building footprint.
        candidate = cv2.bitwise_or(inside, wall_binary)
        candidate = cv2.morphologyEx(
            candidate, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        )
        candidate = _largest_component(candidate)
        area = int(candidate.sum())
        if area < bbox_area * 0.10 or area > bbox_area * 0.93:
            continue
        # A leak through one wing leaves only the enclosed rooms on the other
        # side. The real envelope occupies a substantial part of its convex
        # hull; a fragment does not.
        if area / hull_area < 0.55:
            continue
        best = candidate
        break

    if best is None:
        # Convex hull is a safer fallback than the full image bbox: it keeps
        # angled and L-shaped outlines while avoiding the paper margin.
        points = np.column_stack([xs, ys]).astype(np.int32)
        hull = cv2.convexHull(points)
        best = np.zeros_like(wall_binary)
        cv2.fillConvexPoly(best, hull, 1)

    # Put the wall thickness back and close one-pixel seams left by erosion.
    best = cv2.bitwise_or(best, wall_binary)
    best = cv2.morphologyEx(
        best, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )
    return _largest_component(best)


def _thin_walls(binary: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning for a clean one-pixel wall skeleton."""
    img = (binary > 0).astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            padded = np.pad(img, 1, mode="constant")
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]
            neighbours = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                m1 = (p2 * p4 * p6) == 0
                m2 = (p4 * p6 * p8) == 0
            else:
                m1 = (p2 * p4 * p8) == 0
                m2 = (p2 * p6 * p8) == 0
            remove = (
                (img == 1)
                & (neighbours >= 2)
                & (neighbours <= 6)
                & (transitions == 1)
                & m1
                & m2
            )
            if remove.any():
                img[remove] = 0
                changed = True
        if not changed:
            break
    return (img * 255).astype(np.uint8)


def _close_door_gaps(
    wall: np.ndarray,
    building: np.ndarray,
    max_gap_px: float,
) -> np.ndarray:
    """Bridge doorway gaps between wall endpoints with thin virtual closures."""
    skeleton = _thin_walls(wall)
    kernel = np.ones((3, 3), dtype=np.uint8)
    counts = cv2.filter2D((skeleton > 0).astype(np.uint8), -1, kernel, borderType=cv2.BORDER_CONSTANT)
    endpoints = np.argwhere((skeleton > 0) & (counts == 2))
    if len(endpoints) < 2:
        return wall.copy()

    # Collapse endpoint clusters that belong to the same wall tip.
    points: list[tuple[float, float]] = []
    for y, x in endpoints:
        if all((x - px) ** 2 + (y - py) ** 2 > 9 for px, py in points):
            points.append((float(x), float(y)))

    closures = wall.copy()
    used: set[int] = set()
    pairs: list[tuple[float, int, int]] = []
    for i, (x1, y1) in enumerate(points):
        for j in range(i + 1, len(points)):
            x2, y2 = points[j]
            distance = math.hypot(x2 - x1, y2 - y1)
            if distance < 3.0 or distance > max_gap_px:
                continue
            # The bridge must run through free interior space, not across the
            # outside of the building or back along a wall.
            samples = [
                (int(round(x1 + (x2 - x1) * t)), int(round(y1 + (y2 - y1) * t)))
                for t in (0.25, 0.5, 0.75)
            ]
            if any(
                not (0 <= px < building.shape[1] and 0 <= py < building.shape[0])
                or building[py, px] == 0
                or wall[py, px] > 0
                for px, py in samples
            ):
                continue
            pairs.append((distance, i, j))
    pairs.sort()
    bridge = max(2, int(round(max_gap_px * 0.08)))
    for _distance, i, j in pairs:
        if i in used or j in used:
            continue
        used.add(i)
        used.add(j)
        cv2.line(
            closures,
            (int(round(points[i][0])), int(round(points[i][1]))),
            (int(round(points[j][0])), int(round(points[j][1]))),
            255,
            bridge,
        )
    return closures


def _merge_wide_contacts(
    labels: np.ndarray,
    min_contact_px: float,
    max_area_px: float,
) -> np.ndarray:
    """Rejoin fragments that meet through a wide opening, not a doorway.

    Distance-transform splitting can cut a room at a counter or a freestanding
    fixture. Genuine rooms meet through doorways only (about 0.9 m), so any
    small pair sharing a much wider boundary is one room.
    """
    labels = labels.copy()
    for _ in range(8):
        areas = np.bincount(labels.ravel())
        contact: dict[tuple[int, int], int] = {}
        for first, second in (
            (labels[:, :-1], labels[:, 1:]),
            (labels[:-1, :], labels[1:, :]),
        ):
            mask = (first > 0) & (second > 0) & (first != second)
            if not mask.any():
                continue
            pairs = np.stack([first[mask], second[mask]], axis=1)
            for a, b in pairs:
                key = (int(min(a, b)), int(max(a, b)))
                contact[key] = contact.get(key, 0) + 1
        merged = False
        for (a, b), count in sorted(contact.items(), key=lambda item: -item[1]):
            if count < min_contact_px:
                continue
            if areas[a] > max_area_px or areas[b] > max_area_px:
                continue
            labels[labels == b] = a
            merged = True
            break
        if not merged:
            break

    used = [int(v) for v in np.unique(labels) if v > 0]
    remap = {old: new for new, old in enumerate(used, start=1)}
    result = np.zeros_like(labels)
    for old, new in remap.items():
        result[labels == old] = new
    return result


def _extract_room_masks(
    mask: np.ndarray,
    ink: np.ndarray,
    split_radius_px: float = 14.0,
    min_contact_px: float = 55.0,
    max_merge_area_px: float = 16000.0,
) -> tuple[list[np.ndarray], np.ndarray]:
    wall = ((mask == 1) * 255).astype(np.uint8)
    door = ((mask == 2) * 255).astype(np.uint8)
    window = ((mask == 3) * 255).astype(np.uint8)
    if wall.sum() == 0:
        return [], np.zeros_like(wall)
    wall_components = cv2.connectedComponents((wall > 0).astype(np.uint8))[0] - 1

    # Structural ink gives clean wall lines on hand-drawn plans; close the
    # hatching into solid bands and open away thin furniture strokes.
    ink_bin = ((ink < 80) * 255).astype(np.uint8)
    ink_closed = cv2.morphologyEx(
        ink_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    ink_walls = cv2.morphologyEx(
        ink_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    num, comp, stats, _ = cv2.connectedComponentsWithStats(ink_walls, connectivity=8)
    cleaned = np.zeros_like(ink_walls)
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        width = int(stats[i, cv2.CC_STAT_WIDTH])
        height = int(stats[i, cv2.CC_STAT_HEIGHT])
        aspect = max(width, height) / max(1, min(width, height))
        if area >= 40 and (aspect >= 2.0 or area >= 400):
            cleaned[comp == i] = 255
    ink_walls = cleaned
    if ink_walls.sum() < wall.sum() * 0.2:
        ink_walls = wall

    # The wall class is semantic, but small false positives on text, counters
    # and furniture are disconnected from the building's wall network. Doors
    # and windows bridge the gaps in that network; keeping only the largest
    # connected component after that closure removes the false positives while
    # retaining every real partition.
    shell = cv2.bitwise_or(wall, door)
    shell = cv2.bitwise_or(shell, window)
    shell = cv2.morphologyEx(
        shell, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    network = _largest_component(shell)
    if network.sum() < wall.sum() * 0.55:
        network = ink_walls
    network = cv2.morphologyEx(
        network,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    network = cv2.morphologyEx(
        network,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    barrier_wall = network

    # The model wall mask is used for the building envelope even when its
    # furniture false-positives make it unsuitable as a room barrier.
    shell = cv2.bitwise_or(cv2.bitwise_or(door, window), ink_walls)
    building = _fill_wall_footprint(wall, seal=shell)
    building = cv2.dilate(building, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    closed_wall = _close_door_gaps(
        barrier_wall, building, max_gap_px=float(split_radius_px) * 2.0
    )

    barrier = closed_wall.copy()
    barrier = cv2.bitwise_or(barrier, door)
    barrier = cv2.bitwise_or(barrier, window)
    barrier = cv2.dilate(barrier, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

    free = ((building > 0) & (barrier == 0)).astype(np.uint8)

    # Fill tiny holes in free space (furniture symbols etc.).
    free = cv2.morphologyEx(
        free, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )

    # Hand-drawn plans carry stair treads, radiators, labels and dimension
    # ticks that touch the wall network. They survive the normal opening but
    # are only a pixel or two thick. Prune those strokes when growing labels so
    # one room's floor can flow around its furniture; keep the full barrier for
    # seeding so genuine partitions still separate rooms.
    growth_free = free
    if wall_components >= 35:
        distance = cv2.distanceTransform(barrier, cv2.DIST_L2, 5)
        cores = ((barrier > 0) & (distance >= 2.2)).astype(np.uint8) * 255
        cores = cv2.dilate(
            cores, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        growth_barrier = cv2.bitwise_or(cores, door)
        growth_barrier = cv2.bitwise_or(growth_barrier, window)
        growth_free = ((building > 0) & (growth_barrier == 0)).astype(np.uint8)
        growth_free = cv2.morphologyEx(
            growth_free,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        )

    # Every enclosed free-space chamber is a room. Within a chamber, narrow
    # doorways create necks in the distance transform, so adding one seed per
    # deep core splits rooms that are connected through an open door while
    # keeping a genuinely open living space as a single room.
    split_barrier = closed_wall.copy()
    split_barrier = cv2.bitwise_or(split_barrier, door)
    split_barrier = cv2.bitwise_or(split_barrier, window)
    split_barrier = cv2.dilate(
        split_barrier, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )
    split_free = ((building > 0) & (split_barrier == 0)).astype(np.uint8)
    split_free = cv2.morphologyEx(
        split_free, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )
    split_dist = cv2.distanceTransform(split_free, cv2.DIST_L2, 5)

    count, chambers, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    min_chamber = max(64, int(free.size * 0.00035))
    seeds = np.zeros(free.shape, dtype=np.int32)
    next_label = 1
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < min_chamber:
            continue
        chamber = chambers == i
        dist = np.where(chamber, split_dist, 0.0)
        _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(dist)
        if max_val < 2.0:
            continue
        threshold = min(float(split_radius_px), max(2.0, max_val * 0.7))
        cores = (dist > threshold).astype(np.uint8)
        core_count, core_labels, core_stats, _ = cv2.connectedComponentsWithStats(
            cores, connectivity=8
        )
        points: list[tuple[int, int]] = []
        for k in range(1, core_count):
            if core_stats[k, cv2.CC_STAT_AREA] < 3:
                continue
            ys, xs = np.where(core_labels == k)
            if len(xs) == 0:
                continue
            deepest = int(np.argmax(dist[ys, xs]))
            points.append((int(xs[deepest]), int(ys[deepest])))
        points.sort(key=lambda p: -float(dist[p[1], p[0]]))
        chosen: list[tuple[int, int]] = []
        spacing = max(4.0, float(split_radius_px) * 0.55)
        for point in points:
            if all(
                math.hypot(point[0] - other[0], point[1] - other[1]) > spacing
                for other in chosen
            ):
                chosen.append(point)
        if not chosen:
            chosen = [max_loc]
        for x, y in chosen:
            seeds[y, x] = next_label
            next_label += 1

    if next_label == 1:
        return [], np.zeros(free.shape, dtype=np.int32)

    kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    labels = seeds
    for _ in range(1200):
        grown = cv2.dilate(labels.astype(np.float32), kernel).astype(np.int32)
        new = (labels == 0) & (growth_free > 0) & (grown > 0)
        if not new.any():
            break
        labels[new] = grown[new]

    labels = _merge_wide_contacts(labels, min_contact_px, max_merge_area_px)
    ids = [int(i) for i in np.unique(labels) if i > 0]
    masks = [((labels == i) * 255).astype(np.uint8) for i in ids]
    return masks, labels


def _rectilinearize(poly: Polygon, tolerance_degrees: float = 12.0) -> Polygon:
    """Snap near-horizontal/vertical room edges to the plan axes.

    CubiCasa and most architectural drawings are rectilinear. Segmentation
    contours have a one-pixel stair-step and the polygon simplifier turns those
    into slightly diagonal walls. Snapping edges that are already within a
    small angle of an axis makes interior walls parallel, rooms meet cleanly,
    and door widths measurable. Genuine diagonal/chamfered walls are left
    alone.
    """
    coords = list(poly.exterior.coords)[:-1]
    count = len(coords)
    if count < 4:
        return poly
    cleaned: list[tuple[float, float]] = []
    for x, y in coords:
        if not cleaned or math.hypot(x - cleaned[-1][0], y - cleaned[-1][1]) > 1e-4:
            cleaned.append((float(x), float(y)))
    if len(cleaned) >= 2 and math.hypot(
        cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]
    ) < 1e-4:
        cleaned.pop()
    coords = cleaned
    count = len(coords)
    if count < 4:
        return poly

    limit = math.tan(math.radians(tolerance_degrees))
    horizontal = [False] * count
    vertical = [False] * count
    for index, (x, y) in enumerate(coords):
        nx, ny = coords[(index + 1) % count]
        dx, dy = abs(nx - x), abs(ny - y)
        if dx > 1e-6 and dy <= dx * limit:
            horizontal[index] = True
        elif dy > 1e-6 and dx <= dy * limit:
            vertical[index] = True

    snapped: list[tuple[float, float]] = []
    for index, (x, y) in enumerate(coords):
        previous = (index - 1) % count
        next_index = (index + 1) % count
        nx, ny = coords[next_index]
        px, py = coords[previous]
        if horizontal[previous] or horizontal[index]:
            candidates_y = []
            if horizontal[previous]:
                candidates_y.append((py + y) / 2.0)
            if horizontal[index]:
                candidates_y.append((y + ny) / 2.0)
            y = sum(candidates_y) / len(candidates_y)
        if vertical[previous] or vertical[index]:
            candidates_x = []
            if vertical[previous]:
                candidates_x.append((px + x) / 2.0)
            if vertical[index]:
                candidates_x.append((x + nx) / 2.0)
            x = sum(candidates_x) / len(candidates_x)
        snapped.append((x, y))

    deduped: list[tuple[float, float]] = []
    for x, y in snapped:
        if not deduped or math.hypot(x - deduped[-1][0], y - deduped[-1][1]) > 1e-4:
            deduped.append((x, y))
    if len(deduped) >= 2 and math.hypot(
        deduped[0][0] - deduped[-1][0], deduped[0][1] - deduped[-1][1]
    ) < 1e-4:
        deduped.pop()
    if len(deduped) < 3:
        return poly
    try:
        candidate = Polygon(deduped)
        if not candidate.is_valid:
            repaired = make_valid(candidate)
            parts = [g for g in getattr(repaired, "geoms", []) if isinstance(g, Polygon)]
            if not parts:
                return poly
            candidate = max(parts, key=lambda g: g.area)
    except Exception:
        return poly
    if candidate.is_empty:
        return poly
    # Do not let a very noisy or narrow room collapse when snapped.
    ratio = candidate.area / max(poly.area, 1e-9)
    if ratio < 0.80 or ratio > 1.20:
        return poly
    return candidate


def _mask_to_world_polygon(
    room_mask: np.ndarray,
    to_world: Callable[[float, float], tuple[float, float]],
) -> Polygon | None:
    room_mask = cv2.morphologyEx(
        room_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    )
    room_mask = cv2.morphologyEx(
        room_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )
    contours, _ = cv2.findContours(room_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 120:
        return None
    approx = cv2.approxPolyDP(contour, 2.0, closed=True).reshape(-1, 2)
    pts = np.array([to_world(float(x), float(y)) for x, y in approx], dtype=float)
    poly = _world_polygon(pts)
    if poly is None:
        return None
    poly = poly.simplify(0.055, preserve_topology=True)
    if poly.is_empty or poly.area <= 1e-3:
        return None
    poly = _rectilinearize(poly)
    return poly


def classify_rooms(rooms: list[Room]) -> None:
    if not rooms:
        return
    ordered = sorted(rooms, key=lambda r: r.area, reverse=True)
    living = ordered[0]
    living.kind = "living"

    remaining = [r for r in ordered[1:]]
    if not remaining:
        living.zones.update({"kitchen", "dining"})
        return

    def adjacent(a: Room, b: Room) -> bool:
        return float(a.polygon.distance(b.polygon)) < 0.55 or bool(
            a.polygon.buffer(0.28).intersects(b.polygon)
        )

    kitchen: Room | None = None
    candidates = [r for r in remaining if adjacent(living, r) and r.area >= 5.0]
    if not candidates:
        candidates = [r for r in remaining if r.area >= 6.0]
    if candidates:
        kitchen = max(candidates, key=lambda r: r.area)
    if kitchen is not None and len(remaining) == 1 and kitchen.area < 4.2:
        kitchen = None
    if kitchen is not None:
        kitchen.kind = "kitchen"

    rest = [r for r in remaining if r is not kitchen]
    bathroom: Room | None = None
    if rest:
        bathroom = min(rest, key=lambda r: r.area)
        if bathroom.area > 11.0 and len(rest) > 1:
            bathroom = None
    if bathroom is not None:
        bathroom.kind = "bathroom"
    rest = [r for r in rest if r is not bathroom]

    if len(rooms) >= 5 and kitchen is not None:
        dining_candidates = [
            r for r in rest if r.area >= 8.0 and adjacent(r, kitchen)
        ]
        if dining_candidates:
            dining = max(dining_candidates, key=lambda r: r.area)
            dining.kind = "dining"
            rest = [r for r in rest if r is not dining]

    for room in rest:
        room.kind = "bedroom"

    if living.area >= 17.0 and not any(r.kind == "dining" for r in rooms):
        living.zones.add("dining")
    if kitchen is None:
        living.zones.add("kitchen")


def _infer_adjacency_doors(
    rooms: list[Room], existing: list[Opening]
) -> list[Opening]:
    """Place doorway openings on walls shared by two detected rooms.

    Many uploaded plans draw door swings as arcs, which the segmentation model
    does not classify as doors. Room boundaries still reveal the shared wall and
    its usable span, so we cut a standard 0.9 m doorway there and add a real
    frame/leaf in the geometry stage.
    """
    from shapely.geometry import LineString
    from shapely.ops import nearest_points

    pairs: list[tuple[float, int, int, np.ndarray, np.ndarray, float, float]] = []
    for i, first in enumerate(rooms):
        for j in range(i + 1, len(rooms)):
            second = rooms[j]
            best: tuple[float, np.ndarray, np.ndarray, float, float] | None = None
            for edge_a in first.edges:
                line_a = LineString([edge_a.start, edge_a.end])
                for edge_b in second.edges:
                    if abs(float(np.dot(edge_a.direction, edge_b.direction))) < 0.82:
                        continue
                    line_b = LineString([edge_b.start, edge_b.end])
                    distance = float(line_a.distance(line_b))
                    if distance > 0.55 or distance < 0.015:
                        continue
                    t0 = float(np.dot(edge_b.start - edge_a.start, edge_a.direction))
                    t1 = float(np.dot(edge_b.end - edge_a.start, edge_a.direction))
                    low = max(0.0, min(t0, t1))
                    high = min(edge_a.length, max(t0, t1))
                    overlap = high - low
                    if overlap < 1.0:
                        continue
                    score = overlap - distance * 1.4
                    if best is None or score > best[0]:
                        best = (score, edge_a.start.copy(), edge_a.direction.copy(), (low + high) / 2.0, distance)
            if best is not None:
                _score, start, direction, mid_t, distance = best
                pairs.append((distance, i, j, start, direction, mid_t, first.edges[0].length))

    pairs.sort(key=lambda item: (item[0], -item[6]))
    counts = [0] * len(rooms)
    found: list[Opening] = []
    for distance, i, j, start, direction, mid_t, _span in pairs:
        if counts[i] >= 2 or counts[j] >= 2:
            continue
        point_a = start + direction * mid_t
        # Snap the opening to the middle of the shared wall, then pull it into
        # the wall thickness so the wall cut has clean edges.
        other = rooms[j] if i < j else rooms[i]
        try:
            nearest = nearest_points(Point(float(point_a[0]), float(point_a[1])), other.polygon.exterior)[1]
        except Exception:
            continue
        point_b = np.array([nearest.x, nearest.y], dtype=float)
        centre = (point_a + point_b) / 2.0
        thickness = max(0.15, min(0.26, float(np.linalg.norm(point_b - point_a)) + 0.04))
        if any(float(np.linalg.norm(opening.centre - centre)) < 0.5 for opening in existing + found):
            continue
        door_poly = rect_polygon(centre, 0.92, thickness, yaw_for_outward(direction))
        normal = np.array([-direction[1], direction[0]], dtype=float)
        found.append(Opening("door", door_poly, centre, direction, normal, 0.92, thickness))
        counts[i] += 1
        counts[j] += 1

    # Guarantee every room has at least one doorway: connect isolated rooms to
    # their nearest neighbour using the same closest-point construction.
    if found:
        for index, room in enumerate(rooms):
            if counts[index] > 0:
                continue
            nearest_index = min(
                (k for k in range(len(rooms)) if k != index),
                key=lambda k: room.polygon.distance(rooms[k].polygon),
                default=None,
            )
            if nearest_index is None:
                continue
            other = rooms[nearest_index]
            distance = float(room.polygon.distance(other.polygon))
            if distance > 1.4:
                continue
            a, b = nearest_points(room.polygon.exterior, other.polygon.exterior)
            centre = np.array([(a.x + b.x) / 2.0, (a.y + b.y) / 2.0], dtype=float)
            axis = np.array([b.y - a.y, -(b.x - a.x)], dtype=float)
            if np.linalg.norm(axis) < 1e-6:
                continue
            axis = axis / np.linalg.norm(axis)
            door_poly = rect_polygon(centre, 0.92, 0.2, yaw_for_outward(axis))
            found.append(Opening("door", door_poly, centre, axis, np.array([-axis[1], axis[0]]), 0.92, 0.2))
            counts[index] += 1
    return found


def _infer_contact_doors(
    rooms: list[Room], existing: list[Opening]
) -> list[Opening]:
    """Recover doorways where two room labels touch through a wall gap.

    The segmentation model often misses door symbols on user-drawn plans. The
    free-space labels still meet at the opening, and the contact patch has a
    characteristic 0.6-1.6 m width. That is enough to place a real frame and
    cut a proper opening instead of leaving a fake wall.
    """
    found: list[Opening] = []
    for i, first in enumerate(rooms):
        for second in rooms[i + 1 :]:
            left = first.polygon.buffer(0.07, join_style=2)
            right = second.polygon.buffer(0.07, join_style=2)
            if not left.intersects(right):
                continue
            shared = left.intersection(right)
            if shared.is_empty or shared.area <= 0.005:
                continue
            centre, axis, normal, length, thickness = oriented_rect(shared)
            length -= 0.1
            if not (0.6 <= length <= 1.3):
                continue
            if thickness > 0.35 or shared.area / max(length * max(thickness, 0.01), 1e-6) < 0.35:
                continue
            if any(
                float(np.linalg.norm(opening.centre - centre)) < 0.6
                for opening in existing + found
            ):
                continue
            door_poly = rect_polygon(
                centre,
                length,
                max(0.14, min(0.24, thickness + 0.04)),
                yaw_for_outward(axis),
            )
            found.append(
                Opening(
                    "door",
                    door_poly,
                    centre,
                    axis,
                    normal,
                    length,
                    max(0.14, min(0.24, thickness + 0.04)),
                )
            )
    return found


def _cap_room_doors(
    rooms: list[Room], doors: list[Opening], max_per_room: int = 2
) -> list[Opening]:
    """Keep inferred doors from turning every shared wall into an opening.

    Contact and adjacency inference can find several plausible doorways per
    room. More than two leaves the room looking like a corridor and their
    walkway clearances also crowd out the furniture.
    """
    counts = [0] * len(rooms)
    kept: list[Opening] = []
    for opening in doors:
        nearby = [
            room.index
            for room in rooms
            if float(opening.polygon.distance(room.polygon)) < 0.55
        ]
        if nearby and any(counts[index] >= max_per_room for index in nearby):
            continue
        kept.append(opening)
        for index in nearby:
            counts[index] += 1
    return kept


def _associate_openings(
    rooms: list[Room], doors: list[Opening], windows: list[Opening]
) -> None:
    for opening in doors + windows:
        target: Room | None = None
        best = 1e9
        for room in rooms:
            distance = float(opening.polygon.distance(room.polygon))
            if distance < best:
                best = distance
                target = room
        if target is not None and best < 1.6:
            opening.rooms.append(target.index)
            if opening.kind == "door":
                target.doors.append(opening)
            else:
                target.windows.append(opening)
        # Doors and windows can serve two rooms.
        if opening.kind == "door":
            for room in rooms:
                if room.index in opening.rooms:
                    continue
                if float(opening.polygon.distance(room.polygon)) < 0.9:
                    opening.rooms.append(room.index)
                    room.doors.append(opening)


def extract_rooms(
    mask: np.ndarray,
    ink: np.ndarray,
    to_world: Callable[[float, float], tuple[float, float]],
    doors: list[Opening],
    windows: list[Opening],
    debug: bool = False,
    split_radius_px: float = 14.0,
    min_contact_px: float = 55.0,
    max_merge_area_px: float = 16000.0,
    faithful: bool = False,
) -> tuple[list[Room], np.ndarray | None]:
    masks, _labels = _extract_room_masks(
        mask, ink, split_radius_px, min_contact_px, max_merge_area_px
    )
    rooms: list[Room] = []

    for room_mask in masks:
        # Faithful mode keeps the traced contour exactly as drawn. The default
        # path rectilinearises walls onto a 12-degree grid and runs a heavier
        # simplification, both of which shift walls away from the blueprint.
        poly = (
            faithful_mask_polygon(room_mask, to_world)
            if faithful
            else _mask_to_world_polygon(room_mask, to_world)
        )
        if poly is None:
            continue
        minx, minz, maxx, maxz = poly.bounds
        width, depth = maxx - minx, maxz - minz
        if poly.area < 1.2 or min(width, depth) < 0.7:
            continue
        # L-shaped living/dining spaces are normal, so only reject truly
        # degenerate slivers. Using the oriented bounding rectangle here would
        # throw away large rooms that wrap around a hallway or stair.
        solidity = poly.area / max(_oriented_area(poly), 1e-6)
        if solidity < 0.12:
            continue
        if max(width, depth) / max(min(width, depth), 1e-6) > 6.0:
            continue
        centroid = np.array(poly.centroid.coords[0], dtype=float)
        rooms.append(
            Room(
                index=len(rooms),
                kind="unknown",
                polygon=poly,
                area=float(poly.area),
                centroid=centroid,
                edges=build_edges(poly),
            )
        )

    # Large rooms absorb tiny slivers that were split by furniture symbols.
    rooms.sort(key=lambda r: r.area, reverse=True)
    filtered: list[Room] = []
    for room in rooms:
        if any(
            room.polygon.distance(other.polygon) < 0.12
            and room.area < other.area * 0.22
            for other in rooms
            if other is not room
        ):
            continue
        filtered.append(room)
    for i, room in enumerate(filtered):
        room.index = i
    classify_rooms(filtered)
    if not faithful:
        # These helpers invent doors where rooms merely touch. Faithful mode
        # keeps only the openings the segmenter actually found in the drawing.
        doors.extend(_infer_contact_doors(filtered, doors))
        doors.extend(_infer_adjacency_doors(filtered, doors))
        doors = _cap_room_doors(filtered, doors, max_per_room=2)
    _associate_openings(filtered, doors, windows)

    overlay = None
    if debug:
        overlay = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
        overlay[:] = (38, 38, 38)
        for room in filtered:
            colour = np.array(room.debug_color(), dtype=np.uint8)
            mask_pts = []
            for x, z in room.polygon.exterior.coords:
                px, py = _invert_world(to_world, x, z)
                mask_pts.append([int(round(px)), int(round(py))])
            cv2.fillPoly(overlay, [np.array(mask_pts, dtype=np.int32)], colour.tolist())
            cv2.polylines(
                overlay,
                [np.array(mask_pts, dtype=np.int32)],
                True,
                (250, 250, 250),
                1,
            )
            mx = int(np.mean([p[0] for p in mask_pts]))
            my = int(np.mean([p[1] for p in mask_pts]))
            cv2.putText(
                overlay,
                room.kind.upper(),
                (mx - 30, my),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )
        for opening in doors:
            pts = np.array(
                [
                    [int(round(px)), int(round(py))]
                    for px, py in [
                        _invert_world(to_world, x, z)
                        for x, z in opening.polygon.exterior.coords
                    ]
                ],
                dtype=np.int32,
            )
            cv2.polylines(overlay, [pts], True, (80, 190, 255), 2)

    return filtered, overlay


def _oriented_area(poly: Polygon) -> float:
    rect = poly.minimum_rotated_rectangle
    return float(rect.area)


def _invert_world(
    to_world: Callable[[float, float], tuple[float, float]], x: float, z: float
) -> tuple[float, float]:
    # to_world is affine and monotonic in the two source axes. We recover the
    # mask coordinate from three known samples rather than passing a second
    # closure through the pipeline.
    ox, oz = to_world(0.0, 0.0)
    ax, az = to_world(1.0, 0.0)
    bx, bz = to_world(0.0, 1.0)
    det = (ax - ox) * (bz - oz) - (bx - ox) * (az - oz)
    if abs(det) < 1e-12:
        return 0.0, 0.0
    dx, dz = x - ox, z - oz
    u = (dx * (bz - oz) - (bx - ox) * dz) / det
    v = ((ax - ox) * dz - dx * (az - oz)) / det
    return u, v


# ---------------------------------------------------------------------------
# Opening extraction
# ---------------------------------------------------------------------------
def opening_from_polygon(kind: str, polygon: Polygon) -> Opening | None:
    if polygon.is_empty or polygon.area <= 1e-4:
        return None
    centre, axis, normal, length, thickness = oriented_rect(polygon)
    if length < 0.35 or thickness < 0.025:
        return None
    if length > 4.5:
        return None
    return Opening(kind, polygon, centre, axis, normal, length, thickness)


# ---------------------------------------------------------------------------
# Primitive helpers
# ---------------------------------------------------------------------------
def _transform(mesh: trimesh.Trimesh, yaw: float, centre: np.ndarray) -> trimesh.Trimesh:
    if abs(yaw) > 1e-9:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(yaw, [0.0, 1.0, 0.0]))
    mesh.apply_translation((float(centre[0]), 0.0, float(centre[1])))
    return mesh


def _box(width: float, height: float, depth: float, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=(width, height, depth))
    mesh.apply_translation((x, y, z))
    return mesh


def _cylinder(radius: float, height: float, x: float = 0.0, y: float = 0.0, z: float = 0.0, sections: int = 32) -> trimesh.Trimesh:
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1.0, 0.0, 0.0]))
    mesh.apply_translation((x, y, z))
    return mesh


def _sphere(radius: float, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> trimesh.Trimesh:
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    mesh.apply_translation((x, y, z))
    return mesh


def _cone(radius: float, height: float, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> trimesh.Trimesh:
    mesh = trimesh.creation.cone(radius=radius, height=height, sections=32)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1.0, 0.0, 0.0]))
    mesh.apply_translation((x, y, z))
    return mesh


def _rotated_box(width: float, height: float, depth: float, yaw_x: float = 0.0) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=(width, height, depth))
    if abs(yaw_x) > 1e-9:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(yaw_x, [0.0, 1.0, 0.0]))
    return mesh


def _rounded_box(
    width: float,
    height: float,
    depth: float,
    radius: float = 0.035,
    resolution: int = 4,
) -> trimesh.Trimesh:
    """A box with softly rounded corners in plan, centred on the origin.

    Upholstery and tabletops read far more like catalog furniture when their
    silhouette is not a perfect right angle. Extruding a buffered rectangle
    keeps the top/bottom faces flat (so cushions still stack cleanly) while
    giving every vertical corner a small, consistent radius.
    """
    r = max(1e-3, min(radius, width * 0.45, height * 0.45, depth * 0.45))
    footprint = shapely_box(
        -width / 2 + r, -depth / 2 + r, width / 2 - r, depth / 2 - r
    ).buffer(r, resolution=resolution)
    mesh = trimesh.creation.extrude_polygon(footprint, height=height)
    mesh.apply_transform(
        trimesh.transformations.rotation_matrix(-math.pi / 2.0, [1.0, 0.0, 0.0])
    )
    mesh.apply_translation((0.0, -height / 2.0, 0.0))
    return mesh


def _ensure_uvs(mesh: trimesh.Trimesh, material: PBRMaterial | None) -> trimesh.Trimesh:
    """Give a mesh planar per-face UVs so textured PBR materials sample correctly.

    trimesh primitives ship with flat vertex colours and no UVs. glTF samples a
    texture per *loop*, so the vertices are split first; a dominant-axis planar
    projection then maps every face onto the texture without stretching on the
    box-like surfaces that make up the furniture.
    """
    if material is None or getattr(material, "baseColorTexture", None) is None:
        return mesh
    uv = getattr(mesh.visual, "uv", None)
    if uv is not None and len(uv) == len(mesh.vertices):
        return mesh

    mesh = mesh.copy()
    mesh.unmerge_vertices()
    vertices = mesh.vertices
    normals = mesh.face_normals
    uv = np.zeros((len(vertices), 2), dtype=np.float32)
    for face_index, face in enumerate(mesh.faces):
        axis = int(np.argmax(np.abs(normals[face_index])))
        if axis == 0:
            u, v = vertices[face, 1], vertices[face, 2]
        elif axis == 1:
            u, v = vertices[face, 0], vertices[face, 2]
        else:
            u, v = vertices[face, 0], vertices[face, 1]
        # ~1.4 texture tiles per metre keeps grain/weave at a believable scale.
        uv[face, 0] = u * 1.4
        uv[face, 1] = v * 1.4
    mesh.visual = TextureVisuals(uv=uv, material=material)
    return mesh


# Furniture builders return lists of (mesh in local space, material key).
LocalPart = tuple[trimesh.Trimesh, str]


# ---------------------------------------------------------------------------
# Furniture builders (local: +x right, +y up, +z front)
# ---------------------------------------------------------------------------
def _placed_rounded(
    width: float,
    height: float,
    depth: float,
    radius: float,
    x: float,
    y: float,
    z: float,
) -> trimesh.Trimesh:
    mesh = _rounded_box(width, height, depth, radius)
    mesh.apply_translation((x, y, z))
    return mesh


def build_bed(width: float, depth: float) -> list[LocalPart]:
    parts: list[LocalPart] = []
    parts.append((_box(width, 0.28, depth, 0, 0.14, 0), "walnut"))
    parts.append((_placed_rounded(width - 0.12, 0.2, depth - 0.14, 0.045, 0, 0.38, 0.04), "linen"))
    parts.append((_placed_rounded(width, 0.92, 0.09, 0.035, 0, 0.5, -depth / 2 + 0.045), "fabric_grey"))
    parts.append((_placed_rounded(width - 0.16, 0.11, depth * 0.52, 0.05, 0, 0.53, depth * 0.16), "duvet"))
    parts.append((_placed_rounded(width - 0.16, 0.035, depth * 0.52, 0.016, 0, 0.59, depth * 0.16), "duvet_accent"))
    pillow_w = (width - 0.28) / 2
    for sign in (-1, 1):
        parts.append(
            (
                _placed_rounded(pillow_w, 0.15, 0.34, 0.045, sign * (pillow_w / 2 + 0.05), 0.56, -depth * 0.25),
                "pillow",
            )
        )
    # Throw blanket folded at the foot of the bed.
    parts.append((_placed_rounded(width - 0.2, 0.04, 0.42, 0.018, 0, 0.61, depth * 0.3), "fabric_rust"))
    return parts


def build_nightstand() -> list[LocalPart]:
    parts: list[LocalPart] = []
    parts.append((_box(0.46, 0.52, 0.42, 0, 0.26, 0), "oak"))
    parts.append((_box(0.4, 0.16, 0.02, 0, 0.36, 0.215), "painted_white"))
    parts.append((_box(0.4, 0.16, 0.02, 0, 0.16, 0.215), "painted_white"))
    parts.append((_cylinder(0.012, 0.04, 0, 0.36, 0.24), "brass"))
    parts.append((_cylinder(0.012, 0.04, 0, 0.16, 0.24), "brass"))
    parts.append((_cylinder(0.04, 0.19, 0.1, 0.62, 0), "brass"))
    parts.append((_cone(0.12, 0.16, 0.1, 0.75, 0), "lamp_shade"))
    return parts


def build_wardrobe(width: float, height: float = 2.2) -> list[LocalPart]:
    parts: list[LocalPart] = []
    depth = 0.6
    parts.append((_box(width, height, depth, 0, height / 2, 0), "painted_white"))
    parts.append((_box(width + 0.04, 0.06, depth + 0.03, 0, height + 0.03, 0), "oak"))
    for i in range(2):
        x = -width / 4 if i == 0 else width / 4
        parts.append((_box(width / 2 - 0.025, height - 0.08, 0.025, x, height / 2, depth / 2 + 0.013), "painted_white"))
        parts.append((_box(0.02, 0.28, 0.025, x + (0.05 if i == 0 else -0.05), height * 0.58, depth / 2 + 0.035), "steel_dark"))
    return parts


def build_dressing_table(width: float = 1.05) -> list[LocalPart]:
    parts: list[LocalPart] = []
    depth = 0.45
    parts.append((_box(width, 0.05, depth, 0, 0.75, 0), "oak_light"))
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append((_box(0.05, 0.75, 0.05, sx * (width / 2 - 0.05), 0.375, sz * (depth / 2 - 0.05)), "walnut"))
    parts.append((_box(width * 0.55, 0.62, 0.03, 0, 1.25, -depth / 2 + 0.02), "mirror"))
    parts.append((_box(width * 0.55 + 0.05, 0.68, 0.02, 0, 1.25, -depth / 2 + 0.035), "brass"))
    parts.append((_box(0.2, 0.16, 0.2, -width * 0.28, 0.86, 0), "ceramic"))
    return parts


def build_sofa(width: float, depth: float = 0.92) -> list[LocalPart]:
    parts: list[LocalPart] = []
    parts.append((_placed_rounded(width, 0.24, depth, 0.05, 0, 0.22, 0), "fabric_grey"))
    parts.append((_placed_rounded(width - 0.24, 0.16, depth - 0.18, 0.04, 0, 0.42, 0.04), "fabric_cream"))
    parts.append((_placed_rounded(width, 0.56, 0.2, 0.035, 0, 0.52, -depth / 2 + 0.1), "fabric_grey"))
    for sign in (-1, 1):
        parts.append((_placed_rounded(0.16, 0.5, depth, 0.035, sign * (width / 2 - 0.08), 0.42, 0), "fabric_grey"))
    # Seat cushion split.
    cushion = (width - 0.5) / 2
    for sign in (-1, 1):
        parts.append((_placed_rounded(cushion, 0.1, depth - 0.24, 0.035, sign * (cushion / 2 + 0.02), 0.49, 0.05), "fabric_cream"))
    # Stitch lines.
    parts.append((_box(width - 0.28, 0.012, 0.012, 0, 0.5, -depth / 2 + 0.205), "fabric_grey"))
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append((_cylinder(0.025, 0.12, sx * (width / 2 - 0.12), 0.06, sz * (depth / 2 - 0.12)), "walnut_dark"))
    # Cushions.
    for i, material in enumerate(("fabric_rust", "fabric_blue")):
        parts.append((_placed_rounded(0.34, 0.32, 0.09, 0.03, -width / 2 + 0.4 + i * 0.42, 0.66, -depth / 2 + 0.23), material))
    return parts


def build_coffee_table(width: float, depth: float) -> list[LocalPart]:
    parts: list[LocalPart] = []
    parts.append((_placed_rounded(width, 0.06, depth, 0.02, 0, 0.4, 0), "walnut"))
    parts.append((_box(width - 0.16, 0.04, depth - 0.16, 0, 0.2, 0), "walnut_dark"))
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append((_box(0.05, 0.38, 0.05, sx * (width / 2 - 0.08), 0.19, sz * (depth / 2 - 0.08)), "walnut_dark"))
    parts.append((_box(0.34, 0.07, 0.25, -width * 0.16, 0.47, 0), "book_red"))
    parts.append((_box(0.3, 0.05, 0.22, -width * 0.3, 0.54, 0.02), "book_blue"))
    parts.append((_cylinder(0.09, 0.07, width * 0.2, 0.47, 0), "brass"))
    parts.append((_sphere(0.1, width * 0.2, 0.53, 0), "green"))
    return parts


def build_tv_unit(width: float) -> list[LocalPart]:
    parts: list[LocalPart] = []
    depth = 0.44
    parts.append((_box(width, 0.42, depth, 0, 0.21, 0), "walnut"))
    parts.append((_box(width - 0.1, 0.015, depth - 0.06, 0, 0.43, 0), "walnut_dark"))
    parts.append((_box(width * 0.34, 0.34, 0.02, 0, 0.21, depth / 2 + 0.011), "painted_white"))
    parts.append((_box(width * 0.34, 0.012, 0.02, 0, 0.21, depth / 2 + 0.024), "brass"))
    tv_w = min(width * 0.78, 1.45)
    parts.append((_box(tv_w, tv_w * 0.56, 0.04, 0, 1.32, depth / 2 - 0.02), "tv"))
    parts.append((_box(tv_w * 0.92, tv_w * 0.5, 0.005, 0, 1.32, depth / 2 + 0.002), "screen"))
    parts.append((_box(0.3, 0.04, 0.18, 0, 0.65, depth / 2 - 0.02), "black"))
    parts.append((_box(0.06, 0.2, 0.06, 0, 0.53, depth / 2 - 0.02), "black"))
    return parts


def build_plant(size: float = 1.0) -> list[LocalPart]:
    parts: list[LocalPart] = []
    pot_r = 0.17 * size
    parts.append((_cylinder(pot_r, 0.32 * size, 0, 0.16 * size, 0, sections=16), "terracotta"))
    parts.append((_cylinder(pot_r * 1.05, 0.04 * size, 0, 0.32 * size, 0), "walnut_dark"))
    for i, (dx, dz, r) in enumerate(
        ((0, 0, 0.28), (0.18, 0.08, 0.2), (-0.16, 0.12, 0.22), (0.04, -0.18, 0.19), (-0.05, -0.1, 0.24))
    ):
        parts.append((_sphere(r * size, dx * size, (0.62 + 0.12 * (i % 2)) * size, dz * size), "green" if i % 2 == 0 else "green_light"))
        parts.append((_cylinder(0.012, 0.34 * size, dx * 0.4 * size, 0.44 * size, dz * 0.4 * size), "green"))
    return parts


def build_floor_lamp() -> list[LocalPart]:
    parts: list[LocalPart] = []
    parts.append((_cylinder(0.17, 0.03, 0, 0.015, 0), "black"))
    parts.append((_cylinder(0.018, 1.45, 0, 0.74, 0), "brass"))
    parts.append((_cone(0.2, 0.26, 0, 1.56, 0), "lamp_shade"))
    parts.append((_sphere(0.035, 0, 1.48, 0), "lamp"))
    return parts


def build_art(width: float = 0.95, height: float = 0.62) -> list[LocalPart]:
    parts: list[LocalPart] = []
    parts.append((_box(width, height, 0.035, 0, 0, 0), "frame"))
    parts.append((_box(width - 0.06, height - 0.06, 0.012, 0, 0, 0.022), "canvas"))
    parts.append((_box(width * 0.32, height * 0.34, 0.008, -width * 0.18, height * 0.18, 0.03), "fabric_rust"))
    parts.append((_box(width * 0.22, height * 0.48, 0.008, width * 0.22, -height * 0.1, 0.03), "fabric_blue"))
    return parts


def build_rug(width: float, depth: float) -> list[LocalPart]:
    parts: list[LocalPart] = []
    parts.append((_placed_rounded(width, 0.012, depth, 0.03, 0, 0.006, 0), "rug"))
    parts.append((_placed_rounded(width * 0.92, 0.004, depth * 0.92, 0.028, 0, 0.013, 0), "rug_border"))
    parts.append((_placed_rounded(width * 0.84, 0.002, depth * 0.84, 0.026, 0, 0.016, 0), "rug"))
    return parts


def build_dining_table(length: float, width: float) -> list[LocalPart]:
    parts: list[LocalPart] = []
    parts.append((_placed_rounded(length, 0.06, width, 0.025, 0, 0.75, 0), "oak"))
    parts.append((_box(length - 0.18, 0.02, width - 0.16, 0, 0.71, 0), "oak_light"))
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append((_box(0.07, 0.72, 0.07, sx * (length / 2 - 0.12), 0.36, sz * (width / 2 - 0.1)), "walnut"))
    parts.append((_box(length * 0.7, 0.04, width * 0.5, 0, 0.8, 0), "painted_white"))
    parts.append((_cylinder(0.1, 0.12, 0, 0.85, 0), "ceramic"))
    for i, (dx, dz) in enumerate(((0.14, 0.05), (-0.12, -0.06), (0.05, -0.12))):
        parts.append((_sphere(0.07, dx, 0.96, dz), "green" if i != 1 else "fabric_rust"))
    return parts


def build_chair() -> list[LocalPart]:
    parts: list[LocalPart] = []
    parts.append((_box(0.44, 0.05, 0.44, 0, 0.46, 0), "oak_light"))
    parts.append((_box(0.44, 0.5, 0.05, 0, 0.72, -0.2), "oak_light"))
    parts.append((_box(0.36, 0.24, 0.04, 0, 0.64, -0.17), "fabric_cream"))
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append((_box(0.04, 0.45, 0.04, sx * 0.18, 0.225, sz * 0.18), "walnut"))
    return parts


def build_kitchen_counter(length: float, with_sink: bool, with_stove: bool) -> list[LocalPart]:
    parts: list[LocalPart] = []
    depth = 0.62
    height = 0.9
    parts.append((_box(length, height - 0.1, depth - 0.04, 0, (height - 0.1) / 2 + 0.06, -0.02), "cabinet"))
    parts.append((_box(length, 0.07, depth, 0, height, 0), "counter"))
    parts.append((_box(length, 0.08, 0.03, 0, 0.04, depth / 2 - 0.015), "steel_dark"))
    door_w = min(0.6, length / max(2, int(length / 0.6)))
    count = max(2, int(length / 0.62))
    for i in range(count):
        x = -length / 2 + (i + 0.5) * (length / count)
        parts.append((_box(length / count - 0.035, height - 0.18, 0.02, x, (height - 0.1) / 2 + 0.05, depth / 2 - 0.045), "cabinet"))
        parts.append((_box(0.15, 0.02, 0.025, x, height - 0.18, depth / 2 - 0.03), "steel_dark"))

    if with_sink:
        sink_x = -length * 0.24
        parts.append((_box(0.62, 0.025, 0.44, sink_x, height + 0.04, 0.02), "steel"))
        parts.append((_box(0.54, 0.1, 0.36, sink_x, height + 0.005, 0.02), "steel_dark"))
        parts.append((_box(0.48, 0.03, 0.3, sink_x, height + 0.075, 0.02), "water"))
        parts.append((_cylinder(0.022, 0.24, sink_x + 0.22, height + 0.12, -0.15), "steel"))
        parts.append((_box(0.11, 0.03, 0.03, sink_x + 0.17, height + 0.24, -0.15), "steel"))
    if with_stove:
        stove_x = length * 0.26
        parts.append((_box(0.64, 0.03, 0.52, stove_x, height + 0.045, 0), "black"))
        for dx, dz in ((-0.15, -0.12), (0.15, -0.12), (-0.15, 0.12), (0.15, 0.12)):
            parts.append((_cylinder(0.075, 0.012, stove_x + dx, height + 0.064, dz, sections=20), "steel_dark"))
            parts.append((_cylinder(0.045, 0.006, stove_x + dx, height + 0.071, dz, sections=18), "black"))
        parts.append((_box(0.54, 0.02, 0.42, stove_x, height + 0.083, 0), "steel_dark"))
        # Chimney hood.
        parts.append((_box(0.62, 0.32, 0.46, stove_x, 1.7, -0.05), "steel"))
        parts.append((_box(0.58, 0.06, 0.4, stove_x, 1.87, -0.05), "steel_dark"))
        parts.append((_box(0.3, 0.62, 0.28, stove_x, 2.18, -0.12), "steel"))
        parts.append((_box(0.58, 0.05, 0.14, stove_x, 1.54, -0.26), "steel_dark"))
    return parts


def build_upper_cabinets(length: float) -> list[LocalPart]:
    parts: list[LocalPart] = []
    depth = 0.34
    height = 0.68
    y = 1.55 + height / 2
    count = max(1, int(length / 0.65))
    for i in range(count):
        w = length / count - 0.02
        x = -length / 2 + (i + 0.5) * (length / count)
        parts.append((_box(w, height, depth, x, y, 0), "painted_white"))
        parts.append((_box(w - 0.03, height - 0.04, 0.02, x, y, depth / 2 + 0.011), "cabinet"))
        parts.append((_box(0.02, 0.16, 0.02, x + w * 0.32, y - 0.16, depth / 2 + 0.026), "steel_dark"))
    parts.append((_box(length, 0.05, depth + 0.02, 0, 1.53, 0), "oak"))
    return parts


def build_fridge() -> list[LocalPart]:
    parts: list[LocalPart] = []
    parts.append((_box(0.72, 1.86, 0.68, 0, 0.93, 0), "steel"))
    parts.append((_box(0.68, 0.03, 0.02, 0, 1.22, 0.34), "steel_dark"))
    parts.append((_box(0.03, 0.46, 0.03, 0.26, 1.55, 0.355), "steel_dark"))
    parts.append((_box(0.03, 0.6, 0.03, 0.26, 0.7, 0.355), "steel_dark"))
    parts.append((_box(0.5, 0.02, 0.02, 0, 0.12, 0.345), "black"))
    return parts


def build_toilet() -> list[LocalPart]:
    parts: list[LocalPart] = []
    parts.append((_box(0.38, 0.52, 0.2, 0, 0.26, -0.22), "ceramic"))
    parts.append((_box(0.42, 0.05, 0.18, 0, 0.74, -0.22), "ceramic"))
    parts.append((_cylinder(0.21, 0.3, 0, 0.22, 0.03, sections=22), "ceramic"))
    bowl = _cylinder(0.18, 0.05, 0, 0.42, 0.05, sections=22)
    parts.append((bowl, "ceramic"))
    parts.append((_cylinder(0.15, 0.02, 0, 0.455, 0.05, sections=22), "water"))
    parts.append((_box(0.36, 0.02, 0.36, 0, 0.47, 0.04), "ceramic"))
    return parts


def build_vanity(width: float = 0.92) -> list[LocalPart]:
    parts: list[LocalPart] = []
    depth = 0.5
    parts.append((_box(width, 0.68, depth, 0, 0.42, 0), "oak"))
    parts.append((_box(width, 0.06, depth + 0.03, 0, 0.79, 0), "counter"))
    parts.append((_box(width * 0.5, 0.02, depth * 0.55, 0, 0.8, 0.02), "ceramic"))
    parts.append((_box(width * 0.4, 0.035, depth * 0.46, 0, 0.825, 0.02), "water"))
    parts.append((_cylinder(0.018, 0.2, 0, 0.9, -0.16), "steel"))
    parts.append((_box(0.08, 0.025, 0.03, 0, 1.0, -0.15), "steel"))
    parts.append((_box(width - 0.08, 0.05, 0.02, 0, 0.55, depth / 2 + 0.012), "brass"))
    return parts


def build_shower(size: float = 0.92) -> list[LocalPart]:
    parts: list[LocalPart] = []
    parts.append((_box(size, 0.06, size, 0, 0.03, 0), "marble"))
    parts.append((_box(size, 0.02, size, 0, 0.065, 0), "tile"))
    # Two glass panels; the back ones are against the wall.
    parts.append((_box(0.025, 2.0, size, size / 2, 1.0, 0), "glass"))
    parts.append((_box(size, 2.0, 0.025, 0, 1.0, size / 2), "glass"))
    parts.append((_cylinder(0.02, 2.0, size / 2, 1.0, size / 2), "steel"))
    parts.append((_cylinder(0.02, 2.0, -size / 2 + 0.02, 1.0, size / 2), "steel"))
    parts.append((_cylinder(0.02, 2.0, size / 2, 1.0, -size / 2 + 0.02), "steel"))
    parts.append((_box(0.34, 0.02, 0.03, size / 2, 2.0, size / 2), "steel"))
    parts.append((_cylinder(0.012, 0.3, size / 2 - 0.1, 2.16, size / 2), "steel"))
    parts.append((_cylinder(0.09, 0.025, size / 2 - 0.1, 2.3, size / 2), "steel_dark"))
    parts.append((_box(0.32, 0.02, 0.3, 0, 0.08, 0), "ceramic"))
    return parts


def build_basin_accessories() -> list[LocalPart]:
    parts: list[LocalPart] = []
    parts.append((_cylinder(0.035, 0.16, 0, 0.86, 0), "ceramic"))
    parts.append((_cylinder(0.008, 0.22, 0, 1.05, 0), "green"))
    parts.append((_box(0.35, 0.06, 0.24, 0.45, 0.84, 0), "painted_white"))
    parts.append((_box(0.22, 0.02, 0.02, 0.55, 1.42, 0.28), "steel"))
    return parts


def build_pendant() -> list[LocalPart]:
    parts: list[LocalPart] = []
    parts.append((_cylinder(0.008, 0.55, 0, 2.5, 0), "brass"))
    parts.append((_cone(0.24, 0.22, 0, 2.16, 0), "brass"))
    parts.append((_sphere(0.07, 0, 2.08, 0), "lamp"))
    return parts


def build_ceiling_light(radius: float = 0.22) -> list[LocalPart]:
    parts: list[LocalPart] = []
    parts.append((_cylinder(radius, 0.05, 0, CEILING_HEIGHT_M - 0.03, 0, sections=28), "painted_white"))
    parts.append((_cylinder(radius * 0.82, 0.02, 0, CEILING_HEIGHT_M - 0.063, 0, sections=28), "lamp"))
    parts.append((_cylinder(0.02, 0.14, 0, CEILING_HEIGHT_M - 0.11, 0), "brass"))
    return parts


def build_curtains(length: float, height: float = 2.32) -> list[LocalPart]:
    parts: list[LocalPart] = []
    panel = max(0.18, min(0.34, length * 0.2))
    for sign in (-1, 1):
        x = sign * (length / 2 + panel / 2 - 0.04)
        parts.append((_box(panel, height, 0.055, x, height / 2 + 0.12, 0), "fabric_cream"))
        # A few folds.
        for i in range(3):
            parts.append((_box(0.02, height - 0.1, 0.06, x - panel / 2 + (i + 1) * panel / 4, height / 2 + 0.12, 0.006), "fabric_grey"))
    parts.append((_cylinder(0.018, length + panel * 2, 0, 0.12 + height + 0.02, 0), "brass"))
    return parts


# ---------------------------------------------------------------------------
# Furnishing
# ---------------------------------------------------------------------------
class Furnisher:
    def __init__(self, rooms: list[Room], materials: Materials) -> None:
        self.rooms = rooms
        self.materials = materials
        self.parts: list[ScenePart] = []
        self.placed: list[Placement] = []
        self.rng = random.Random(7)

    # -- generic helpers ---------------------------------------------------
    def _emit(self, name: str, local_parts: Iterable[LocalPart], centre: np.ndarray, yaw: float) -> None:
        for index, (mesh, material_key) in enumerate(local_parts):
            if mesh.is_empty:
                continue
            material = self.materials.get(material_key)
            mesh = _ensure_uvs(mesh, material)
            _transform(mesh, yaw, centre)
            self.parts.append(
                ScenePart(
                    mesh=mesh,
                    material=material,
                    name=f"{name}-{material_key}-{index}",
                )
            )

    def _zone_for(
        self, room: Room, tall: bool, clearance_doors: float = 0.25
    ) -> Polygon:
        # Keep the full free floor up to the wall face. Furniture is offset by
        # 1-2 cm inside this zone, so tall pieces sit flush against the wall.
        # A modest door buffer keeps walkways clear without carving away a
        # large part of a small bedroom.
        zone = room.polygon.buffer(-0.012, join_style=2)
        if zone.is_empty:
            zone = room.polygon
        # In a compact real-world room a full walkway buffer can remove the
        # entire usable floor; keep a slimmer buffer there so a single bed or
        # small sofa still fits without obstructing the door leaf itself.
        door_buffer = min(clearance_doors, 0.12) if room.area < 8.0 else clearance_doors
        window_buffer = 0.12 if room.area < 8.0 else 0.3
        for opening in room.doors:
            zone = zone.difference(opening.polygon.buffer(door_buffer))
        if tall:
            for opening in room.windows:
                zone = zone.difference(opening.polygon.buffer(window_buffer))
        if zone.is_empty:
            zone = room.polygon.buffer(-0.012)
        return zone

    def _occupied(self, clearance: float = 0.1) -> list[Polygon]:
        result = []
        for placement in self.placed:
            result.append(placement.footprint.buffer(clearance))
        return result

    def _can_place(
        self,
        footprint: Polygon,
        zone: Polygon,
        clearance: float = 0.12,
        ignore_walkway: bool = False,
    ) -> bool:
        if not zone.buffer(0.004).contains(footprint):
            return False
        if ignore_walkway:
            return True
        for occupied in self._occupied(0.0):
            if footprint.buffer(clearance).intersects(occupied):
                return False
        return True

    def _place_on_wall(
        self,
        room: Room,
        name: str,
        width: float,
        depth: float,
        builder: Callable[[], list[LocalPart]],
        tall: bool = False,
        clearance: float = 0.14,
        skip_edges: set[int] | None = None,
        prefer_longest: bool = True,
        min_wall: float | None = None,
        edge_filter: Callable[[WallEdge], bool] | None = None,
    ) -> Placement | None:
        zone = self._zone_for(room, tall=tall)
        skip_edges = skip_edges or set()
        required = width + 0.14 if min_wall is None else min_wall
        best: tuple[float, Placement] | None = None

        for edge_index, edge in enumerate(room.edges):
            if edge_index in skip_edges or edge.length < required:
                continue
            if edge_filter is not None and not edge_filter(edge):
                continue
            steps = max(2, int((edge.length - width) / 0.22) + 1)
            for t in np.linspace(width / 2 + 0.09, edge.length - width / 2 - 0.09, steps):
                if edge.length - width < 0.18:
                    continue
                centre = edge.start + edge.direction * float(t) + edge.normal * (depth / 2 + 0.012)
                yaw = yaw_for_front(edge.normal)
                footprint = rect_polygon(centre, width, depth, yaw)
                if not self._can_place(footprint, zone, clearance):
                    continue
                score = (edge.length if prefer_longest else 0.0) - abs(t - edge.length / 2) * 0.05
                if best is None or score > best[0]:
                    placement = Placement(
                        name=name,
                        footprint=footprint,
                        centre=centre,
                        yaw=yaw,
                        depth=depth,
                        normal=edge.normal.copy(),
                        wall_point=edge.start + edge.direction * float(t),
                    )
                    best = (score, placement)

        if best is None:
            return None
        placement = best[1]
        self.placed.append(placement)
        self._emit(name, builder(), placement.centre, placement.yaw)
        return placement

    def _place_centre(
        self,
        room: Room,
        name: str,
        width: float,
        depth: float,
        builder: Callable[[], list[LocalPart]],
        yaw: float = 0.0,
        clearance: float = 0.2,
        target: np.ndarray | None = None,
        ignore_walkway: bool = False,
        tall: bool = False,
    ) -> Placement | None:
        zone = self._zone_for(room, tall=tall)
        minx, minz, maxx, maxz = zone.bounds
        candidates: list[np.ndarray] = []
        if target is not None:
            candidates.append(np.array(target, dtype=float))
        centroid = np.array(zone.centroid.coords[0], dtype=float)
        candidates.append(centroid)
        steps = 0.24
        x = minx + width / 2
        while x <= maxx - width / 2:
            z = minz + depth / 2
            while z <= maxz - depth / 2:
                candidates.append(np.array([x, z]))
                z += steps
            x += steps

        best: tuple[float, Placement] | None = None
        for centre in candidates:
            footprint = rect_polygon(centre, width, depth, yaw)
            if not self._can_place(footprint, zone, clearance, ignore_walkway):
                continue
            score = float(footprint.distance(room.polygon.exterior))
            if target is not None:
                score += 1.5 / (0.6 + float(np.linalg.norm(centre - target)))
            if best is None or score > best[0]:
                best = (
                    score,
                    Placement(name=name, footprint=footprint, centre=centre, yaw=yaw, depth=depth),
                )
        if best is None:
            return None
        placement = best[1]
        self.placed.append(placement)
        self._emit(name, builder(), placement.centre, placement.yaw)
        return placement

    def _add_art(self, room: Room, anchor: Placement, width: float = 0.95, height: float = 0.62, name: str = "art") -> None:
        if anchor.normal is None or anchor.wall_point is None:
            return
        centre = anchor.wall_point + anchor.normal * 0.035
        yaw = anchor.yaw
        # Build the art in local space then lift it to wall height.
        local: list[LocalPart] = []
        for mesh, key in build_art(width, height):
            mesh = mesh.copy()
            mesh.apply_translation((0.0, 1.48 + height / 2, 0.0))
            local.append((mesh, key))
        self._emit(f"{name}-{room.index}", local, centre, yaw)

    def _add_rug(self, room: Room, width: float, depth: float, centre: np.ndarray, yaw: float = 0.0, name: str = "rug") -> None:
        footprint = rect_polygon(centre, width, depth, yaw)
        shrunk = room.interior
        if not shrunk.buffer(0.01).contains(footprint):
            footprint = footprint.intersection(shrunk.buffer(-0.02))
            if footprint.is_empty:
                return
        self._emit(f"{name}-{room.index}", build_rug(width, depth), centre, yaw)

    def _add_ceiling_light(self, room: Room, at: np.ndarray | None = None) -> None:
        centre = np.array(room.polygon.representative_point().coords[0], dtype=float) if at is None else at
        self._emit(f"ceiling-light-{room.index}", build_ceiling_light(0.2 if room.kind != "living" else 0.26), centre, 0.0)

    def _add_pendant(self, room: Room, centre: np.ndarray) -> None:
        self._emit(f"pendant-{room.index}", build_pendant(), centre, 0.0)

    def _add_curtains(self, room: Room) -> None:
        for idx, opening in enumerate(room.windows):
            direction = room.centroid - opening.centre
            if np.linalg.norm(direction) < 1e-4:
                direction = opening.normal
            inward = direction - opening.axis * float(np.dot(direction, opening.axis))
            if np.linalg.norm(inward) < 1e-4:
                inward = opening.normal
            inward = inward / np.linalg.norm(inward)
            centre = opening.centre + inward * 0.08
            yaw = yaw_for_outward(opening.axis)
            local = build_curtains(opening.length)
            # Lift the whole curtain group to floor level.
            self._emit(f"curtain-{room.index}-{idx}", local, centre, yaw)

    def _find_corner_spot(self, room: Room, size: float = 0.55) -> np.ndarray | None:
        zone = self._zone_for(room, tall=True)
        minx, minz, maxx, maxz = zone.bounds
        candidates = []
        inset = size / 2 + 0.08
        for x in (minx + inset, maxx - inset):
            for z in (minz + inset, maxz - inset):
                candidates.append(np.array([x, z]))
        for centre in candidates:
            footprint = rect_polygon(centre, size, size, 0.0)
            if self._can_place(footprint, zone, 0.06):
                return centre
        return None

    # -- room layouts ------------------------------------------------------
    def furnish_living(self, room: Room) -> None:
        area = room.area
        width = 0.86 if area < 14 else 0.92
        sofa_len = min(2.5, max(1.55, room.polygon.bounds[2] - room.polygon.bounds[0] - 1.0))
        sofa = self._place_on_wall(
            room,
            "sofa",
            sofa_len,
            width,
            lambda: build_sofa(sofa_len, width),
            clearance=0.35,
            prefer_longest=True,
        )
        if sofa is None:
            sofa = self._place_centre(
                room,
                "sofa",
                sofa_len,
                width,
                lambda: build_sofa(sofa_len, width),
                clearance=0.2,
            )
        if sofa is None:
            # Small/awkward rooms still deserve a seating group. Use a compact
            # two-seater before giving up entirely.
            for compact_len, compact_w in ((1.35, 0.7), (1.1, 0.62)):
                sofa = self._place_centre(
                    room,
                    "sofa",
                    compact_len,
                    compact_w,
                    lambda length=compact_len, depth=compact_w: build_sofa(length, depth),
                    clearance=0.02,
                )
                if sofa is not None:
                    sofa_len, width = compact_len, compact_w
                    break
        if sofa is None:
            return

        # A centrally placed sofa has no wall normal yet. Face it away from the
        # nearest wall so the TV and coffee table still form a coherent group.
        if sofa.normal is None and room.edges:
            nearest = min(
                room.edges,
                key=lambda edge: float(
                    np.linalg.norm(sofa.centre - edge.midpoint)
                )
                - edge.length * 0.15,
            )
            sofa.normal = nearest.normal.copy()

        front = sofa.normal if sofa.normal is not None else np.array([0.0, 1.0])
        self._add_rug(
            room,
            min(sofa_len + 1.0, 3.4),
            2.2,
            sofa.centre + front * (sofa.depth / 2 + 1.0),
            sofa.yaw,
        )

        # TV unit on the wall the sofa faces, not an arbitrary side wall.
        tv_width = min(2.0, sofa_len * 0.8)
        sofa_normal = sofa.normal if sofa.normal is not None else np.array([0.0, 1.0])

        def tv_edge(edge: WallEdge) -> bool:
            return float(np.dot(edge.normal, -sofa_normal)) > 0.45

        tv = self._place_on_wall(
            room,
            "tv-unit",
            tv_width,
            0.44,
            lambda: build_tv_unit(tv_width),
            clearance=0.3,
            prefer_longest=True,
            edge_filter=tv_edge,
        )
        if tv is None:
            # Fall back to a TV unit that is not necessarily opposite.
            tv = self._place_on_wall(
                room,
                "tv-unit",
                1.5,
                0.44,
                lambda: build_tv_unit(1.5),
                clearance=0.08,
                prefer_longest=False,
            )
        if tv is None and room.edges:
            # Last resort: mount a compact TV on the wall opposite the sofa.
            edge = max(
                room.edges,
                key=lambda item: float(np.dot(item.normal, -sofa_normal))
                + item.length * 0.12,
            )
            placement_width = min(1.4, max(0.9, edge.length - 0.2))
            centre = edge.midpoint + edge.normal * 0.06
            self._emit(
                f"tv-unit-{room.index}",
                build_tv_unit(placement_width),
                centre,
                yaw_for_front(edge.normal),
            )
            tv = Placement(
                "tv-unit",
                rect_polygon(centre, placement_width, 0.44, yaw_for_front(edge.normal)),
                centre,
                yaw_for_front(edge.normal),
                0.44,
                normal=edge.normal.copy(),
                wall_point=edge.midpoint.copy(),
            )
            self.placed.append(tv)

        if tv is not None:
            direction = tv.centre - sofa.centre
            if float(np.linalg.norm(direction)) > 0.2:
                sofa.normal = direction / float(np.linalg.norm(direction))

        # Coffee table in front of the sofa.
        if sofa.normal is not None:
            table_depth = 0.62
            table_width = min(1.25, sofa_len * 0.55)
            table_centre = sofa.centre + sofa.normal * (sofa.depth / 2 + table_depth / 2 + 0.38)
            table_fp = rect_polygon(table_centre, table_width, table_depth, sofa.yaw)
            zone = self._zone_for(room, tall=False)
            if not self._can_place(table_fp, zone, 0.3):
                table_width = 0.8
                table_depth = 0.5
                table_centre = sofa.centre + sofa.normal * (sofa.depth / 2 + table_depth / 2 + 0.22)
                table_fp = rect_polygon(table_centre, table_width, table_depth, sofa.yaw)
            if not self._can_place(table_fp, zone, 0.18):
                # Keep the seating group readable even when a door buffer or
                # the TV footprint leaves no room for the nominal clearance.
                table_width = 0.8
                table_depth = 0.5
                table_centre = sofa.centre + sofa.normal * (sofa.depth / 2 + table_depth / 2 + 0.2)
                table_fp = rect_polygon(table_centre, table_width, table_depth, sofa.yaw)
            if room.polygon.buffer(0.01).contains(table_fp):
                self.placed.append(Placement("coffee-table", table_fp, table_centre, sofa.yaw, table_depth))
                self._emit(f"coffee-table-{room.index}", build_coffee_table(table_width, table_depth), table_centre, sofa.yaw)

        self._add_art(room, sofa, width=0.9, height=0.58, name="art-sofa")

        # Dining zone in an open-plan living room.
        if "dining" in room.zones or area >= 24:
            table_len = 1.6 if area >= 26 else 1.3
            table_w = 0.88 if area >= 26 else 0.8
            dining_centre = sofa.centre + (sofa.normal if sofa.normal is not None else np.array([0.0, 1.0])) * (sofa.depth / 2 + 2.6)
            dining = self._place_centre(
                room,
                "dining-table",
                table_len,
                table_w,
                lambda: build_dining_table(table_len, table_w),
                clearance=0.7,
                target=dining_centre,
            )
            if dining is not None:
                self._add_dining_chairs(room, dining, table_len, table_w, count=4 if area < 30 else 6)
                self._add_pendant(room, dining.centre)

        # Corners: plant and floor lamp.
        corner = self._find_corner_spot(room, 0.6)
        if corner is not None:
            self.placed.append(Placement("plant", rect_polygon(corner, 0.5, 0.5, 0.0), corner, 0.0, 0.5))
            self._emit(f"plant-{room.index}", build_plant(1.0), corner, 0.0)
        corner = self._find_corner_spot(room, 0.5)
        if corner is not None:
            self._emit(f"floor-lamp-{room.index}", build_floor_lamp(), corner, 0.0)

        if "kitchen" in room.zones:
            self._furnish_kitchen_zone(room)

        self._add_curtains(room)
        self._add_ceiling_light(room)
        if room.area > 20:
            self._add_ceiling_light(room, at=room.centroid + np.array([1.3, 0.0]))
            self._add_ceiling_light(room, at=room.centroid + np.array([-1.3, 0.0]))

    def _furnish_kitchen_zone(self, room: Room) -> None:
        wall_span = max(room.polygon.bounds[2] - room.polygon.bounds[0], room.polygon.bounds[3] - room.polygon.bounds[1])
        length = min(2.6, max(1.6, wall_span * 0.5))
        counter = self._place_on_wall(
            room,
            "kitchen-run",
            length,
            0.62,
            lambda: build_kitchen_counter(length, True, True),
            clearance=0.2,
            prefer_longest=True,
        )
        if counter is not None:
            self._emit(f"upper-cabinets-{room.index}", build_upper_cabinets(length * 0.85), counter.centre, counter.yaw)
            fridge_spot = counter.centre + np.array(
                [-math.sin(counter.yaw) * (length / 2 + 0.45), -math.cos(counter.yaw) * (length / 2 + 0.45)]
            )
            fridge_fp = rect_polygon(fridge_spot, 0.74, 0.7, counter.yaw)
            zone = self._zone_for(room, tall=True)
            if self._can_place(fridge_fp, zone, 0.08):
                self.placed.append(Placement("fridge", fridge_fp, fridge_spot, counter.yaw, 0.7))
                self._emit(f"fridge-{room.index}", build_fridge(), fridge_spot, counter.yaw + math.pi)

    def furnish_kitchen(self, room: Room) -> None:
        minx, minz, maxx, maxz = room.polygon.bounds
        longest = max(maxx - minx, maxz - minz)
        length = min(3.1, max(1.8, longest * 0.62))
        counter = self._place_on_wall(
            room,
            "kitchen-counter",
            length,
            0.62,
            lambda: build_kitchen_counter(length, True, True),
            clearance=0.18,
            prefer_longest=True,
        )
        if counter is None:
            return
        self._emit(f"upper-cabinets-{room.index}", build_upper_cabinets(length * 0.8), counter.centre, counter.yaw)

        # Fridge tucked at one end of the run.
        zone = self._zone_for(room, tall=True)
        fridge_placed = False
        for sign in (1, -1):
            end = counter.centre + np.array(
                [
                    math.cos(counter.yaw) * sign * (length / 2 + 0.55),
                    -math.sin(counter.yaw) * sign * (length / 2 + 0.55),
                ]
            )
            fridge_fp = rect_polygon(end, 0.76, 0.7, counter.yaw)
            if self._can_place(fridge_fp, zone, 0.05):
                self.placed.append(Placement("fridge", fridge_fp, end, counter.yaw, 0.7))
                self._emit(f"fridge-{room.index}", build_fridge(), end, counter.yaw + math.pi)
                fridge_placed = True
                break
        if not fridge_placed:
            # Put the fridge against the farthest unused wall span.
            self._place_on_wall(
                room,
                "fridge",
                0.76,
                0.7,
                build_fridge,
                tall=True,
                clearance=0.06,
                prefer_longest=False,
            )

        # A short return counter on a perpendicular wall for larger kitchens.
        if room.area >= 8.5:
            width = min(1.8, (maxx - minx) * 0.45)
            self._place_on_wall(
                room,
                "kitchen-return",
                width,
                0.62,
                lambda: build_kitchen_counter(width, False, False),
                clearance=0.12,
                prefer_longest=True,
            )
        self._add_ceiling_light(room)
        self._add_curtains(room)

    def furnish_bedroom(self, room: Room) -> None:
        area = room.area
        bed_w = 1.7 if area >= 12 else (1.5 if area >= 9 else 1.25)
        bed_d = 2.05 if area >= 9 else 1.9
        bed = self._place_on_wall(
            room,
            "bed",
            bed_w,
            bed_d,
            lambda: build_bed(bed_w, bed_d),
            tall=True,
            clearance=0.42,
            prefer_longest=True,
        )
        if bed is None:
            bed = self._place_centre(
                room,
                "bed",
                bed_w,
                bed_d,
                lambda: build_bed(bed_w, bed_d),
                clearance=0.3,
            )
        if bed is None:
            # L-shaped and angled rooms often reject an axis-aligned bed even
            # though a rotated one fits. Try the other orientation and then a
            # compact single bed before leaving the room empty.
            options = [(bed_w, bed_d), (min(1.15, bed_w), bed_d), (0.95, 1.9)]
            for candidate_w, candidate_d in options:
                for yaw in (math.pi / 2, 0.0):
                    bed = self._place_centre(
                        room,
                        "bed",
                        candidate_w,
                        candidate_d,
                        lambda w=candidate_w, d=candidate_d: build_bed(w, d),
                        clearance=0.1,
                        yaw=yaw,
                    )
                    if bed is not None:
                        bed_w, bed_d = candidate_w, candidate_d
                        break
                if bed is not None:
                    break
        if bed is None:
            for candidate_w, candidate_d in ((0.9, 1.75), (0.8, 1.6)):
                for yaw in (math.pi / 2, 0.0):
                    bed = self._place_centre(
                        room,
                        "bed",
                        candidate_w,
                        candidate_d,
                        lambda w=candidate_w, d=candidate_d: build_bed(w, d),
                        clearance=0.0,
                        yaw=yaw,
                    )
                    if bed is not None:
                        bed_w, bed_d = candidate_w, candidate_d
                        break
                if bed is not None:
                    break
        if bed is None:
            return

        if bed.normal is not None:
            normal = bed.normal
            along = np.array([normal[1], -normal[0]])
            # Nightstands on both sides of the headboard.
            for sign in (-1, 1):
                offset = along * sign * (bed_w / 2 + 0.27)
                centre = bed.centre + offset - normal * (bed_d / 2 - 0.24)
                footprint = rect_polygon(centre, 0.48, 0.44, bed.yaw)
                zone = self._zone_for(room, tall=False)
                if self._can_place(footprint, zone, 0.02):
                    self.placed.append(Placement("nightstand", footprint, centre, bed.yaw, 0.44))
                    self._emit(f"nightstand-{room.index}-{sign}", build_nightstand(), centre, bed.yaw)

            self._add_rug(room, bed_w + 0.9, bed_d + 0.4, bed.centre + normal * (bed_d / 2 + 0.1), bed.yaw)
            self._add_art(room, bed, width=1.0, height=0.55, name="headboard-art")
            self._add_curtains(room)

        # Wardrobe on a different wall.
        wardrobe_w = min(2.2, max(1.1, (room.polygon.bounds[2] - room.polygon.bounds[0]) * 0.55))
        self._place_on_wall(
            room,
            "wardrobe",
            wardrobe_w,
            0.6,
            lambda: build_wardrobe(wardrobe_w),
            tall=True,
            clearance=0.12,
            prefer_longest=True,
        )

        if room.area >= 8.5:
            self._place_on_wall(
                room,
                "dressing-table",
                1.05,
                0.46,
                build_dressing_table,
                tall=True,
                clearance=0.1,
                prefer_longest=False,
            )

        corner = self._find_corner_spot(room, 0.5)
        if corner is not None:
            self.placed.append(Placement("plant", rect_polygon(corner, 0.45, 0.45, 0.0), corner, 0.0, 0.45))
            self._emit(f"plant-{room.index}", build_plant(0.85), corner, 0.0)

        self._add_ceiling_light(room)

    def furnish_dining(self, room: Room) -> None:
        length = 1.65 if room.area >= 12 else 1.35
        width = 0.9 if room.area >= 12 else 0.8
        table = self._place_centre(
            room,
            "dining-table",
            length,
            width,
            lambda: build_dining_table(length, width),
            clearance=0.62,
        )
        if table is None:
            return
        count = 6 if room.area >= 13 else 4
        self._add_dining_chairs(room, table, length, width, count=count)
        self._add_pendant(room, table.centre)
        self._add_rug(room, length + 1.0, width + 1.0, table.centre, table.yaw)
        corner = self._find_corner_spot(room, 0.5)
        if corner is not None:
            self.placed.append(Placement("plant", rect_polygon(corner, 0.4, 0.4, 0.0), corner, 0.0, 0.4))
            self._emit(f"plant-{room.index}", build_plant(0.8), corner, 0.0)
        self._add_curtains(room)
        self._add_ceiling_light(room)

    def _add_dining_chairs(self, room: Room, table: Placement, length: float, width: float, count: int) -> None:
        zone = self._zone_for(room, tall=False)
        positions: list[tuple[np.ndarray, float]] = []
        if count >= 6:
            for sign in (-1, 1):
                for side in (-1, 1):
                    p = table.centre + np.array(
                        [
                            math.cos(table.yaw) * (length * 0.28) + side * math.sin(table.yaw) * (width / 2 + 0.34),
                            -math.sin(table.yaw) * (length * 0.28) + side * math.cos(table.yaw) * (width / 2 + 0.34),
                        ]
                    )
                    yaw = table.yaw + (math.pi if side < 0 else 0.0)
                    positions.append((p, yaw))
            for sign in (-1, 1):
                p = table.centre + np.array(
                    [
                        math.cos(table.yaw) * sign * (length / 2 + 0.32),
                        -math.sin(table.yaw) * sign * (length / 2 + 0.32),
                    ]
                )
                yaw = table.yaw + (math.pi / 2 if sign < 0 else -math.pi / 2)
                positions.append((p, yaw))
        else:
            for sign in (-1, 1):
                for side in (-1, 1):
                    p = table.centre + np.array(
                        [
                            math.cos(table.yaw) * (length * 0.26) + side * math.sin(table.yaw) * (width / 2 + 0.33),
                            -math.sin(table.yaw) * (length * 0.26) + side * math.cos(table.yaw) * (width / 2 + 0.33),
                        ]
                    )
                    yaw = table.yaw + (math.pi if side < 0 else 0.0)
                    positions.append((p, yaw))

        for index, (centre, yaw) in enumerate(positions):
            footprint = rect_polygon(centre, 0.46, 0.48, yaw)
            if not zone.buffer(0.01).contains(footprint):
                continue
            if any(
                footprint.intersects(p.footprint.buffer(0.02))
                for p in self.placed
                if p.name != "dining-table"
            ):
                continue
            self._emit(f"dining-chair-{room.index}-{index}", build_chair(), centre, yaw)

    def furnish_bathroom(self, room: Room) -> None:
        zone = self._zone_for(room, tall=True)
        toilet = self._place_on_wall(
            room,
            "toilet",
            0.42,
            0.7,
            build_toilet,
            tall=True,
            clearance=0.2,
            prefer_longest=False,
        )
        small_w = min(0.9, max(0.65, (room.polygon.bounds[2] - room.polygon.bounds[0]) * 0.45))
        vanity = self._place_on_wall(
            room,
            "vanity",
            small_w,
            0.5,
            lambda: build_vanity(small_w),
            tall=True,
            clearance=0.15,
            prefer_longest=True,
        )
        if vanity is not None and vanity.normal is not None:
            centre = vanity.wall_point + vanity.normal * 0.03
            local: list[LocalPart] = []
            for mesh, key in build_art(min(0.8, small_w * 0.8), 0.6):
                mesh = mesh.copy()
                mesh.apply_translation((0.0, 1.55, 0.0))
                local.append((mesh, "mirror" if key == "canvas" else key))
            self._emit(f"mirror-{room.index}", local, centre, vanity.yaw)
            self._emit(f"basin-accessories-{room.index}", build_basin_accessories(), vanity.centre, vanity.yaw)

        # Shower in the corner furthest from the door.
        shower_size = min(1.0, max(0.82, min(
            room.polygon.bounds[2] - room.polygon.bounds[0],
            room.polygon.bounds[3] - room.polygon.bounds[1],
        ) * 0.4))
        corner = self._find_corner_spot(room, shower_size)
        if corner is not None:
            footprint = rect_polygon(corner, shower_size, shower_size, 0.0)
            if self._can_place(footprint, zone, 0.04):
                self.placed.append(Placement("shower", footprint, corner, 0.0, shower_size))
                self._emit(f"shower-{room.index}", build_shower(shower_size), corner, 0.0)
        self._add_ceiling_light(room)

    # -- driver ------------------------------------------------------------
    def run(self) -> list[ScenePart]:
        for room in self.rooms:
            # Storage rooms and tiny WCs remain architectural volumes; adding
            # a bed or sofa to them would only create collisions.
            if room.area < 1.8:
                continue
            if room.kind == "living":
                self.furnish_living(room)
            elif room.kind == "bedroom":
                self.furnish_bedroom(room)
            elif room.kind == "kitchen":
                self.furnish_kitchen(room)
            elif room.kind == "dining":
                self.furnish_dining(room)
            elif room.kind == "bathroom":
                self.furnish_bathroom(room)
            else:
                self.furnish_living(room)
        return self.parts


# ---------------------------------------------------------------------------
# Procedural PBR textures
#
# Every surface ships with an albedo map and, where relief matters, a
# tangent-space normal map. Textures are generated once and shared by all
# meshes using the same material, so the GLB stays compact. The patterns are
# deliberately near-white for furniture materials: the palette's baseColorFactor
# supplies the tint and glTF multiplies the two, which lets one weave/grain map
# serve every upholstery and timber colour.
# ---------------------------------------------------------------------------
def _texture_canvas(size: int = 512) -> Image.Image:
    return Image.new("RGB", (size, size), (210, 205, 196))


def _height_to_normal(height: Image.Image, strength: float = 1.5) -> Image.Image:
    """Convert a grayscale height map into a tangent-space normal map."""
    arr = np.asarray(height.convert("L"), dtype=np.float32) / 255.0
    dx = np.roll(arr, -1, axis=1) - np.roll(arr, 1, axis=1)
    dy = np.roll(arr, -1, axis=0) - np.roll(arr, 1, axis=0)
    nx, ny = -dx * strength, dy * strength
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
    out = np.stack(
        ((nx * inv + 1.0) * 127.5, (ny * inv + 1.0) * 127.5, (inv + 1.0) * 127.5),
        axis=-1,
    )
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def make_wood_texture(width_m: float, depth_m: float, seed: int) -> tuple[Image.Image, Image.Image]:
    """Oak plank flooring: wavy grain, knots, recessed seams and normal map."""
    rng = random.Random(seed)
    size = 512
    img = Image.new("RGB", (size, size), (168, 119, 72))
    height = Image.new("L", (size, size), 132)
    draw = ImageDraw.Draw(img)
    hdraw = ImageDraw.Draw(height)
    plank_px = size / max(4, min(26, int(round(width_m / 0.16))))
    palette = [
        (176, 130, 84), (160, 113, 70), (188, 141, 94), (169, 121, 76),
        (181, 134, 87), (154, 108, 67), (172, 125, 80), (184, 137, 91),
    ]
    for i in range(int(size / plank_px) + 1):
        base = palette[rng.randrange(len(palette))]
        x0, x1 = int(i * plank_px), int((i + 1) * plank_px)
        draw.rectangle((x0, 0, x1, size), fill=base)
        hdraw.rectangle((x0, 0, x1, size), fill=128 + rng.randint(-4, 4))
        phase, freq = rng.uniform(0, math.tau), rng.uniform(0.012, 0.03)
        for _ in range(22):
            gx = x0 + rng.uniform(1, max(2, plank_px - 1))
            shade = tuple(max(0, min(255, c + rng.randint(-20, 14))) for c in base)
            pts = [
                (gx + math.sin(y * freq + phase) * 1.6 + math.sin(y * 0.06 + phase) * 0.7, y)
                for y in range(0, size + 12, 12)
            ]
            draw.line(pts, fill=shade, width=1)
        if rng.random() < 0.16:
            kx = x0 + plank_px * rng.uniform(0.3, 0.7)
            ky = rng.uniform(48, size - 48)
            for ring in range(3):
                rr = rng.uniform(3, 6) * (ring + 1)
                col = tuple(max(0, min(255, c - 26 + ring * 5)) for c in base)
                draw.ellipse((kx - rr, ky - rr * 0.62, kx + rr, ky + rr * 0.62), outline=col, width=1)
                hdraw.ellipse((kx - rr, ky - rr * 0.62, kx + rr, ky + rr * 0.62), outline=112, width=1)
        seam = tuple(max(0, c - 42) for c in base)
        draw.line((x0, 0, x0, size), fill=seam, width=2)
        hdraw.line((x0, 0, x0, size), fill=84, width=2)
        for _ in range(max(1, int(depth_m / 1.25))):
            y = rng.randrange(24, size - 24)
            draw.line((x0 + 1, y, x1 - 1, y), fill=tuple(max(0, c - 26) for c in base), width=1)
            hdraw.line((x0 + 1, y, x1 - 1, y), fill=104, width=1)
    return img.filter(ImageFilter.GaussianBlur(0.35)), _height_to_normal(height, 1.1)


def make_tile_texture(width_m: float, depth_m: float, seed: int) -> tuple[Image.Image, Image.Image]:
    """Ceramic floor tiles with grout, speckle and a recessed-grout normal map."""
    rng = random.Random(seed)
    size = 512
    img = Image.new("RGB", (size, size), (216, 214, 208))
    height = Image.new("L", (size, size), 150)
    draw, hdraw = ImageDraw.Draw(img), ImageDraw.Draw(height)
    cols = max(3, min(16, int(round(width_m / 0.30))))
    rows = max(3, min(16, int(round(depth_m / 0.30))))
    cw, ch = size / cols, size / rows
    for row in range(rows):
        for col in range(cols):
            shade = 212 + rng.randint(-6, 6)
            colour = (shade, shade + rng.randint(-2, 2), shade - 3)
            x0, y0 = int(col * cw), int(row * ch)
            x1, y1 = int((col + 1) * cw) - 1, int((row + 1) * ch) - 1
            draw.rectangle((x0, y0, x1, y1), fill=colour)
            hdraw.rectangle((x0, y0, x1, y1), fill=150 + rng.randint(-3, 3))
            for _ in range(60):
                px = rng.randint(x0 + 2, max(x0 + 3, x1 - 2))
                py = rng.randint(y0 + 2, max(y0 + 3, y1 - 2))
                s = rng.randint(-9, 7)
                draw.point((px, py), fill=tuple(max(0, min(255, c + s)) for c in colour))
            for _ in range(2):
                xa = rng.randint(x0 + 4, max(x0 + 5, x0 + int(cw) - 4))
                ya = rng.randint(y0 + 4, max(y0 + 5, y0 + int(ch) - 4))
                draw.line((xa, ya, xa + rng.randint(-16, 16), ya + rng.randint(5, 20)), fill=(196, 195, 190), width=1)
    for i in range(cols + 1):
        x = int(i * cw)
        draw.line((x, 0, x, size), fill=(168, 166, 161), width=3)
        hdraw.line((x, 0, x, size), fill=88, width=3)
    for j in range(rows + 1):
        y = int(j * ch)
        draw.line((0, y, size, y), fill=(168, 166, 161), width=3)
        hdraw.line((0, y, size, y), fill=88, width=3)
    return img.filter(ImageFilter.GaussianBlur(0.25)), _height_to_normal(height, 1.5)


def make_marble_texture(width_m: float, depth_m: float, seed: int) -> tuple[Image.Image, Image.Image]:
    """Polished marble: soft clouding, wandering veins and subtle relief."""
    rng = random.Random(seed)
    size = 512
    img = Image.new("RGB", (size, size), (234, 232, 227))
    cloud = ImageDraw.Draw(img)
    for _ in range(120):
        x, y = rng.randint(0, size), rng.randint(0, size)
        r = rng.randint(20, 90)
        colour = (238 + rng.randint(-5, 4), 236 + rng.randint(-5, 4), 231 + rng.randint(-5, 4))
        cloud.ellipse((x - r, y - r, x + r, y + r), fill=colour)
    img = img.filter(ImageFilter.GaussianBlur(14))
    draw = ImageDraw.Draw(img)
    height = Image.new("L", (size, size), 150)
    hdraw = ImageDraw.Draw(height)
    for _ in range(22):
        x, y = float(rng.randint(-60, size)), float(rng.randint(-60, size))
        angle, length = rng.uniform(-1.2, 1.2), rng.randint(140, 520)
        points = []
        for _ in range(8):
            points.append((x, y))
            x += math.cos(angle) * length / 8
            y += math.sin(angle) * length / 8
            angle += rng.uniform(-0.28, 0.28)
        colour = (201, 199, 194) if rng.random() > 0.3 else (180, 178, 174)
        width = rng.choice((1, 1, 2))
        draw.line(points, fill=colour, width=width)
        hdraw.line(points, fill=132, width=width + 1)
        if rng.random() < 0.6:
            companion = [(px + rng.randint(-5, 5), py + rng.randint(-5, 5)) for px, py in points]
            draw.line(companion, fill=(214, 212, 207), width=1)
    return img.filter(ImageFilter.GaussianBlur(0.4)), _height_to_normal(height, 0.5)


def make_plaster_texture(seed: int) -> tuple[Image.Image, Image.Image]:
    """Near-white painted plaster with a fine, soft tooth for walls/ceilings."""
    rng = random.Random(seed)
    size = 256
    img = Image.new("RGB", (size, size), (250, 249, 246))
    height = Image.new("L", (size, size), 150)
    draw, hdraw = ImageDraw.Draw(img), ImageDraw.Draw(height)
    for _ in range(900):
        x, y = rng.randrange(size), rng.randrange(size)
        r = rng.uniform(1.5, 5.0)
        delta = rng.randint(-3, 3)
        colour = tuple(max(0, min(255, c + delta)) for c in (250, 249, 246))
        draw.ellipse((x - r, y - r, x + r, y + r), fill=colour)
        hdraw.ellipse((x - r, y - r, x + r, y + r), fill=150 + delta * 2)
    return img.filter(ImageFilter.GaussianBlur(0.5)), _height_to_normal(height, 0.35)


def make_fabric_texture(seed: int, base: tuple[int, int, int] = (248, 247, 244)) -> Image.Image:
    """Near-white woven weave used to tint every upholstery material."""
    rng = random.Random(seed)
    size = 256
    img = Image.new("RGB", (size, size), base)
    draw = ImageDraw.Draw(img)
    for x in range(0, size, 3):
        delta = 7 if (x // 3) % 2 == 0 else -7
        draw.line((x, 0, x, size), fill=tuple(max(0, min(255, c + delta)) for c in base), width=1)
    for y in range(0, size, 3):
        delta = 5 if (y // 3) % 2 == 0 else -5
        draw.line((0, y, size, y), fill=tuple(max(0, min(255, c + delta)) for c in base), width=1)
    for _ in range(240):
        draw.point((rng.randrange(size), rng.randrange(size)), fill=tuple(max(0, min(255, c - 14)) for c in base))
    return img.filter(ImageFilter.GaussianBlur(0.35))


def make_wood_grain_texture(seed: int) -> Image.Image:
    """Near-white timber grain used to tint every wood furniture material."""
    rng = random.Random(seed)
    size = 256
    img = Image.new("RGB", (size, size), (248, 245, 238))
    draw = ImageDraw.Draw(img)
    for _ in range(90):
        x = rng.uniform(0, size)
        amp, phase = rng.uniform(0.5, 2.5), rng.uniform(0, math.tau)
        colour = (230 + rng.randint(-8, 6), 225 + rng.randint(-8, 6), 215 + rng.randint(-8, 6))
        draw.line(
            [(x + math.sin(y * 0.02 + phase) * amp, y) for y in range(0, size + 8, 8)],
            fill=colour,
            width=1,
        )
    return img.filter(ImageFilter.GaussianBlur(0.3))


def floor_texture_for(room: Room) -> tuple[Image.Image, Image.Image]:
    minx, minz, maxx, maxz = room.polygon.bounds
    width, depth = max(0.5, maxx - minx), max(0.5, maxz - minz)
    if room.kind == "bathroom":
        return make_marble_texture(width, depth, room.index + 11)
    if room.kind == "kitchen":
        return make_tile_texture(width, depth, room.index + 23)
    if room.kind == "dining":
        return make_marble_texture(width, depth, room.index + 5)
    return make_wood_texture(width, depth, room.index + 3)


# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------
def extrude_world_polygon(
    polygon: Polygon,
    height: float,
    base_y: float,
    material: PBRMaterial | None = None,
) -> trimesh.Trimesh | None:
    if polygon.is_empty or polygon.area <= 1e-6:
        return None
    try:
        mesh = trimesh.creation.extrude_polygon(polygon, height=height)
    except Exception:
        return None
    if mesh.is_empty:
        return None
    mesh.apply_transform(
        trimesh.transformations.rotation_matrix(math.pi / 2.0, [1.0, 0.0, 0.0])
    )
    mesh.apply_translation((0.0, base_y, 0.0))
    if material is not None:
        mesh.visual = TextureVisuals(material=material)
    return mesh


def _polygon_parts(geometry) -> list[Polygon]:
    if geometry is None or geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    return [g for g in getattr(geometry, "geoms", []) if isinstance(g, Polygon) and g.area > 1e-5]


def extrude_world_geometry(
    geometry,
    height: float,
    base_y: float,
    material: PBRMaterial | None = None,
) -> trimesh.Trimesh | None:
    """Extrude a Polygon or MultiPolygon and merge the separate islands."""
    meshes: list[trimesh.Trimesh] = []
    for part in _polygon_parts(geometry):
        mesh = extrude_world_polygon(part, height, base_y, material)
        if mesh is not None and not mesh.is_empty:
            meshes.append(mesh)
    if not meshes:
        return None
    merged = trimesh.util.concatenate(meshes)
    if material is not None:
        merged.visual = TextureVisuals(material=material)
    return merged


def _room_edge_walls(rooms: list[Room], thickness: float) -> Polygon:
    """Build real-thickness walls along detected room boundaries.

    A union-buffer around all rooms only fills gaps that happen to be smaller
    than the buffer and leaves thick, lumpy bands elsewhere. Extruding a
    constant-thickness band along each room edge keeps every wall parallel to
    the room it encloses and gives shared walls a consistent thickness.
    """
    shapes: list[Polygon] = []
    for room in rooms:
        for edge in room.edges:
            if edge.length < 0.35:
                continue
            # Room normals point into the room, so move the wall outside.
            offset = -edge.normal * (thickness / 2.0)
            centreline = LineString(
                [
                    (edge.start[0] + offset[0], edge.start[1] + offset[1]),
                    (edge.end[0] + offset[0], edge.end[1] + offset[1]),
                ]
            )
            band = centreline.buffer(
                thickness / 2.0, cap_style=2, join_style=2
            )
            if not band.is_empty:
                shapes.append(band)
    if not shapes:
        return Polygon()
    return unary_union(shapes)


def build_wall_network(
    rooms: list[Room],
    doors: list[Opening],
    windows: list[Opening],
    materials: Materials,
    footprint: Polygon | None = None,
    source_walls: Sequence[Polygon] | None = None,
    interior_thickness_m: float | None = None,
    exterior_thickness_m: float | None = None,
) -> list[ScenePart]:
    if not rooms:
        return []
    interior = INTERIOR_WALL_M if interior_thickness_m is None else interior_thickness_m
    exterior = EXTERIOR_WALL_M if exterior_thickness_m is None else exterior_thickness_m
    inner = unary_union([room.polygon for room in rooms])
    room_band = _room_edge_walls(rooms, interior)
    if footprint is not None and not footprint.is_empty:
        outer_band = footprint.difference(
            footprint.buffer(-exterior, join_style=2)
        )
        room_band = unary_union([room_band, outer_band])
        room_band = room_band.intersection(footprint.buffer(0.025, join_style=2))
    wall_solid = room_band

    if source_walls:
        # The segmentation wall mask is the most literal reading of the
        # blueprint. Keep its wall bands aligned to the drawing and use the
        # room-derived band only to close gaps the network missed. Dimension
        # annotations and furniture are removed by dropping components outside
        # the building envelope and deep inside rooms.
        source = unary_union(list(source_walls))
        if footprint is not None and not footprint.is_empty:
            source = source.intersection(footprint.buffer(0.04, join_style=2))
        # Only reinforce wall lines that correspond to a room edge. This keeps
        # the literal blueprint alignment but drops detached dimension lines,
        # stair treads and furniture outlines that the segmenter also saw.
        source = source.intersection(room_band.buffer(0.35, join_style=2))
        # The edge band already supplies a constant-thickness wall. Keep only
        # parts of the source wall that extend past it; otherwise a 1-2 cm
        # offset produces a second near-coplanar face and shadow-map speckle.
        source = source.difference(room_band.buffer(0.004, join_style=2))
        source = source.difference(inner.buffer(-0.10, join_style=2))
        source = source.buffer(0.012, join_style=2).buffer(-0.012, join_style=2)
        wall_solid = unary_union([room_band, source])

    # Adjacent room bands can meet with a sub-centimetre gap. Left alone, the
    # two near-coplanar side faces z-fight and show as dashed vertical seams in
    # the viewer. A tiny closing pass fuses them without changing the plan.
    if not wall_solid.is_empty:
        wall_solid = wall_solid.buffer(0.006, join_style=2).buffer(
            -0.006, join_style=2
        )

    if wall_solid.is_empty:
        return []

    door_cut = unary_union([o.polygon.buffer(0.035) for o in doors]) if doors else Polygon()
    window_cut = unary_union([o.polygon.buffer(0.025) for o in windows]) if windows else Polygon()

    layers: list[tuple[float, float, object]] = []
    low = wall_solid.difference(door_cut) if not door_cut.is_empty else wall_solid
    mid = low.difference(window_cut) if not window_cut.is_empty else low
    # Above the window head (2.1 m) and the door head the wall is solid again,
    # so one continuous layer is enough; keeping a separate thin lintel layer
    # only adds a coplanar seam.
    layers.extend(
        [
            (0.0, 0.9, low),
            (0.9, 2.1, mid),
            (2.1, WALL_HEIGHT_M, wall_solid),
        ]
    )

    wall_mat = materials.get("wall")
    cap_mat = materials.get("wall_cap")
    body_meshes: list[trimesh.Trimesh] = []
    cap_meshes: list[trimesh.Trimesh] = []

    for base, top, geometry in layers:
        height = top - base
        if height <= 1e-4:
            continue
        for part in _polygon_parts(geometry):
            # extrude_world_polygon() builds downward from its base_y (so a
            # ceiling slab can be specified by its top face). Wall layers are
            # specified by their bottom, so pass the top of the layer here.
            mesh = extrude_world_polygon(part, height, base + height)
            if mesh is None:
                continue
            normals = mesh.face_normals
            up = normals[:, 1] > 0.9
            # Extracting a cap at every layer boundary creates coincident faces
            # inside the wall, which show up as shadow acne/seams. Only the
            # exposed top of the final layer needs a separate cap material.
            if up.any() and abs(top - WALL_HEIGHT_M) <= 1e-6:
                cap = trimesh.Trimesh(
                    vertices=mesh.vertices.copy(),
                    faces=mesh.faces[up],
                    process=False,
                )
                if not cap.is_empty:
                    cap_meshes.append(cap)
            # Drop both horizontal ends of every layer. The top cap closes the
            # visible top; the intermediate horizontal faces sit inside the
            # solid and only create shadow-map acne.
            horizontal = np.abs(normals[:, 1]) > 0.9
            mesh.update_faces(~horizontal)
            if mesh.is_empty:
                continue
            body_meshes.append(mesh)

    parts: list[ScenePart] = []
    if body_meshes:
        body = trimesh.util.concatenate(body_meshes)
        body.visual = TextureVisuals(material=wall_mat)
        parts.append(ScenePart(body, wall_mat, "walls"))
    if cap_meshes:
        caps = trimesh.util.concatenate(cap_meshes)
        caps.visual = TextureVisuals(material=cap_mat)
        parts.append(ScenePart(caps, cap_mat, "wall-caps"))
    return parts


def build_base_and_floors(
    rooms: list[Room],
    materials: Materials,
    footprint: Polygon | None = None,
    exterior_thickness_m: float | None = None,
) -> list[ScenePart]:
    parts: list[ScenePart] = []
    if rooms:
        exterior = EXTERIOR_WALL_M if exterior_thickness_m is None else exterior_thickness_m
        inner = unary_union([room.polygon for room in rooms])
        fitted = inner.buffer(exterior + 0.02, join_style=2, cap_style=2)
        envelope = fitted
        if footprint is not None and not footprint.is_empty:
            # The wall mask gives a cleaner exterior silhouette than the
            # union of noisy room contours, but only trust it when it covers
            # the detected rooms without ballooning over the drawing margins.
            candidate = unary_union([footprint, inner.buffer(0.04)])
            # A noisy plan can leave several room fragments undetected, making
            # the footprint noticeably larger than the union of room polygons.
            # The flood-filled footprint is still the correct house silhouette,
            # so allow a wider ratio before falling back to the room union.
            if fitted.area * 0.78 <= candidate.area <= fitted.area * 2.20:
                envelope = candidate.buffer(0.02, join_style=2, cap_style=2)
        base = extrude_world_geometry(envelope, FLOOR_THICKNESS_M, -FLOOR_THICKNESS_M, materials.get("concrete"))
        if base is not None:
            parts.append(ScenePart(base, materials.get("concrete"), "base-slab"))

    for room in rooms:
        texture, normal = floor_texture_for(room)
        floor_mat = make_material(
            f"floor-{room.index}",
            (255, 255, 255),
            # Timber is satin, stone/ceramic are polished; the normal map adds
            # the fine grain/grout relief that flat colour alone cannot show.
            roughness=0.52 if room.kind in ("living", "bedroom") else 0.34,
            texture=texture,
            normal=normal,
        )
        mesh = extrude_world_polygon(room.polygon, 0.018, 0.0)
        if mesh is None:
            continue
        minx, minz, maxx, maxz = room.polygon.bounds
        span_x = max(maxx - minx, 1e-6)
        span_z = max(maxz - minz, 1e-6)
        uv = np.zeros((len(mesh.vertices), 2), dtype=float)
        uv[:, 0] = (mesh.vertices[:, 0] - minx) / span_x
        uv[:, 1] = (mesh.vertices[:, 2] - minz) / span_z
        np.clip(uv, 0.0, 1.0, out=uv)
        mesh.visual = TextureVisuals(uv=uv, material=floor_mat)
        parts.append(ScenePart(mesh, floor_mat, f"room-floor-{room.index}-{room.kind}"))

        # Skirting boards give the wall/floor junction a finished look.
        skirting_meshes: list[trimesh.Trimesh] = []
        for edge in room.edges:
            if edge.length < 0.4:
                continue
            board = trimesh.creation.box(extents=(edge.length, 0.11, 0.028))
            yaw = yaw_for_outward(edge.direction)
            board.apply_transform(
                trimesh.transformations.rotation_matrix(yaw, [0.0, 1.0, 0.0])
            )
            centre = edge.midpoint + edge.normal * 0.014
            board.apply_translation((float(centre[0]), 0.055, float(centre[1])))
            skirting_meshes.append(board)
        if skirting_meshes:
            boards = trimesh.util.concatenate(skirting_meshes)
            boards.visual = TextureVisuals(material=materials.get("skirting"))
            parts.append(
                ScenePart(boards, materials.get("skirting"), f"skirting-{room.index}")
            )
    return parts


def build_ceiling(
    rooms: list[Room],
    materials: Materials,
    footprint: Polygon | None = None,
    exterior_thickness_m: float | None = None,
) -> list[ScenePart]:
    if not rooms:
        return []
    exterior = EXTERIOR_WALL_M if exterior_thickness_m is None else exterior_thickness_m
    inner = unary_union([room.polygon for room in rooms])
    envelope = inner.buffer(exterior, join_style=2, cap_style=2)
    if footprint is not None and not footprint.is_empty:
        candidate = unary_union([footprint, inner.buffer(0.04)])
        if envelope.area * 0.78 <= candidate.area <= envelope.area * 2.20:
            envelope = candidate
    plaster, plaster_normal = materials._plaster_maps()
    mat = make_material(
        "ceiling", (248, 247, 244), roughness=0.94,
        texture=plaster, normal=plaster_normal,
    )
    mesh = extrude_world_geometry(envelope, 0.035, CEILING_HEIGHT_M)
    if mesh is None:
        return []
    mesh.visual = TextureVisuals(material=mat)
    # The ceiling is a separate node so the viewer can hide it.
    return [ScenePart(mesh, mat, "ceiling")]


def _box_part(
    width: float,
    height: float,
    depth: float,
    centre: np.ndarray,
    axis: np.ndarray,
    y: float,
    material: str,
    name: str,
) -> ScenePart:
    mesh = trimesh.creation.box(extents=(width, height, depth))
    yaw = yaw_for_outward(axis)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(yaw, [0.0, 1.0, 0.0]))
    mesh.apply_translation((float(centre[0]), y, float(centre[1])))
    return ScenePart(mesh, _OPENING_MATERIALS.get(material), name)


_OPENING_MATERIALS: dict[str, PBRMaterial] = {}


def _set_opening_materials(materials: Materials) -> None:
    _OPENING_MATERIALS.clear()
    _OPENING_MATERIALS.update(
        {
            "frame": materials.get("painted_white"),
            "door": materials.get("oak"),
            "door_dark": materials.get("walnut"),
            "handle": materials.get("brass"),
            "glass": materials.get("glass"),
            "sill": materials.get("marble"),
        }
    )


def build_openings(
    openings: list[Opening],
    rooms: list[Room],
    materials: Materials,
) -> list[ScenePart]:
    _set_opening_materials(materials)
    parts: list[ScenePart] = []
    for index, opening in enumerate(openings):
        axis = opening.axis
        centre = opening.centre
        length = opening.length
        depth = max(0.12, opening.thickness)

        if opening.kind == "door":
            parts.append(
                _box_part(0.055, DOOR_HEIGHT_M, depth + 0.06, centre + axis * (-length / 2 + 0.03), axis, DOOR_HEIGHT_M / 2, "frame", f"door-jamb-a-{index}")
            )
            parts.append(
                _box_part(0.055, DOOR_HEIGHT_M, depth + 0.06, centre + axis * (length / 2 - 0.03), axis, DOOR_HEIGHT_M / 2, "frame", f"door-jamb-b-{index}")
            )
            parts.append(
                _box_part(length, 0.07, depth + 0.06, centre, axis, DOOR_HEIGHT_M - 0.035, "frame", f"door-header-{index}")
            )
            leaf_w = max(0.2, length - 0.11)
            parts.append(
                _box_part(leaf_w, DOOR_HEIGHT_M - 0.1, 0.045, centre, axis, (DOOR_HEIGHT_M - 0.1) / 2, "door", f"door-leaf-{index}")
            )
            normal = opening.normal
            for panel_offset in (-leaf_w * 0.25, leaf_w * 0.25):
                parts.append(
                    _box_part(leaf_w * 0.34, 0.68, 0.012, centre + axis * panel_offset, axis, 0.82, "door_dark", f"door-panel-low-{index}")
                )
                parts.append(
                    _box_part(leaf_w * 0.34, 0.52, 0.012, centre + axis * panel_offset, axis, 1.58, "door_dark", f"door-panel-high-{index}")
                )
            parts.append(
                _box_part(0.035, 0.035, 0.12, centre + axis * (leaf_w / 2 - 0.12), axis, 1.03, "handle", f"door-handle-{index}")
            )
            # Frame reveal on both faces of the wall.
            for sign in (-1, 1):
                parts.append(
                    _box_part(
                        length + 0.04,
                        0.03,
                        0.02,
                        centre + normal * sign * (depth / 2 + 0.012),
                        axis,
                        DOOR_HEIGHT_M,
                        "frame",
                        f"door-trim-top-{index}-{sign}",
                    )
                )
        else:
            sill = WINDOW_SILL_M
            top = WINDOW_TOP_M
            height = top - sill
            mid_y = (sill + top) / 2
            parts.append(
                _box_part(length, 0.06, depth + 0.05, centre, axis, top, "frame", f"window-top-{index}")
            )
            parts.append(
                _box_part(length + 0.08, 0.07, depth + 0.12, centre, axis, sill, "sill", f"window-sill-{index}")
            )
            for sign in (-1, 1):
                parts.append(
                    _box_part(0.055, height, depth + 0.05, centre + axis * sign * (length / 2 - 0.028), axis, mid_y, "frame", f"window-jamb-{index}-{sign}")
                )
            parts.append(
                _box_part(length - 0.08, height - 0.1, 0.018, centre, axis, mid_y, "glass", f"window-glass-{index}")
            )
            # Mullion and transom.
            parts.append(
                _box_part(0.035, height, depth + 0.03, centre, axis, mid_y, "frame", f"window-mullion-{index}")
            )
            parts.append(
                _box_part(length, 0.03, depth + 0.03, centre, axis, mid_y + 0.08, "frame", f"window-transom-{index}")
            )
    return parts


def build_view_markers(
    rooms: list[Room],
    materials: Materials,
    placements: list[Placement] | None = None,
) -> list[ScenePart]:
    if not rooms:
        return []
    room = next((r for r in rooms if r.kind == "living"), max(rooms, key=lambda r: r.area))
    poly = room.polygon
    rep = np.array(poly.representative_point().coords[0], dtype=float)
    eye_xy: np.ndarray | None = None
    target_xy: np.ndarray | None = None
    eye_y, target_y = 1.58, 1.12

    placements = placements or []
    sofa = next(
        (p for p in placements if p.name == "sofa" and poly.buffer(0.2).contains(Point(float(p.centre[0]), float(p.centre[1])))),
        None,
    )
    tv = next(
        (p for p in placements if p.name == "tv-unit" and poly.buffer(0.2).contains(Point(float(p.centre[0]), float(p.centre[1])))),
        None,
    )
    if tv is not None and sofa is not None:
        focus = (tv.centre + sofa.centre) / 2.0
    elif sofa is not None:
        focus = sofa.centre.copy()
    else:
        focus = rep.copy()
    focus_y = 1.0

    # Stand at the far side of the room and look across the seating group.
    # Sampling the inset boundary gives a wide establishing shot instead of a
    # close-up of the back of the sofa in small rooms.
    try:
        from shapely.geometry import LineString

        inset = poly.buffer(-0.85)
        if inset.is_empty or inset.geom_type != "Polygon":
            inset = poly.buffer(-0.55)
        if inset.is_empty or inset.geom_type != "Polygon":
            inset = poly.buffer(-0.25)
        if inset.is_empty or inset.geom_type != "Polygon":
            inset = poly
        ring = inset.exterior
        obstacles = [p.footprint.buffer(0.18) for p in placements]
        best_score = -1e9
        steps = max(24, int(ring.length / 0.2))
        for step in range(steps):
            point = ring.interpolate(step / steps, normalized=True)
            candidate = np.array([point.x, point.y], dtype=float)
            if any(obstacle.contains(point) for obstacle in obstacles):
                continue
            dist = float(np.linalg.norm(candidate - focus))
            if dist < 1.4:
                continue
            boundary_clearance = float(poly.exterior.distance(point))
            score = dist + 1.35 * min(boundary_clearance, 1.5)
            if tv is not None:
                distance_tv = float(np.linalg.norm(candidate - tv.centre))
                if distance_tv < 1.5:
                    continue
                score += 1.1 * min(distance_tv, 4.0)
            if sofa is not None:
                normal = sofa.normal if sofa.normal is not None else np.array([0.0, 1.0])
                offset = candidate - sofa.centre
                front = float(np.dot(offset, normal))
                if front < 0.55:
                    continue
                lateral = abs(float(normal[0] * offset[1] - normal[1] * offset[0]))
                score += 0.55 * lateral
            sight = LineString([(float(focus[0]), float(focus[1])), (point.x, point.y)])
            if not poly.buffer(0.03).covers(sight):
                continue
            if score > best_score:
                best_score = score
                eye_xy = candidate
    except Exception:
        eye_xy = None
    target_xy = focus
    if eye_xy is None or not poly.contains(Point(float(eye_xy[0]), float(eye_xy[1]))):
        eye_xy = rep
    if target_xy is None or not poly.contains(Point(float(target_xy[0]), float(target_xy[1]))):
        target_xy = rep
    eye_y = 1.62
    target_y = focus_y

    mat = materials.get("black")
    eye = trimesh.creation.box(extents=(0.04, 0.04, 0.04))
    eye.apply_translation((float(eye_xy[0]), eye_y, float(eye_xy[1])))
    eye.visual = TextureVisuals(material=mat)
    target = trimesh.creation.box(extents=(0.04, 0.04, 0.04))
    target.apply_translation((float(target_xy[0]), target_y, float(target_xy[1])))
    target.visual = TextureVisuals(material=mat)
    return [
        ScenePart(eye, mat, "__view_eye"),
        ScenePart(target, mat, "__view_target"),
    ]


def build_interior(
    rooms: list[Room],
    doors: list[Opening],
    windows: list[Opening],
    materials: Materials | None = None,
    footprint: Polygon | None = None,
    source_walls: Sequence[Polygon] | None = None,
    faithful: bool = False,
    interior_wall_m: float | None = None,
    exterior_wall_m: float | None = None,
) -> list[ScenePart]:
    """Return every architectural / furnished part for the scene.

    ``faithful`` uses the segmented wall outlines verbatim instead of the
    room-edge heuristic, so wall positions and room outlines follow the
    uploaded blueprint exactly. No doors/windows are inferred.
    """
    palette = materials or Materials()
    parts: list[ScenePart] = []
    parts.extend(
        build_base_and_floors(rooms, palette, footprint, exterior_thickness_m=exterior_wall_m)
    )
    # The room-edge wall network is the robust path: it produces a complete,
    # closed wall shell even where the segmenter missed wall pixels. In faithful
    # mode the rooms themselves are traced verbatim (no rectilinear snapping)
    # and no doors are inferred, so the wall network now follows the drawing
    # exactly while still closing every gap.
    parts.extend(
        build_wall_network(
            rooms,
            doors,
            windows,
            palette,
            footprint,
            source_walls=source_walls,
            interior_thickness_m=interior_wall_m,
            exterior_thickness_m=exterior_wall_m,
        )
    )
    parts.extend(build_openings(doors + windows, rooms, palette))
    parts.extend(build_ceiling(rooms, palette, footprint, exterior_thickness_m=exterior_wall_m))
    furnisher = Furnisher(rooms, palette)
    parts.extend(furnisher.run())
    parts.extend(build_view_markers(rooms, palette, furnisher.placed))
    return parts


# ---------------------------------------------------------------------------
# Blueprint-faithful reconstruction
# ---------------------------------------------------------------------------
def faithful_mask_polygon(
    component: np.ndarray,
    to_world: Callable[[float, float], tuple[float, float]],
    simplify_px: float = 0.6,
) -> Polygon | None:
    """Trace a binary region into world coordinates without reshaping it.

    Unlike ``_mask_to_world_polygon`` this deliberately skips rectilinearising
    and the heavy shapely simplification, both of which silently move walls
    away from the lines drawn on the blueprint.
    """
    contours, _ = cv2.findContours(
        component.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 35:
        return None
    approx = cv2.approxPolyDP(contour, simplify_px, closed=True).reshape(-1, 2)
    pts = np.array([to_world(float(x), float(y)) for x, y in approx], dtype=float)
    return _world_polygon(pts)


def faithful_rooms_from_mask(
    mask: np.ndarray,
    to_world: Callable[[float, float], tuple[float, float]],
    doors: list[Opening],
    windows: list[Opening],
) -> list[Room]:
    """Derive rooms solely from the regions the blueprint walls enclose.

    This is the opposite of ``extract_rooms``: nothing is merged, snapped to a
    grid, or invented. Every enclosed region becomes exactly one room, and an
    opening is attached to a room only when the segmented opening actually
    touches it. No adjacency/contact doors are fabricated.
    """
    wall = (mask == 1).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(wall, 8)
    if count > 1:
        largest = max(stats[1:, cv2.CC_STAT_AREA])
        keep = np.zeros_like(wall)
        for i in range(1, count):
            if stats[i, cv2.CC_STAT_AREA] >= max(8, largest * 0.01):
                keep[labels == i] = 1
        wall = keep

    openings = ((mask == 2) | (mask == 3)).astype(np.uint8)
    barrier = cv2.bitwise_or(wall, openings)
    barrier = cv2.morphologyEx(
        barrier,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )
    height, width = barrier.shape
    flood = barrier.copy()
    flood_mask = np.zeros((height + 2, width + 2), np.uint8)
    seeds = [
        (0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1),
        (width // 2, 0), (width // 2, height - 1),
        (0, height // 2), (width - 1, height // 2),
    ]
    for sx, sy in seeds:
        if flood[sy, sx] == 0:
            cv2.floodFill(flood, flood_mask, (sx, sy), 2)
    interior = ((barrier == 0) & (flood != 2)).astype(np.uint8)

    count, labels = cv2.connectedComponents(interior, 8)
    rooms: list[Room] = []
    for index in range(1, count):
        poly = faithful_mask_polygon((labels == index).astype(np.uint8), to_world)
        if poly is None or poly.area < 0.35:
            continue
        centre = np.array(poly.representative_point().coords[0], dtype=float)
        rooms.append(
            Room(
                index=len(rooms),
                kind="living",
                polygon=poly,
                area=float(poly.area),
                centroid=centre,
                edges=build_edges(poly),
            )
        )

    if not rooms:
        return rooms

    # Kinds only drive the visual floor material, never the structure.
    classify_rooms(rooms)
    for room in rooms:
        for opening in doors + windows:
            if opening.polygon.distance(room.polygon) <= 0.25:
                opening.rooms.append(room.index)
                if opening.kind == "door":
                    room.doors.append(opening)
                else:
                    room.windows.append(opening)
    return rooms


def build_faithful_walls(
    source_walls: Sequence[Polygon],
    doors: list[Opening],
    windows: list[Opening],
    materials: Materials,
) -> list[ScenePart]:
    """Extrude the segmented wall regions themselves, with no room-derived band.

    Blueprint wall lines are only a few pixels wide. A symmetric 50 mm buffer
    gives them a realistic physical thickness while keeping their centre lines
    exactly where the drawing places them — nothing is moved or re-routed.
    Cuts are made only for openings the segmenter actually found.
    """
    if not source_walls:
        return []
    shapes = [
        p.buffer(0.05, join_style=2, cap_style=2)
        for p in source_walls
        if not p.is_empty
    ]
    wall_solid = unary_union(shapes)
    if wall_solid.is_empty:
        return []

    door_cut = (
        unary_union([o.polygon.buffer(0.02) for o in doors]) if doors else Polygon()
    )
    window_cut = (
        unary_union([o.polygon.buffer(0.02) for o in windows]) if windows else Polygon()
    )
    low = wall_solid.difference(door_cut) if not door_cut.is_empty else wall_solid
    mid = low.difference(window_cut) if not window_cut.is_empty else low
    layers: list[tuple[float, float, object]] = [
        (0.0, WINDOW_SILL_M, low),
        (WINDOW_SILL_M, WINDOW_TOP_M, mid),
        (WINDOW_TOP_M, WALL_HEIGHT_M, wall_solid),
    ]

    wall_mat = materials.get("wall")
    cap_mat = materials.get("wall_cap")
    body_meshes: list[trimesh.Trimesh] = []
    cap_meshes: list[trimesh.Trimesh] = []
    for base, top, geometry in layers:
        height = top - base
        if height <= 1e-4:
            continue
        for part in _polygon_parts(geometry):
            mesh = extrude_world_polygon(part, height, base + height)
            if mesh is None:
                continue
            normals = mesh.face_normals
            up = normals[:, 1] > 0.9
            if up.any() and abs(top - WALL_HEIGHT_M) <= 1e-6:
                cap = trimesh.Trimesh(
                    vertices=mesh.vertices.copy(), faces=mesh.faces[up], process=False
                )
                if not cap.is_empty:
                    cap_meshes.append(cap)
            mesh.update_faces(np.abs(normals[:, 1]) <= 0.9)
            if not mesh.is_empty:
                body_meshes.append(mesh)

    parts: list[ScenePart] = []
    if body_meshes:
        body = trimesh.util.concatenate(body_meshes)
        body.visual = TextureVisuals(material=wall_mat)
        parts.append(ScenePart(body, wall_mat, "walls"))
    if cap_meshes:
        caps = trimesh.util.concatenate(cap_meshes)
        caps.visual = TextureVisuals(material=cap_mat)
        parts.append(ScenePart(caps, cap_mat, "wall-caps"))
    return parts


def building_mask_from_mask(
    mask: np.ndarray, ink: np.ndarray | None = None
) -> np.ndarray:
    wall = ((mask == 1) * 255).astype(np.uint8)
    if wall.sum() == 0:
        return np.zeros_like(wall)
    openings = cv2.bitwise_or(
        ((mask == 2) * 255).astype(np.uint8),
        ((mask == 3) * 255).astype(np.uint8),
    )
    if ink is not None:
        ink_bin = ((ink < 80) * 255).astype(np.uint8)
        ink_closed = cv2.morphologyEx(
            ink_bin,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        openings = cv2.bitwise_or(openings, ink_closed)
    return _fill_wall_footprint(wall, seal=openings)


def footprint_from_mask(
    mask: np.ndarray,
    to_world: Callable[[float, float], tuple[float, float]],
    ink: np.ndarray | None = None,
    building: np.ndarray | None = None,
) -> Polygon | None:
    if building is None:
        building = building_mask_from_mask(mask, ink)
    if building.sum() == 0:
        return None
    return _mask_to_world_polygon(building, to_world)

