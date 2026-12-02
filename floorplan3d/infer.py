#!/usr/bin/env python3
"""Convert a 2D floor plan image into a 3D GLB model.

Pipeline:
  1. Normalise the uploaded raster into the visual language the segmentation
     model was trained on (structural ink on a neutral grey background).
  2. Segment walls / doors / windows with a ResNet34-UNet trained on
     CubiCasa5K.
  3. Turn the per-class masks into simplified polygons.
  4. Extrude the polygons into a floor slab, walls, door leaves and glass
     windows, then export a single textured GLB.

The segmentation model and the polygon-extraction approach come from
https://github.com/Yytsi/floorplan-to-3d (MIT). This script is a raster-only
adapter: it replaces that project's Cairo/SVG input path with Pillow +
OpenCV so the app can accept ordinary PNG/JPG floor plans.

Usage:
  python infer.py --image plan.png --out plan.glb [--debug-dir debug/]

Progress is reported as one JSON object per line on stdout.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from shapely.geometry import MultiPolygon, Polygon as ShapelyPolygon
from shapely.validation import make_valid
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

import segmentation_models_pytorch as smp
from safetensors.torch import load_file

from interior import (
    Materials,
    Opening,
    Room,
    ScenePart,
    _ensure_uvs,
    build_interior,
    building_mask_from_mask,
    extract_rooms,
    footprint_from_mask,
    opening_from_polygon,
    rect_polygon,
    yaw_for_outward,
)
import structure

# ---------------------------------------------------------------------------
# Model / training-time constants (mirrors buildingcv.data and labels)
# ---------------------------------------------------------------------------
CLASS_NAMES = ("floor", "wall", "door", "window")
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
EXTRACT_CLASSES = ("wall", "door", "window")

IMAGENET_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
IMAGENET_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)
BACKGROUND_RGB = (124, 116, 104)  # ImageNet mean in 0-255 sRGB

INPUT_SIZE = 512
CLOSING_KERNEL_PX = 3
APPROX_EPSILON_PX = 1.5
MIN_POLYGON_AREA_PX = 30.0

# Real-world proportions. The plan's longest axis is normalised to
# PLAN_LONGEST_METERS so wall heights read correctly regardless of the size
# of the uploaded image.
PLAN_LONGEST_METERS = 12.0
WALL_HEIGHT_M = 2.8
DOOR_HEIGHT_M = 2.1
WINDOW_SILL_M = 0.9
WINDOW_TOP_M = 2.2
FLOOR_THICKNESS_M = 0.06
# Segmentation outlines are often thinner than built walls. These buffers
# give the extrusion a believable thickness without closing door openings.
WALL_BUFFER_M = 0.07
OPENING_BUFFER_M = 0.03

# Palette. These are sRGB targets; convert to linear before writing glTF
# baseColorFactor so the viewer's lighting does not wash them out.
COLOR_WALL = (88, 77, 62, 255)
COLOR_WALL_CAP = (54, 46, 36, 255)
COLOR_DOOR = (150, 112, 74, 255)
COLOR_DOOR_CAP = (108, 80, 52, 255)
COLOR_GLASS = (150, 192, 220, 120)
COLOR_FLOOR_TINT = (210, 200, 185, 255)


def srgb_to_linear(value: int) -> float:
    channel = value / 255.0
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def linear_color(color: tuple[int, int, int, int]) -> list[float]:
    return [
        srgb_to_linear(color[0]),
        srgb_to_linear(color[1]),
        srgb_to_linear(color[2]),
        color[3] / 255.0,
    ]


def emit(stage: str, progress: int, message: str, **extra: Any) -> None:
    payload = {
        "stage": stage,
        "progress": max(0, min(100, int(progress))),
        "message": message,
        **extra,
    }
    print(json.dumps(payload, separators=(",", ":")), flush=True)


def fail(message: str, code: str = "local3d_failed") -> "None":
    print(
        json.dumps(
            {"stage": "error", "progress": 100, "message": message, "code": code},
            separators=(",", ":"),
        ),
        flush=True,
    )
    raise SystemExit(2)


# ---------------------------------------------------------------------------
# Input normalisation
# ---------------------------------------------------------------------------
def load_source_image(path: Path) -> Image.Image:
    try:
        image = Image.open(path)
        image = ImageOps.exif_transpose(image)
    except Exception as exc:  # noqa: BLE001 - surfaced to the user
        fail(f"The uploaded image could not be opened ({exc}).", "invalid_image")

    # Flatten transparency onto white so alpha does not become a dark wall.
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(white, rgba)
    return image.convert("RGB")


def structural_image(image: Image.Image) -> Image.Image:
    """Map a raster floor plan onto "black structural ink + grey floor".

    CubiCasa renders only walls/doors/windows as black vectors on the ImageNet
    mean grey. Uploads use three very different conventions: dark ink on white
    paper, light ink on a dark CAD canvas, and scanned plans on mid-grey paper.
    Estimating the paper tone first (instead of stretching between the 1st and
    99th percentiles) keeps the paper neutral in all three cases. Otherwise a
    grey scan or a white-on-black export is fed to the model as a solid wall.
    """
    grey = np.asarray(image.convert("L"), dtype=np.float32)
    paper = float(np.median(grey))

    if paper >= 110:
        # Ordinary paper: darker pixels are the structural ink. Use a low
        # percentile for the contrast so light-grey notes stay background.
        contrast = paper - float(np.percentile(grey, 1.0))
        if contrast < 8:
            fail(
                "This image looks blank. Upload a floor plan with visible walls and room outlines.",
                "blank_image",
            )
        ink = (paper - grey) / contrast
    else:
        # Dark CAD canvas: the walls are brighter than the background.
        contrast = float(np.percentile(grey, 99.0)) - paper
        if contrast < 8:
            fail(
                "This image looks blank. Upload a floor plan with visible walls and room outlines.",
                "blank_image",
            )
        ink = (grey - paper) / contrast
    ink = np.clip(ink, 0.0, 1.0)

    # A black/white frame around a negative export must not become a giant
    # wall. Remove only a high-ink component that fills the image border.
    height, width = ink.shape
    high = (ink > 0.55).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(high, connectivity=8)
    if count > 1:
        border = np.concatenate(
            (
                labels[0, :],
                labels[-1, :],
                labels[:, 0],
                labels[:, -1],
            )
        )
        border = border[border > 0]
        for index in range(1, count):
            x = int(stats[index, cv2.CC_STAT_LEFT])
            y = int(stats[index, cv2.CC_STAT_TOP])
            w = int(stats[index, cv2.CC_STAT_WIDTH])
            h = int(stats[index, cv2.CC_STAT_HEIGHT])
            area = int(stats[index, cv2.CC_STAT_AREA])
            touches = x == 0 or y == 0 or x + w >= width or y + h >= height
            if touches and area > height * width * 0.12 and border.size:
                if float(np.mean(border == index)) > 0.5:
                    ink[labels == index] = 0.0

    # Smoothstep: faint texture (< ~16% ink) becomes background, solid strokes
    # stay black, anti-aliased edges keep a soft ramp.
    t = np.clip((ink - 0.16) / (0.62 - 0.16), 0.0, 1.0)
    ink = t * t * (3.0 - 2.0 * t)

    bg = np.array(BACKGROUND_RGB, dtype=np.float32)
    ink_f = ink[..., None]
    rgb = bg * (1.0 - ink_f)
    return Image.fromarray(np.round(rgb).astype(np.uint8), "RGB")


def letterbox(
    image: Image.Image, size: int = INPUT_SIZE
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    src_w, src_h = image.size
    scale = min(size / src_w, size / src_h)
    inner_w = max(1, int(round(src_w * scale)))
    inner_h = max(1, int(round(src_h * scale)))

    resized = image.resize((inner_w, inner_h), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), BACKGROUND_RGB)
    left = (size - inner_w) // 2
    top = (size - inner_h) // 2
    canvas.paste(resized, (left, top))

    return np.asarray(canvas, dtype=np.uint8), (left, top, inner_w, inner_h)


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous().unsqueeze(0)


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
def load_model(weights: Path, device: torch.device) -> torch.nn.Module:
    if not weights.is_file():
        fail(
            f"The local 3D model weights were not found at {weights}. Run `npm run setup:3d` first.",
            "missing_weights",
        )

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=len(CLASS_NAMES),
    )
    state = load_file(str(weights), device="cpu")
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def predict_mask(model: torch.nn.Module, tensor: torch.Tensor, device: torch.device) -> np.ndarray:
    logits = model(tensor.to(device))
    return logits.argmax(dim=1).squeeze(0).to("cpu", torch.uint8).numpy()


# ---------------------------------------------------------------------------
# Mask -> polygons (adapted from buildingcv.extract_polygons, MIT)
# ---------------------------------------------------------------------------
def _approx(contour: np.ndarray) -> list[list[float]]:
    simplified = cv2.approxPolyDP(contour, APPROX_EPSILON_PX, closed=True)
    return simplified.reshape(-1, 2).astype(float).tolist()


def polygons_for_class(
    mask: np.ndarray, class_id: int, dilate: int = 0
) -> list[dict[str, Any]]:
    binary = (mask == class_id).astype(np.uint8)
    if binary.sum() == 0:
        return []

    if dilate > 0:
        binary = cv2.dilate(
            binary,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            iterations=dilate,
        )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (CLOSING_KERNEL_PX, CLOSING_KERNEL_PX)
    )
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, hierarchy = cv2.findContours(
        closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
    )
    if hierarchy is None:
        return []
    hierarchy = hierarchy[0]

    holes_by_parent: dict[int, list[int]] = {}
    for i, (_, _, _, parent) in enumerate(hierarchy):
        if parent != -1:
            holes_by_parent.setdefault(parent, []).append(i)

    polygons: list[dict[str, Any]] = []
    for i, (_, _, _, parent) in enumerate(hierarchy):
        if parent != -1:
            continue
        if cv2.contourArea(contours[i]) < MIN_POLYGON_AREA_PX:
            continue
        outer = _approx(contours[i])
        if len(outer) < 3:
            continue
        holes: list[list[list[float]]] = []
        for j in holes_by_parent.get(i, []):
            if cv2.contourArea(contours[j]) < MIN_POLYGON_AREA_PX:
                continue
            ring = _approx(contours[j])
            if len(ring) >= 3:
                holes.append(ring)
        polygons.append({"outer": outer, "holes": holes})
    return polygons


def mask_to_polygons(mask: np.ndarray) -> dict[str, list[dict[str, Any]]]:
    # Window symbols are often a one-pixel double line in the mask; a single
    # dilation gives cv2 a ring with a measurable area without materially
    # changing the opening's footprint.
    return {
        "wall": polygons_for_class(mask, CLASS_TO_ID["wall"]),
        "door": polygons_for_class(mask, CLASS_TO_ID["door"]),
        "window": polygons_for_class(mask, CLASS_TO_ID["window"], dilate=1),
    }


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def polygon_bbox(
    polygons: dict[str, list[dict[str, Any]]],
) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for cls in EXTRACT_CLASSES:
        for poly in polygons.get(cls, []):
            for x, y in poly["outer"]:
                xs.append(x)
                ys.append(y)
    if not xs:
        return 0.0, 0.0, 0.0, 0.0

    # Trim isolated speckle so one stray prediction cannot shrink the model.
    x0, x1 = np.percentile(xs, (0.5, 99.5))
    y0, y1 = np.percentile(ys, (0.5, 99.5))
    return float(x0), float(y0), float(x1), float(y1)


def shapely_parts(poly: dict[str, Any]) -> list[ShapelyPolygon]:
    shell = [(float(x), float(y)) for x, y in poly["outer"]]
    holes = [
        [(float(x), float(y)) for x, y in ring] for ring in poly.get("holes", [])
    ]
    try:
        shape = ShapelyPolygon(shell, holes)
        if not shape.is_valid:
            shape = make_valid(shape)
    except Exception:
        return []

    if shape.is_empty:
        return []
    if isinstance(shape, ShapelyPolygon):
        return [shape]
    if isinstance(shape, MultiPolygon):
        return [part for part in shape.geoms if part.area > 0]
    return [
        geom
        for geom in getattr(shape, "geoms", [])
        if isinstance(geom, ShapelyPolygon) and geom.area > 0
    ]


def material(name: str, color: tuple[int, int, int, int], roughness: float) -> PBRMaterial:
    kwargs: dict[str, Any] = {
        "name": name,
        "baseColorFactor": linear_color(color),
        "metallicFactor": 0.0,
        "roughnessFactor": roughness,
        "doubleSided": True,
    }
    if color[3] < 255:
        kwargs["alphaMode"] = "BLEND"
    try:
        return PBRMaterial(**kwargs)
    except TypeError:
        # Older trimesh: alphaMode lives outside the constructor.
        mat = PBRMaterial(
            name=name,
            baseColorFactor=linear_color(color),
            metallicFactor=0.0,
            roughnessFactor=roughness,
            doubleSided=True,
        )
        if color[3] < 255:
            mat.alphaMode = "BLEND"
        return mat


def extrude(
    polys: list[dict[str, Any]],
    height: float,
    scale: float,
    cx: float,
    cy: float,
    base_y: float,
    mat: PBRMaterial,
    cap_mat: PBRMaterial | None = None,
    buffer_m: float = 0.0,
) -> tuple[trimesh.Trimesh | None, trimesh.Trimesh | None]:
    bodies: list[trimesh.Trimesh] = []
    caps: list[trimesh.Trimesh] = []

    rotation = trimesh.transformations.rotation_matrix(-math.pi / 2.0, [1.0, 0.0, 0.0])

    for poly in polys:
        for base_part in shapely_parts(poly):
            # Centre and scale in plan space (image y points down; the -90°
            # rotation below turns it into world -z, matching north = +z).
            coords = np.asarray(base_part.exterior.coords, dtype=float)
            coords = (coords - (cx, cy)) * scale
            holes = [
                (np.asarray(ring.coords, dtype=float) - (cx, cy)) * scale
                for ring in base_part.interiors
            ]
            shape = ShapelyPolygon(coords, holes)
            if shape.is_empty or shape.area <= 1e-9:
                continue

            # Segmentation outlines are often thinner than a real wall. A
            # small outward buffer gives the model architectural solidity and
            # seals hairline joins without bridging door openings.
            if buffer_m > 0:
                shape = shape.buffer(buffer_m, join_style=2, cap_style=2)
                if shape.is_empty:
                    continue
                shapes = (
                    [shape]
                    if isinstance(shape, ShapelyPolygon)
                    else [
                        geom
                        for geom in getattr(shape, "geoms", [])
                        if isinstance(geom, ShapelyPolygon)
                    ]
                )
            else:
                shapes = [shape]

            for final_shape in shapes:
                if final_shape.is_empty or final_shape.area <= 1e-9:
                    continue
                try:
                    mesh = trimesh.creation.extrude_polygon(final_shape, height=height)
                except Exception:
                    continue
                if mesh.is_empty:
                    continue

                # Local Z -> world Y, local Y -> world -Z.
                mesh.apply_transform(rotation)
                mesh.apply_translation((0.0, base_y, 0.0))

                if cap_mat is not None:
                    normals = mesh.face_normals
                    up = normals[:, 1] > 0.9
                    if up.any():
                        cap = trimesh.Trimesh(
                            vertices=mesh.vertices.copy(),
                            faces=mesh.faces[up],
                            process=False,
                        )
                        if not cap.is_empty:
                            cap.visual = TextureVisuals(material=cap_mat)
                            caps.append(cap)
                        mesh.update_faces(~up)
                        if mesh.is_empty:
                            continue

                bodies.append(mesh)

    if not bodies:
        return None, None

    body = trimesh.util.concatenate(bodies)
    body.visual = TextureVisuals(material=mat)

    cap = trimesh.util.concatenate(caps) if caps else None
    if cap is not None and cap.is_empty:
        cap = None
    return body, cap


def floor_mesh(
    rect: tuple[float, float, float, float],
    scale: float,
    cx: float,
    cy: float,
    source_image: Image.Image,
) -> trimesh.Trimesh | None:
    """Thin slab under the plan with the original drawing as its texture."""
    x0, y0, x1, y1 = rect
    if x1 <= x0 or y1 <= y0:
        return None

    src_w, src_h = source_image.size
    u0, u1 = x0 / src_w, x1 / src_w
    v0, v1 = y0 / src_h, y1 / src_h

    hw = (x1 - x0) * scale / 2.0
    hd = (y1 - y0) * scale / 2.0
    top_y = 0.004
    bottom_y = top_y - FLOOR_THICKNESS_M

    # World footprint: x in [-hw, hw], z in [-hd, hd]. The plan image's
    # top-left (x0, y0) maps to world (-hw, +hd).
    vertices = np.array(
        [
            [-hw, bottom_y, -hd],
            [hw, bottom_y, -hd],
            [hw, bottom_y, hd],
            [-hw, bottom_y, hd],
            [-hw, top_y, -hd],
            [hw, top_y, -hd],
            [hw, top_y, hd],
            [-hw, top_y, hd],
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=int,
    )
    # Only the top face is textured; UV (0,0) is the image's top-left.
    uv = np.array(
        [
            [u0, v1],
            [u1, v1],
            [u1, v0],
            [u0, v0],
            [u0, v1],
            [u1, v1],
            [u1, v0],
            [u0, v0],
        ],
        dtype=float,
    )

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    texture = source_image.convert("RGB").copy()
    if max(texture.size) > 1024:
        texture.thumbnail((1024, 1024), Image.LANCZOS)
    floor_material = PBRMaterial(
        name="floor",
        baseColorFactor=linear_color(COLOR_FLOOR_TINT),
        metallicFactor=0.0,
        roughnessFactor=0.95,
        baseColorTexture=texture,
        doubleSided=False,
    )
    mesh.visual = TextureVisuals(uv=uv, material=floor_material)
    return mesh


def _world_polygon_from_points(
    points: list[dict[str, Any]],
    to_world: Any,
) -> ShapelyPolygon | None:
    shell = [to_world(float(x), float(y)) for x, y in points]
    if len(shell) < 3:
        return None
    try:
        shape = ShapelyPolygon(shell)
        if not shape.is_valid:
            shape = make_valid(shape)
    except Exception:
        return None
    if shape.is_empty:
        return None
    if isinstance(shape, ShapelyPolygon):
        return shape if shape.area > 1e-5 else None
    parts = [
        geom
        for geom in getattr(shape, "geoms", [])
        if isinstance(geom, ShapelyPolygon) and geom.area > 1e-5
    ]
    return max(parts, key=lambda geom: geom.area) if parts else None


def canonical_opening(opening: Opening, wall_thickness_m: float) -> Opening:
    """Give a detected opening the drawn wall's thickness and sane dimensions.

    A door arc can produce a very long oriented rectangle, while a one-pixel
    gap produces a very thin one. Both would cut the wrong hole in the wall;
    a doorway is a ~0.9 m rectangle through the full wall thickness.
    """
    length = float(opening.length)
    if opening.kind == "door":
        length = float(np.clip(length, 0.7, 1.2))
    thickness = float(np.clip(wall_thickness_m, 0.10, 0.30))
    axis = np.asarray(opening.axis, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm > 1e-9:
        axis = axis / norm
    normal = np.array([-axis[1], axis[0]], dtype=float)
    centre = np.asarray(opening.centre, dtype=float)
    polygon = rect_polygon(centre, length, thickness, yaw_for_outward(axis))
    return Opening(opening.kind, polygon, centre, axis, normal, length, thickness)


def _add_parts(scene: trimesh.Scene, parts: list[ScenePart]) -> None:
    used: set[str] = set()
    for index, part in enumerate(parts):
        base = part.name or f"part-{index}"
        name = base
        suffix = 1
        while name in used:
            name = f"{base}-{suffix}"
            suffix += 1
        used.add(name)
        if part.mesh.is_empty:
            continue
        # Procedurally built parts only carry a material key/object; attach it
        # here so the GLB exports real PBR colours, textures and transparency.
        if not isinstance(part.mesh.visual, TextureVisuals):
            part.mesh.visual = TextureVisuals(material=part.material)
        # Architecture meshes (walls, skirting) have no UVs of their own. Give
        # them a planar projection so their plaster albedo/normal maps sample
        # correctly; already-unwrapped furniture meshes are left untouched.
        mesh = _ensure_uvs(part.mesh, part.material)
        scene.add_geometry(mesh, node_name=name, geom_name=name)


def build_scene(
    polygons: dict[str, list[dict[str, Any]]],
    source_image: Image.Image,
    src_size: tuple[int, int],
    content_rect: tuple[int, int, int, int],
    mask: np.ndarray,
    ink: np.ndarray,
    debug: bool = False,
    prepared: "structure.PreparedGeometry | None" = None,
) -> tuple[trimesh.Scene, list[Room], np.ndarray | None]:
    left, top, inner_w, inner_h = content_rect
    src_w, src_h = src_size
    sx = src_w / inner_w
    sy = src_h / inner_h

    def to_source(x: float, y: float) -> tuple[float, float]:
        return (x - left) * sx, (y - top) * sy

    converted: dict[str, list[dict[str, Any]]] = {}
    for cls in EXTRACT_CLASSES:
        cls_polys: list[dict[str, Any]] = []
        for poly in polygons.get(cls, []):
            cls_polys.append(
                {
                    "outer": [list(to_source(x, y)) for x, y in poly["outer"]],
                    "holes": [
                        [list(to_source(x, y)) for x, y in ring]
                        for ring in poly.get("holes", [])
                    ],
                }
            )
        converted[cls] = cls_polys

    # Exact bounds from the structural wall network. The old percentile bbox
    # trimmed the extreme corners of the plan, which silently changed every
    # room's proportions. Isolated specks are dropped, but every real wall
    # pixel contributes to the extent.
    if prepared is not None:
        wx0, wy0, wx1, wy1 = prepared.bounds
        building_mask = prepared.envelope.copy()
    else:
        wall_pixels = (mask == CLASS_TO_ID["wall"]).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(wall_pixels, 8)
        if count > 1:
            largest = max(stats[1:, cv2.CC_STAT_AREA])
            keep = np.zeros_like(wall_pixels)
            for i in range(1, count):
                if stats[i, cv2.CC_STAT_AREA] >= max(8, largest * 0.01):
                    keep[labels == i] = 1
            wall_pixels = keep
        ys, xs = np.nonzero(wall_pixels)
        if xs.size == 0:
            fail(
                "No wall geometry was detected in this image. Use a clear, top-down floor plan with dark wall lines.",
                "no_walls",
            )
        wx0, wx1 = float(xs.min()), float(xs.max())
        wy0, wy1 = float(ys.min()), float(ys.max())
        building_mask = building_mask_from_mask(mask, ink)
    px0, py0 = to_source(wx0, wy0)
    px1, py1 = to_source(wx1, wy1)
    x0, y0 = min(px0, px1), min(py0, py1)
    x1, y1 = max(px0, px1), max(py0, py1)
    if x1 <= x0 or y1 <= y0:
        fail(
            "No wall geometry was detected in this image. Use a clear, top-down floor plan with dark wall lines.",
            "no_walls",
        )
    bx, by, bw, bh = cv2.boundingRect((building_mask > 0).astype(np.uint8))
    if bw > 8 and bh > 8:
        bx0, by0 = to_source(float(bx), float(by))
        bx1, by1 = to_source(float(bx + bw), float(by + bh))
        env_x0, env_x1 = min(bx0, bx1), max(bx0, bx1)
        env_y0, env_y1 = min(by0, by1), max(by0, by1)
        if (
            env_x1 - env_x0 >= (x1 - x0) * 0.45
            and env_y1 - env_y0 >= (y1 - y0) * 0.45
        ):
            x0, y0, x1, y1 = env_x0, env_y0, env_x1, env_y1
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    # ``prepared`` measures metres per *model-input* pixel; to_world() works
    # in source-image pixels, so undo the letterbox downscale here.
    scale = prepared.metres_per_px / sx if prepared is not None else (
        PLAN_LONGEST_METERS / max(x1 - x0, y1 - y0)
    )

    def to_world(x: float, y: float) -> tuple[float, float]:
        src_x, src_y = to_source(x, y)
        return (src_x - cx) * scale, -(src_y - cy) * scale

    wall_thickness_m = (
        prepared.interior_thickness_m if prepared is not None else 0.15
    )
    exterior_thickness_m = (
        prepared.exterior_thickness_m if prepared is not None else 0.18
    )

    doors: list[Opening] = []
    for poly in polygons.get("door", []):
        shape = _world_polygon_from_points(poly["outer"], to_world)
        if shape is None:
            continue
        opening = opening_from_polygon("door", shape)
        if opening is not None:
            doors.append(canonical_opening(opening, wall_thickness_m))

    windows: list[Opening] = []
    for poly in polygons.get("window", []):
        shape = _world_polygon_from_points(poly["outer"], to_world)
        if shape is None:
            continue
        opening = opening_from_polygon("window", shape)
        if opening is not None:
            windows.append(canonical_opening(opening, wall_thickness_m))

    # The room detector is unchanged, but faithful mode keeps the traced
    # contours verbatim (no rectilinear snapping) and never invents doors.
    mask_scale = max(scale * sx, 1e-9)
    split_radius_px = float(np.clip(0.55 / mask_scale, 6.0, 34.0))
    min_contact_px = float(np.clip(1.20 / mask_scale, 18.0, 120.0))
    max_merge_area_px = float(np.clip(20.0 / (mask_scale * mask_scale), 1500.0, 90000.0))
    rooms, room_overlay = extract_rooms(
        mask,
        ink,
        to_world,
        doors,
        windows,
        debug=debug,
        split_radius_px=split_radius_px,
        min_contact_px=min_contact_px,
        max_merge_area_px=max_merge_area_px,
        faithful=True,
    )

    if not rooms:
        fail(
            "We could not resolve the rooms in this plan. Try a clearer, top-down floor plan with visible wall lines.",
            "no_rooms",
        )

    palette = Materials()
    footprint = footprint_from_mask(mask, to_world, ink=ink, building=building_mask)

    # Every segmented wall polygon is kept — no minimum-size filter that could
    # quietly discard short walls or thin structural elements from the drawing.
    source_walls: list[ShapelyPolygon] = []
    for poly in polygons.get("wall", []):
        shape = _world_polygon_from_points(poly["outer"], to_world)
        if shape is not None and not shape.is_empty:
            source_walls.append(shape)
    parts = build_interior(
        rooms,
        doors,
        windows,
        palette,
        footprint=footprint,
        source_walls=source_walls,
        faithful=True,
        interior_wall_m=wall_thickness_m,
        exterior_wall_m=exterior_thickness_m,
    )
    if not parts:
        fail(
            "No interior geometry could be generated from this plan.",
            "no_geometry",
        )

    scene = trimesh.Scene()
    _add_parts(scene, parts)

    scene.metadata = {
        "source": "floorplan3d",
        "model": "resnet34-unet-cubicasa5k",
        "rooms": len(rooms),
        "room_types": {room.kind: room.area for room in rooms},
        "furniture_parts": len(parts),
    }
    return scene, rooms, room_overlay


# ---------------------------------------------------------------------------
# Debug artefacts
# ---------------------------------------------------------------------------
def write_debug(
    debug_dir: Path,
    model_input: np.ndarray,
    mask: np.ndarray,
    polygons: dict[str, list[dict[str, Any]]],
    room_overlay: np.ndarray | None = None,
    rooms: list[Room] | None = None,
    part_count: int = 0,
) -> None:
    debug_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(model_input, "RGB").save(debug_dir / "input.png")
    if room_overlay is not None:
        Image.fromarray(room_overlay, "RGB").save(debug_dir / "rooms.png")
    if rooms is not None:
        summary = [
            {
                "index": room.index,
                "kind": room.kind,
                "area_m2": round(room.area, 2),
                "centroid": [round(float(v), 2) for v in room.centroid],
                "doors": len(room.doors),
                "windows": len(room.windows),
                "zones": sorted(room.zones),
            }
            for room in rooms
        ]
        (debug_dir / "rooms.json").write_text(
            json.dumps({"rooms": summary, "parts": part_count}, indent=2),
            encoding="utf-8",
        )

    palette = np.array(
        [
            [244, 241, 236],  # floor
            [26, 26, 26],     # wall
            [196, 132, 74],   # door
            [80, 150, 205],   # window
        ],
        dtype=np.uint8,
    )
    color = palette[mask]
    Image.fromarray(color, "RGB").save(debug_dir / "mask.png")
    Image.fromarray((model_input * 0.45 + color * 0.55).astype(np.uint8), "RGB").save(
        debug_dir / "overlay.png"
    )
    (debug_dir / "polygons.json").write_text(
        json.dumps(polygons, indent=2), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path(__file__).resolve().parent / "weights" / "best.safetensors",
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="Write the model input, mask and polygons here for inspection.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=int(os.environ.get("FLOORPLAN3D_THREADS", "0")) or None,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.monotonic()

    if args.threads:
        torch.set_num_threads(max(1, args.threads))
    elif not os.environ.get("FLOORPLAN3D_THREADS"):
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))

    emit("load", 4, "Reading the floor plan")
    image = load_source_image(args.image)
    source_size = image.size

    emit("preprocess", 12, "Preparing the plan for analysis")
    structural = structural_image(image)
    model_input, content_rect = letterbox(structural)

    device = torch.device("cpu")
    emit("model", 22, "Loading the local 3D model")
    model = load_model(args.weights, device)

    emit("segment", 38, "Detecting walls, doors, and windows")
    mask = predict_mask(model, to_tensor(model_input), device)
    ink = cv2.cvtColor(model_input, cv2.COLOR_RGB2GRAY)

    emit("polygons", 66, "Tracing room outlines")
    try:
        prepared = structure.prepare(mask, ink, PLAN_LONGEST_METERS)
    except ValueError:
        fail(
            "We could not find any walls in this image. Try a clearer, top-down floor plan with strong wall lines.",
            "no_walls",
        )
        return
    mask = prepared.mask
    polygons = mask_to_polygons(mask)

    if not int(prepared.wall.any()):
        fail(
            "We could not find any walls in this image. Try a clearer, top-down floor plan with strong wall lines.",
            "no_walls",
        )

    emit("rooms", 72, "Detecting rooms and planning the interior")
    emit("geometry", 78, "Building walls, floors, and furnished rooms")
    scene, rooms, room_overlay = build_scene(
        polygons,
        image,
        source_size,
        content_rect,
        mask,
        ink,
        debug=args.debug_dir is not None,
        prepared=prepared,
    )

    if args.debug_dir:
        write_debug(
            args.debug_dir,
            model_input,
            mask,
            polygons,
            room_overlay=room_overlay,
            rooms=rooms,
            part_count=len(scene.geometry),
        )

    emit("export", 92, "Writing the 3D model")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = scene.export(file_type="glb")
    if isinstance(payload, tuple):  # some trimesh versions return (bytes, tree)
        payload = payload[0]
    if not payload or len(payload) < 1024:
        fail("The 3D model could not be written. Please try again.", "export_failed")
    args.out.write_bytes(payload)

    elapsed = time.monotonic() - started
    emit(
        "done",
        100,
        "Your 3D design is ready",
        file=str(args.out),
        bytes=len(payload),
        seconds=round(elapsed, 2),
        walls=len(polygons.get("wall", [])),
        doors=len(polygons.get("door", [])),
        windows=len(polygons.get("window", [])),
    )


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - keep the electron side clean
        import traceback

        traceback.print_exc(file=sys.stderr)
        fail(f"Local 3D generation failed: {exc}", "local3d_failed")
