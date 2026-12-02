"""Adaptive blueprint preprocessing.

The engine never assumes a paper colour: it builds several ink candidates
(luminance, colour distance from the estimated paper, black-hat / white-hat
local contrast and Canny edges), scores each one by how much *architectural*
evidence it contains (long, axis-consistent straight strokes), and keeps the
best candidate.  OCR boxes, image frames and tiny speckles are removed before
any geometry is derived.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps

from .geometry import dominant_axes, hough_segments

MAX_WORKING_DIM = 1800
FRAME_AREA_RATIO = 0.10


@dataclass
class InkCandidate:
    name: str
    mask: np.ndarray
    score: float
    detail: dict[str, float] = field(default_factory=dict)


@dataclass
class Preprocessed:
    rgb: np.ndarray
    gray: np.ndarray
    ink: np.ndarray                     # uint8 0/255, text/frame removed
    wall_seed: np.ndarray               # uint8 0/255, long-stroke evidence only
    candidates: list[InkCandidate]
    paper_rgb: tuple[int, int, int]
    chosen: str
    crop: tuple[int, int, int, int]     # x0, y0, x1, y1 in working pixels
    footprint: np.ndarray               # contour points in working pixels
    downscale: float                    # original px / working px
    source_size: tuple[int, int] = (0, 0)
    notes: list[str] = field(default_factory=list)
    rejected: dict[str, int] = field(default_factory=dict)
    # Solid (poche) wall support.  Furniture, glazing and text are thin
    # strokes; architectural walls on clean plans are drawn as thick bands.
    wall_mask: np.ndarray | None = None         # uint8 0/255, thick wall ink
    wall_centerline: np.ndarray | None = None   # uint8 0/255, 1px skeleton
    solid_wall_fraction: float = 0.0            # thick px / all ink px


def load_working_image(path: str) -> tuple[np.ndarray, float, tuple[int, int]]:
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw)
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            image = Image.alpha_composite(white, rgba)
        rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    factor = max(1.0, max(h, w) / MAX_WORKING_DIM)
    if factor > 1.0:
        w2, h2 = int(round(w / factor)), int(round(h / factor))
        rgb = cv2.resize(rgb, (w2, h2), interpolation=cv2.INTER_AREA)
    return rgb, factor, (w, h)


def _estimate_paper(rgb: np.ndarray) -> tuple[int, int, int]:
    """Estimate the drawing background colour.

    The page border is *not* a safe sample: on plans that fill the sheet the
    thick exterior wall lies in the border band, so a border median returns the
    wall colour instead of the paper.  That flips the colour-distance candidate
    and makes white rooms look like ink.  The dominant colour of the whole
    drawing is far more stable because paper/background always covers more area
    than the linework, even on heavily poche'd plans.
    """
    h, w = rgb.shape[:2]
    step = max(1, max(h, w) // 400)
    sample = rgb[::step, ::step].reshape(-1, 3).astype(np.int32)
    if sample.size == 0:
        return (255, 255, 255)
    # Coarse quantisation groups anti-aliased paper shades into one cluster.
    quantised = sample // 32
    keys = quantised[:, 0] * 64 + quantised[:, 1] * 8 + quantised[:, 2]
    values, counts = np.unique(keys, return_counts=True)
    best = int(values[int(np.argmax(counts))])
    members = sample[keys == best]
    if members.shape[0] >= max(16, int(0.08 * sample.shape[0])):
        return tuple(int(v) for v in np.median(members, axis=0))
    # Fall back to the border when no colour dominates (heavily textured scan).
    band = max(2, min(h, w) // 40)
    border = np.concatenate([
        rgb[:band].reshape(-1, 3), rgb[-band:].reshape(-1, 3),
        rgb[:, :band].reshape(-1, 3), rgb[:, -band:].reshape(-1, 3),
    ], axis=0)
    return tuple(int(v) for v in np.median(border, axis=0))


def _otsu_or_fixed(values: np.ndarray, default: int = 110) -> int:
    vals = values.astype(np.uint8)
    if np.ptp(vals) < 6:
        return default
    threshold, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return int(threshold)


def _build_candidates(rgb: np.ndarray, gray: np.ndarray, paper: tuple[int, int, int]) -> list[InkCandidate]:
    candidates: list[InkCandidate] = []
    h, w = gray.shape

    # 1. Dark ink on light paper / light ink on dark paper (luminance).
    paper_luma = float(np.dot(paper, (0.299, 0.587, 0.114)))
    if paper_luma >= 110:
        luma_ink = np.clip(paper_luma - gray.astype(np.float32), 0, 255)
    else:
        luma_ink = np.clip(gray.astype(np.float32) - paper_luma, 0, 255)
    threshold = _otsu_or_fixed(luma_ink, 24)
    candidates.append(InkCandidate("luminance", (luma_ink >= threshold).astype(np.uint8) * 255, 0.0))

    # 2. Colour distance from the dominant "paper" colour. Handles blue/teal
    #    backgrounds where luminance contrast is weak but chromatic contrast is strong.
    colour_dist = np.linalg.norm(rgb.astype(np.float32) - np.array(paper, dtype=np.float32), axis=2)
    cthreshold = _otsu_or_fixed(colour_dist, 30)
    candidates.append(InkCandidate("colour-distance", (colour_dist >= cthreshold).astype(np.uint8) * 255, 0.0))

    # 3. Local contrast: dark strokes on a light ground and vice versa.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    whitehat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    for name, source in (("blackhat", blackhat), ("whitehat", whitehat)):
        t = _otsu_or_fixed(source, 18)
        candidates.append(InkCandidate(name, (source >= t).astype(np.uint8) * 255, 0.0))

    # 4. Edge evidence (only used when no stroke candidate scores well).
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 60, 160)
    candidates.append(InkCandidate("edges", edges, 0.0))

    # Normalise coverage and score by straight, long, axis-consistent strokes.
    for candidate in candidates:
        mask = candidate.mask
        coverage = float(np.count_nonzero(mask)) / max(1, h * w)
        lines = cv2.HoughLinesP(mask, 1, np.pi / 720, threshold=max(12, int(0.015 * min(h, w))),
                                minLineLength=max(18, int(0.035 * max(h, w))), maxLineGap=8)
        long_total = 0.0
        axis_total = 0.0
        if lines is not None:
            for x1, y1, x2, y2 in hough_segments(lines):
                length = float(np.hypot(x2 - x1, y2 - y1))
                long_total += length
                angle = abs(np.arctan2(y2 - y1, x2 - x1))
                deviation = min(abs(((angle + np.pi / 2) % np.pi) - np.pi / 2), abs((angle % np.pi) - np.pi / 2))
                if deviation < np.radians(8):
                    axis_total += length
        coverage_score = 1.0 if 0.008 <= coverage <= 0.35 else max(0.0, 1.0 - abs(coverage - 0.08) * 2.5)
        candidate.score = (axis_total / max(1.0, max(h, w))) * 1.6 + (long_total / max(1.0, max(h, w))) * 0.4
        candidate.score *= coverage_score
        candidate.detail = {
            "coverage": coverage,
            "axisLinePixels": axis_total,
            "linePixels": long_total,
        }
    return candidates


def _remove_frame(mask: np.ndarray) -> tuple[np.ndarray, int]:
    h, w = mask.shape
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    cleaned = mask.copy()
    removed = 0
    min_area = 0.10 * h * w
    for label in range(1, count):
        x, y, cw, ch, area = stats[label]
        touches = x <= 2 or y <= 2 or x + cw >= w - 2 or y + ch >= h - 2
        if not touches or area < min_area:
            continue
        component = labels == label
        border = np.zeros_like(mask, dtype=bool)
        border[0, :] = component[0, :]
        border[-1, :] = component[-1, :]
        border[:, 0] = component[:, 0]
        border[:, -1] = component[:, -1]
        occupied = int(np.count_nonzero(border))
        perimeter = 2 * (w + h)
        if occupied >= 0.35 * perimeter:
            cleaned[component] = 0
            removed += 1
    return cleaned, removed


def _remove_ocr_text(mask: np.ndarray, ocr_boxes: Sequence[Sequence[Sequence[float]]], pad: int = 3) -> tuple[np.ndarray, int]:
    cleaned = mask.copy()
    removed = 0
    h, w = cleaned.shape
    for box in ocr_boxes:
        pts = np.asarray(box, dtype=np.float32)
        if pts.ndim != 2 or len(pts) < 4:
            continue
        x0 = max(0, int(pts[:, 0].min()) - pad)
        y0 = max(0, int(pts[:, 1].min()) - pad)
        x1 = min(w, int(pts[:, 0].max()) + pad + 1)
        y1 = min(h, int(pts[:, 1].max()) + pad + 1)
        if x1 > x0 and y1 > y0:
            cleaned[y0:y1, x0:x1] = 0
            removed += 1
    return cleaned, removed


def _wall_seed(mask: np.ndarray, axes: Sequence[float]) -> np.ndarray:
    """Keep only elongated strokes that follow the building axes."""
    h, w = mask.shape
    binary = (mask > 0).astype(np.uint8)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    lines = cv2.HoughLinesP(closed, 1, np.pi / 720, threshold=max(10, int(0.012 * min(h, w))),
                            minLineLength=max(14, int(0.022 * max(h, w))), maxLineGap=10)
    seed = np.zeros_like(binary)
    if lines is None:
        return seed * 255
    min_len = max(14.0, 0.022 * max(h, w))
    for x1, y1, x2, y2 in hough_segments(lines):
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < min_len:
            continue
        angle = float(np.arctan2(y2 - y1, x2 - x1))
        if axes:
            deviation = min(abs(((angle - axis + np.pi / 2) % np.pi) - np.pi / 2) for axis in axes)
            if deviation > np.radians(9):
                continue
        cv2.line(seed, (int(x1), int(y1)), (int(x2), int(y2)), 1, thickness=max(1, int(length / 180)))
    return seed * 255


def _zhang_suen(binary: np.ndarray, max_iterations: int = 80) -> np.ndarray:
    """Vectorised Zhang-Suen thinning for solid wall bands.

    ``opencv-python-headless`` has no ``ximgproc``, and pulling SciPy/Skimage
    into the deterministic engine would add a large dependency for one helper.
    This implementation is fast enough for a 1800 px working image (a handful
    of iterations on typical plans).
    """
    image = (binary > 0).astype(np.uint8)
    changed = True
    iterations = 0
    while changed and iterations < max_iterations:
        changed = False
        iterations += 1
        for step in (0, 1):
            padded = np.pad(image, 1, mode="constant")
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
                ((p2 == 0) & (p3 == 1)).astype(np.uint8) +
                ((p3 == 0) & (p4 == 1)).astype(np.uint8) +
                ((p4 == 0) & (p5 == 1)).astype(np.uint8) +
                ((p5 == 0) & (p6 == 1)).astype(np.uint8) +
                ((p6 == 0) & (p7 == 1)).astype(np.uint8) +
                ((p7 == 0) & (p8 == 1)).astype(np.uint8) +
                ((p8 == 0) & (p9 == 1)).astype(np.uint8) +
                ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            remove = (image == 1) & (neighbours >= 2) & (neighbours <= 6) & (transitions == 1)
            if step == 0:
                remove &= (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                remove &= (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            if remove.any():
                image[remove] = 0
                changed = True
    return image


def _solid_wall_masks(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Split thick architectural walls from thin furniture/text strokes.

    Returns ``(wall_mask, centerline, thick_fraction)``.  ``thick_fraction`` is
    the share of ink belonging to solid wall bands; when it is low the plan is
    drawn with double-line walls and the caller keeps the line-based path.
    """
    binary = (ink > 0).astype(np.uint8)
    total = int(np.count_nonzero(binary))
    if total == 0:
        empty = np.zeros_like(ink)
        return empty, empty, 0.0
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    positive = distance[distance > 0]
    if positive.size == 0:
        return np.zeros_like(ink), np.zeros_like(ink), 0.0
    # Thin strokes peak around 1 px; solid walls are several pixels wide.
    # Scale the cut with the plan's own stroke distribution instead of using a
    # fixed pixel value, so downscaled scans behave the same as large exports.
    p90 = float(np.percentile(positive, 90))
    threshold = float(np.clip(0.30 * p90, 1.5, 4.0))
    thick = (distance >= threshold).astype(np.uint8)
    # Remove speckles and thin protrusions before skeletonising.
    thick = cv2.morphologyEx(thick, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    thick_pixels = int(np.count_nonzero(thick))
    fraction = thick_pixels / max(1, total)
    if fraction < 0.22 or thick_pixels < 0.002 * binary.size:
        empty = np.zeros_like(ink)
        return empty, empty, fraction
    centerline = _zhang_suen(thick) * 255
    return thick * 255, centerline, fraction


def _find_building_crop(ink: np.ndarray, seed: np.ndarray, notes: list[str]) -> tuple[tuple[int, int, int, int], np.ndarray]:
    h, w = ink.shape
    binary = (ink > 0).astype(np.uint8)
    # Seal door gaps and small holes, then flood fill from outside.
    seal = binary.copy()
    if seed.any():
        seal = cv2.bitwise_or(seal, (seed > 0).astype(np.uint8))
    dilate = cv2.dilate(seal, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    flood = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(dilate, flood, (0, 0), 2)
    outside = dilate == 2
    inside = (~outside).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(inside, 8)
    best: tuple[float, int, tuple[int, int, int, int]] = (0.0, 0, (0, 0, w, h))
    for label in range(1, count):
        x, y, cw, ch, area = stats[label]
        if area < 0.01 * h * w:
            continue
        # Prefer the largest closed region, but penalise regions that are mostly
        # outside the long-stroke evidence (e.g. a large white margin).
        region = labels == label
        support = float(np.count_nonzero(region & (seed > 0))) / max(1, np.count_nonzero(region))
        score = area * (0.4 + min(1.0, support * 8))
        if score > best[0]:
            best = (score, label, (int(x), int(y), int(x + cw), int(y + ch)))

    # Long wall strokes are the most reliable evidence of the drawing extent.
    # Plans scanned to the paper edge often have an exterior wall opening that
    # connects a whole wing to the page background; flood fill then sees only
    # one closed wing and the old code cropped the rest of the building away.
    points = cv2.findNonZero((seed if seed.any() else binary).astype(np.uint8))
    hull = cv2.convexHull(points) if points is not None and len(points) >= 3 else None
    seed_bbox = cv2.boundingRect(hull) if hull is not None else (0, 0, w, h)

    if best[1] == 0:
        if hull is None:
            return (0, 0, w, h), np.empty((0, 1, 2), dtype=np.int32)
        x, y, cw, ch = seed_bbox
        notes.append("no closed building region; used convex hull of long wall strokes")
        return (int(x), int(y), int(x + cw), int(y + ch)), hull.reshape(-1, 1, 2)

    bx0, by0, bx1, by1 = best[2]
    sx, sy, sw, sh = seed_bbox
    # Reject a closed region that omits a substantial part of the wall evidence
    # (typically a wing whose boundary is open to the page edge).
    covers_seed = (bx1 - bx0) >= 0.85 * max(1, sw) and (by1 - by0) >= 0.85 * max(1, sh)
    if hull is not None and not covers_seed:
        notes.append("closed building region missed wall evidence; used long-stroke hull")
        return (int(sx), int(sy), int(sx + sw), int(sy + sh)), hull.reshape(-1, 1, 2)
    component = (labels == best[1]).astype(np.uint8)
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return best[2], np.empty((0, 1, 2), dtype=np.int32)
    contour = max(contours, key=cv2.contourArea)
    epsilon = 0.004 * max(h, w)
    contour = cv2.approxPolyDP(contour, epsilon, True)
    return best[2], contour


def preprocess(image_path: str, ocr_boxes: Sequence[Sequence[Sequence[float]]] | None = None) -> Preprocessed:
    rgb, downscale, original = load_working_image(image_path)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    paper = _estimate_paper(rgb)
    candidates = _build_candidates(rgb, gray, paper)
    ordered = sorted(candidates, key=lambda c: c.score, reverse=True)
    chosen = ordered[0]
    # Luminance is the most faithful ink mask.  Colour-distance / local-contrast
    # masks usually contain the same strokes plus an anti-aliasing halo; that
    # inflates their Hough score but can bridge thin gaps and merge rooms.  Keep
    # luminance unless it is clearly worse than the best alternative.
    luminance = next((candidate for candidate in candidates if candidate.name == "luminance"), None)
    if luminance is not None and chosen is not luminance and chosen.score > 0:
        if luminance.score >= 0.45 * chosen.score:
            chosen = luminance
    notes: list[str] = []
    if chosen.score < 0.8:
        notes.append("low architectural-line score; plan may be hand drawn or heavily annotated")
    ink, frame_count = _remove_frame(chosen.mask)
    # OCR runs on the original-resolution image; masks live in working pixels.
    inv_scale = 1.0 / max(downscale, 1e-9)
    working_boxes = [
        [[float(p[0]) * inv_scale, float(p[1]) * inv_scale] for p in box]
        for box in (ocr_boxes or [])
    ]
    ink, text_count = _remove_ocr_text(ink, working_boxes)
    # Remove components that are too small to be architectural strokes.
    count, labels, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
    min_area = max(4, int(0.00002 * ink.shape[0] * ink.shape[1]))
    kept = np.zeros_like(ink)
    rejected_small = 0
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            kept[labels == label] = 255
        else:
            rejected_small += 1
    ink = kept
    # Seed axes from the longest strokes before cropping.
    raw_lines = cv2.HoughLinesP(ink, 1, np.pi / 720, threshold=max(12, int(0.01 * min(ink.shape))),
                                minLineLength=max(20, int(0.03 * max(ink.shape))), maxLineGap=8)
    segments: list[tuple[tuple[float, float], tuple[float, float], float]] = []
    if raw_lines is not None:
        for x1, y1, x2, y2 in hough_segments(raw_lines):
            segments.append(((float(x1), float(y1)), (float(x2), float(y2)),
                             float(np.hypot(x2 - x1, y2 - y1))))
    axes = dominant_axes(segments)
    seed = _wall_seed(ink, axes)
    crop, footprint = _find_building_crop(ink, seed, notes)
    x0, y0, x1, y1 = crop
    if x1 - x0 < 20 or y1 - y0 < 20:
        crop = (0, 0, ink.shape[1], ink.shape[0])
        notes.append("building crop too small; kept full image")
    wall_mask, wall_centerline, solid_fraction = _solid_wall_masks(ink)
    if wall_centerline.any():
        notes.append(f"solid wall mode ({solid_fraction:.0%} thick strokes)")
    return Preprocessed(
        rgb=rgb, gray=gray, ink=ink, wall_seed=seed, candidates=ordered,
        paper_rgb=paper, chosen=chosen.name, crop=crop, footprint=footprint,
        downscale=downscale, source_size=original, notes=notes,
        rejected={"frames": frame_count, "textBoxes": text_count, "smallComponents": rejected_small},
        wall_mask=wall_mask, wall_centerline=wall_centerline,
        solid_wall_fraction=solid_fraction,
    )
