"""Pixel-to-metre calibration.

Scale is *measured* whenever the blueprint carries printed areas or dimension
strings.  When it does not, the engine reports an explicitly 'estimated' scale
for visualisation only; compliance checks that need verified dimensions are
then reported as NEEDS INFORMATION.  A user-supplied manual calibration always
wins.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .geometry import distance, point_segment_distance


@dataclass
class ScaleEstimate:
    meters_per_pixel: float
    source: str
    confidence: float
    candidates: list[dict[str, Any]] = field(default_factory=list)
    note: str | None = None


def _robust(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(np.median(values))


def estimate_scale(
    rooms: Sequence[dict[str, Any]],
    walls: Sequence[object],
    ocr: object,
    footprint_area_px: float,
    manual_meters_per_pixel: float | None = None,
    manual_building_width_m: float | None = None,
    footprint_width_px: float = 0.0,
) -> ScaleEstimate:
    candidates: list[dict[str, Any]] = []
    area_values: list[float] = []
    area_labels = getattr(ocr, "areas_m2", []) or []
    declared = getattr(ocr, "declared", {}) or {}
    gfa = declared.get("gfa_m2")
    if gfa and footprint_area_px > 0:
        value = math.sqrt(float(gfa) / footprint_area_px)
        area_values.append(value)
        candidates.append({"source": "gfa", "metersPerPixel": value,
                           "evidence": f"declared GFA {gfa:.2f} m2 / footprint"})
    for area_m2, centre, text in area_labels:
        if gfa and (abs(area_m2 - float(gfa)) < 0.05 or "gfa" in text.lower() or "built-up" in text.lower()):
            continue
        if area_m2 < 1.0 or area_m2 > 2000:
            continue
        best_room = None
        best_score = 1e18
        for room in rooms:
            d = distance(centre, room["centroidPx"])
            if d < best_score:
                best_score = d
                best_room = room
        if best_room is None or best_score > 0.15 * max(1.0, math.sqrt(footprint_area_px)):
            continue
        room_area_px = float(best_room.get("areaPx", 0))
        if room_area_px <= 0:
            continue
        value = math.sqrt(area_m2 / room_area_px)
        area_values.append(value)
        candidates.append({"source": "ocr-area", "metersPerPixel": value,
                           "evidence": f"{text} -> {best_room['id']}"})
    dimension_values: list[float] = []
    for metres, centre, text, orientation in getattr(ocr, "dimensions_m", []) or []:
        if "plot" in text.lower() or "road" in text.lower() or "setback" in text.lower():
            continue
        best = None
        best_score = 1e18
        for wall in walls:
            d, t = point_segment_distance(centre, wall.start, wall.end)  # type: ignore[attr-defined]
            length_px = distance(wall.start, wall.end)  # type: ignore[attr-defined]
            angle = abs(math.atan2(wall.end[1] - wall.start[1], wall.end[0] - wall.start[0]))  # type: ignore[attr-defined]
            axis_mismatch = min(abs(angle - (math.pi / 2 if orientation == "vertical" else 0.0)),
                                abs(angle - (0.0 if orientation == "vertical" else math.pi / 2)))
            score = d + axis_mismatch * 40.0
            if length_px < 20:
                score += 1000
            if score < best_score:
                best_score = score
                best = (wall, length_px)
        if best is None or best_score > 24:
            continue
        wall, length_px = best
        if length_px <= 0:
            continue
        value = float(metres) / length_px
        if 0.005 <= value <= 0.15:
            dimension_values.append(value)
            candidates.append({"source": "ocr-dimension", "metersPerPixel": value,
                               "evidence": f"{text} -> {wall.id}"})  # type: ignore[attr-defined]
    # A manual value is accepted only when it describes a plausible building.
    # A typo such as "1" for building width used to produce a 0.4 m footprint,
    # which then failed validation and silently suppressed every door and piece
    # of furniture (their size filters are in metres).  Fall back to automatic
    # calibration instead of failing the whole generation.
    manual_notes: list[str] = []

    def plausible_width(width_m: float) -> bool:
        return 1.5 <= width_m <= 300.0

    if manual_meters_per_pixel and manual_meters_per_pixel > 0:
        mpp = float(manual_meters_per_pixel)
        if footprint_width_px > 0:
            width_m = mpp * footprint_width_px
            accepted = plausible_width(width_m)
        else:
            width_m = 0.0
            accepted = 1e-5 <= mpp <= 0.5
        if accepted:
            candidates.insert(0, {"source": "manual", "metersPerPixel": mpp,
                                  "evidence": "user calibration"})
            return ScaleEstimate(mpp, "manual", 1.0, candidates)
        manual_notes.append(
            f"Ignored manual scale {mpp:.5f} m/px because it would make the "
            f"building {width_m:.1f} m wide; using automatic calibration.")
    if manual_building_width_m and manual_building_width_m > 0 and footprint_width_px > 0:
        width_m = float(manual_building_width_m)
        if plausible_width(width_m):
            value = width_m / footprint_width_px
            candidates.insert(0, {"source": "manual", "metersPerPixel": value,
                                  "evidence": f"known building width {width_m} m"})
            return ScaleEstimate(value, "manual", 1.0, candidates)
        manual_notes.append(
            f"Ignored manual building width {width_m:.1f} m because it is not "
            f"a plausible building size; using automatic calibration.")

    def with_manual_note(estimate: ScaleEstimate) -> ScaleEstimate:
        if manual_notes:
            note = "; ".join(manual_notes)
            estimate.note = f"{estimate.note}; {note}" if estimate.note else note
        return estimate

    measured = area_values if area_values else dimension_values
    if measured:
        first = _robust(measured)
        assert first is not None
        inliers = [v for v in measured if abs(v - first) <= 0.30 * first]
        value = _robust(inliers) or first
        spread = float(np.median(np.abs(np.array(inliers) - value))) / max(value, 1e-9)
        confidence = min(0.95, 0.68 + 0.22 * min(1.0, len(inliers) / 3) - 0.3 * spread)
        source = "ocr-area" if area_values else "ocr-dimension"
        return with_manual_note(ScaleEstimate(
            float(value), source, max(0.4, confidence), candidates,
            note=f"{len(inliers)}/{len(measured)} consistent printed measurement(s), "
                 f"median spread {spread:.1%}",
        ))
    # Visualisation-only fallback. Never used to assert building-code compliance.
    if footprint_width_px > 0:
        value = 11.0 / footprint_width_px
        return with_manual_note(ScaleEstimate(
            value, "estimated", 0.15, candidates,
            note="No printed dimensions found; nominal 11 m building width "
                 "used for the 3D preview only. Supply manual calibration "
                 "for compliance checks.",
        ))
    return with_manual_note(ScaleEstimate(
        0.01, "estimated", 0.0, candidates, note="No scale evidence",
    ))
