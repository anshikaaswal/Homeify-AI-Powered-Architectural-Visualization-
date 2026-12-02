"""Deterministic, preliminary building-rule assessment.

The engine deliberately does NOT hard-code regulatory limits it cannot verify.
Limits may be supplied through ``rules/local_rules.json`` (NBC 2016 / state /
municipal / authority provisions adopted for the project).  Without a configured
limit the check reports UNABLE TO VERIFY or NEEDS INFORMATION with the relevant
provision reference.  Checks that compare the drawing against its own declared
data (GFA, building size, number of floors, declared setbacks) are evaluated
normally.  Output is a preliminary screening, not an approval.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RULES_PATH = Path(__file__).with_name("rules") / "local_rules.json"

DEFAULT_RULES: dict[str, Any] = {
    "description": "Adopted NBC 2016 / state / municipal limits. Empty by default: "
                   "supply verified values before using results for design decisions.",
    "limits": {},
    "references": {
        "room_area": "NBC 2016 Part 3, Section 3 (Residential Buildings) - habitable room areas",
        "room_width": "NBC 2016 Part 3, Section 3 - minimum room dimensions",
        "ceiling_height": "NBC 2016 Part 3, Section 3 - height of rooms",
        "door_width": "NBC 2016 Part 3, Section 3 / Part 4 - clear opening widths",
        "corridor_width": "NBC 2016 Part 4, Section 4 - exit access corridors",
        "lighting_ventilation": "NBC 2016 Part 3, Section 3 - lighting and ventilation",
        "kitchen": "NBC 2016 Part 3, Section 3 - kitchen requirements",
        "bathroom": "NBC 2016 Part 3, Section 3 - bathroom/water-closet requirements",
        "setback": "State/Municipal building bye-laws - setbacks",
        "ground_coverage": "State/Municipal building bye-laws - ground coverage",
        "far": "State/Municipal building bye-laws / development authority - FAR/FSI",
        "building_height": "State/Municipal building bye-laws - building height",
        "stair": "NBC 2016 Part 4 - staircases and means of egress",
        "fire": "NBC 2016 Part 4 - fire and life safety",
        "parking": "State/Municipal bye-laws - parking requirements",
        "accessibility": "NBC 2016 Part 3, Section 3 - barrier-free design",
    },
}


def load_rules() -> dict[str, Any]:
    try:
        if RULES_PATH.exists():
            data = json.loads(RULES_PATH.read_text(encoding="utf-8"))
            merged = dict(DEFAULT_RULES)
            merged["limits"] = dict(data.get("limits", {}))
            merged["references"].update(data.get("references", {}))
            return merged
    except Exception:
        pass
    return DEFAULT_RULES


def _result(id_: str, label: str, status: str, detail: str, **extra: Any) -> dict[str, Any]:
    return {"id": id_, "label": label, "status": status, "detail": detail, **extra}


def assess_compliance(model: dict[str, Any]) -> dict[str, Any]:
    rules = load_rules()
    limits: dict[str, Any] = rules.get("limits", {})
    references: dict[str, Any] = rules.get("references", {})
    rooms = model.get("rooms", [])
    doors = model.get("doors", [])
    windows = model.get("windows", [])
    scale = model.get("scale", {})
    verified_scale = scale.get("source") != "estimated"
    results: list[dict[str, Any]] = []
    declared = dict(model.get("declaredData", {}) or {})

    def limit_for(key: str) -> Any:
        entry = limits.get(key)
        if isinstance(entry, dict):
            return entry.get("value")
        return entry

    def clause(key: str) -> str:
        entry = limits.get(key)
        if isinstance(entry, dict) and entry.get("clause"):
            return str(entry["clause"])
        return str(references.get(key, ""))

    def measured_check(id_: str, label: str, values: list[float], key: str, detail: str) -> None:
        limit = limit_for(key)
        if not verified_scale or not values:
            results.append(_result(
                id_, label, "UNABLE TO VERIFY",
                "No verified scale or no measurable geometry" if not verified_scale else "No applicable geometry found",
                value=round(min(values), 3) if values else None, limit=limit, clause=clause(key)))
        elif limit is None:
            results.append(_result(
                id_, label, "NEEDS INFORMATION",
                f"{detail}. No verified local limit configured for this jurisdiction.",
                value=round(min(values), 3), clause=clause(key)))
        else:
            passed = all(v >= float(limit) if key not in ("far", "ground_coverage", "building_height")
                         else v <= float(limit) for v in values)
            results.append(_result(
                id_, label, "PASS" if passed else "FAIL", detail,
                value=round(min(values), 3), limit=limit, clause=clause(key)))

    # Drawing self-consistency (independent of external code limits).
    gfa = declared.get("gfa_m2")
    room_area = sum(float(r.get("area", 0)) for r in rooms)
    if gfa and verified_scale and room_area > 0:
        error = abs(room_area - float(gfa)) / float(gfa)
        results.append(_result("declared-area", "Declared built-up area vs detected rooms",
                               "PASS" if error <= 0.12 else "WARNING",
                               f"Detected {room_area:.1f} m2, declared {float(gfa):.1f} m2 "
                               f"({error:.0%} difference)", value=round(room_area, 2), limit=float(gfa)))
    else:
        results.append(_result("declared-area", "Declared built-up area vs detected rooms",
                               "NEEDS INFORMATION", "No declared area in the drawing or no verified scale"))

    measured_check("room-area", "Habitable room areas",
                   [float(r.get("area", 0)) for r in rooms if r.get("type") in
                    ("bedroom", "living", "dining", "kitchen")], "room_area",
                   "Smallest measured habitable room area")
    measured_check("room-width", "Minimum room width",
                   [float(r.get("width", 0)) for r in rooms if r.get("type") != "unknown"], "room_width",
                   "Smallest measured room dimension")
    measured_check("ceiling-height", "Ceiling height",
                   [float(model.get("wallHeight", 2.8))], "ceiling_height", "Modelled wall height")
    measured_check("door-width", "Door clear width",
                   [float(d.get("width", 0)) for d in doors], "door_width", "Narrowest detected door")

    corridors = [float(r.get("width", 0)) for r in rooms if r.get("type") == "hallway"]
    if not corridors:
        results.append(_result("corridor-width", "Corridor width", "NOT APPLICABLE",
                               "No separate corridor detected"))
    else:
        measured_check("corridor-width", "Corridor width", corridors, "corridor_width",
                       "Narrowest detected corridor")

    # Lighting and ventilation: geometric proxy only, never presented as a code approval.
    exterior_rooms = [r for r in rooms if r.get("type") not in ("bathroom", "toilet", "store", "utility", "unknown")]
    unlit = [r["id"] for r in exterior_rooms if not r.get("windowIds")]
    results.append(_result(
        "lighting-ventilation", "Natural light and ventilation openings",
        "WARNING" if unlit else ("PASS" if exterior_rooms else "NEEDS INFORMATION"),
        "No opening detected in: " + ", ".join(unlit) if unlit else
        "Every principal room has at least one detected opening",
        clause=clause("lighting_ventilation")))

    for room_type, key, label in (
        ("kitchen", "kitchen", "Kitchen requirements"),
        ("bathroom", "bathroom", "Bathroom / WC requirements"),
    ):
        areas = [float(r.get("area", 0)) for r in rooms if r.get("type") == room_type]
        if not areas:
            results.append(_result(key, label, "NOT APPLICABLE", f"No {room_type} detected"))
        else:
            measured_check(key, label, areas, key, f"Smallest {room_type} area")

    footprint_area = 0.0
    try:
        from shapely.geometry import Polygon
        poly = Polygon([tuple(p) for p in model.get("footprint", [])])
        footprint_area = float(poly.area) if poly.is_valid else 0.0
    except Exception:
        pass
    plot_w, plot_d = declared.get("plot_w_m"), declared.get("plot_d_m")
    floors = declared.get("floors", 1)
    if plot_w and plot_d and footprint_area > 0:
        plot_area = float(plot_w) * float(plot_d)
        coverage = footprint_area / plot_area
        far = coverage * float(floors)
        results.append(_result("ground-coverage", "Ground coverage", "NEEDS INFORMATION",
                               f"Computed {coverage:.2%} of the declared plot",
                               value=round(coverage, 3), limit=limit_for("ground_coverage"),
                               clause=clause("ground_coverage")))
        results.append(_result("far", "FAR / FSI", "NEEDS INFORMATION",
                               f"Computed {far:.2f} using {int(floors)} declared floor(s)",
                               value=round(far, 3), limit=limit_for("far"), clause=clause("far")))
    else:
        for id_, label in (("ground-coverage", "Ground coverage"), ("far", "FAR / FSI")):
            results.append(_result(id_, label, "NEEDS INFORMATION",
                                   "Plot dimensions / floor count are required"))

    for id_, label, need, key in (
        ("setback", "Setbacks", "plot boundary and declared setbacks", "setback"),
        ("building-height", "Building height", "number of floors and floor-to-floor heights", "building_height"),
        ("stair", "Staircase requirements", "stair geometry and occupancy", "stair"),
        ("fire", "Fire and life safety", "means of egress, exits and occupancy", "fire"),
        ("parking", "Parking", "plot area, occupancy and local parking norm", "parking"),
        ("accessibility", "Accessibility", "entry levels and accessible route details", "accessibility"),
    ):
        results.append(_result(id_, label, "UNABLE TO VERIFY",
                               f"Requires {need}; no verified local limit applied", clause=clause(key)))

    return {
        "status": "preliminary",
        "results": results,
        "note": "Preliminary screening only - not an official building approval. "
                "Code limits are not asserted unless a verified local rule file is supplied.",
        "inputs": {
            "scaleSource": scale.get("source"),
            "plotWidthM": plot_w,
            "plotDepthM": plot_d,
            "declaredFloors": floors,
            "detectedRooms": len(rooms),
        },
    }
