"""Generate a pack of criteria-compliant blueprint templates.

Every plan follows ``docs/BLUEPRINT_FORMAT.md`` so it can be uploaded to Romify
as a known-good reference:

    .venv-3d\\Scripts\\python.exe scripts/make_blueprint_template.py

Outputs ``public/blueprint-templates/<slug>.png`` plus an ``overview.png``
contact sheet.  The 3BHK plan is also written to ``public/blueprint-template.png``
(the original single-template path).  Geometry is expressed in metres and
rendered at 100 px = 1 m so door/window symbols land in the pixel band the
detectors probe.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "public" / "blueprint-templates"

PX_PER_M = 100                    # 1 px = 1 cm (1:100)
MARGIN_PX = 60                    # white paper around the building
TITLE_AREA_PX = 280               # paper below the building for the title block
WALL_PX = 4                       # CAD line weight
CUT_PX = 10                       # white opening cut, wider than the wall
GLAZING_OFFSET = 7                # window panes, just outside a 4 px wall band
LEAF_NUDGE = 3                    # keeps the door leaf on a detector probe row

FONT_PATH = "C:/Windows/Fonts/arial.ttf"
if not Path(FONT_PATH).exists():
    FONT_PATH = "DejaVuSans.ttf"


# ---------------------------------------------------------------------------
# Plan model
# ---------------------------------------------------------------------------
Point = tuple[float, float]


@dataclass
class Plan:
    slug: str
    heading: str
    width: float
    height: float
    verticals: list[tuple[float, float, float]]      # x, y0, y1
    horizontals: list[tuple[float, float, float]]    # y, x0, x1
    rooms: list[tuple[str, list[Point]]]
    doors: list[tuple[Point, Point, int]]            # jamb A, jamb B, swing side
    windows: list[tuple[Point, Point]]
    plot: tuple[int, int]
    road_ft: int
    floors: str
    label_shift: dict[str, Point] = field(default_factory=dict)
    outline: list[Point] | None = None               # non-rectangular buildings


def polygon_area(points: list[Point]) -> float:
    area = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def sq_ft(m2: float) -> int:
    return int(round(m2 * 10.7639))


# ---------------------------------------------------------------------------
# Plan definitions (metres, origin = top-left inside corner of the building)
# ---------------------------------------------------------------------------
PLANS: list[Plan] = [
    Plan(
        slug="studio",
        heading="STUDIO APARTMENT - GROUND FLOOR",
        width=8.0,
        height=6.0,
        verticals=[(5.0, 0.0, 6.0)],
        horizontals=[(2.5, 5.0, 8.0), (4.0, 5.0, 8.0)],
        rooms=[
            ("LIVING / SLEEPING", [(0.0, 0.0), (5.0, 0.0), (5.0, 6.0), (0.0, 6.0)]),
            ("KITCHEN", [(5.0, 0.0), (8.0, 0.0), (8.0, 2.5), (5.0, 2.5)]),
            ("BATHROOM", [(5.0, 2.5), (8.0, 2.5), (8.0, 4.0), (5.0, 4.0)]),
            ("ENTRY", [(5.0, 4.0), (8.0, 4.0), (8.0, 6.0), (5.0, 6.0)]),
        ],
        doors=[
            ((8.0, 4.5), (8.0, 5.4), +1),          # outside -> entry
            ((5.0, 4.5), (5.0, 5.4), +1),          # entry -> living
            ((6.0, 4.0), (6.9, 4.0), -1),          # entry -> bathroom
            ((5.0, 1.0), (5.0, 1.9), -1),          # living -> kitchen
        ],
        windows=[
            ((0.0, 1.5), (0.0, 3.0)),              # living, side
            ((1.5, 0.0), (3.0, 0.0)),              # living, front
            ((5.8, 0.0), (7.3, 0.0)),              # kitchen, front
        ],
        plot=(25, 30),
        road_ft=20,
        floors="G+1",
        label_shift={"BATHROOM": (0.0, -0.45), "KITCHEN": (0.3, 0.0), "ENTRY": (-0.2, 0.0)},
    ),
    Plan(
        slug="1bhk",
        heading="1 BHK RESIDENCE - GROUND FLOOR",
        width=9.0,
        height=8.0,
        verticals=[(5.0, 0.0, 8.0), (7.0, 5.0, 8.0)],
        horizontals=[(5.0, 0.0, 9.0), (3.0, 5.0, 9.0)],
        rooms=[
            ("LIVING", [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)]),
            ("KITCHEN", [(5.0, 0.0), (9.0, 0.0), (9.0, 3.0), (5.0, 3.0)]),
            ("HALL", [(5.0, 3.0), (9.0, 3.0), (9.0, 5.0), (5.0, 5.0)]),
            ("BEDROOM", [(0.0, 5.0), (5.0, 5.0), (5.0, 8.0), (0.0, 8.0)]),
            ("BATHROOM", [(5.0, 5.0), (7.0, 5.0), (7.0, 8.0), (5.0, 8.0)]),
            ("UTILITY", [(7.0, 5.0), (9.0, 5.0), (9.0, 8.0), (7.0, 8.0)]),
        ],
        doors=[
            ((9.0, 3.5), (9.0, 4.4), +1),          # outside -> hall
            ((5.0, 3.5), (5.0, 4.4), +1),          # hall -> living
            ((6.0, 3.0), (6.9, 3.0), -1),          # hall -> kitchen
            ((1.5, 5.0), (2.4, 5.0), +1),          # living -> bedroom
            ((5.0, 6.0), (5.0, 6.9), +1),          # bedroom -> bathroom
            ((7.5, 5.0), (8.4, 5.0), +1),          # hall -> utility
        ],
        windows=[
            ((0.0, 1.5), (0.0, 3.0)),              # living, side
            ((1.5, 0.0), (3.0, 0.0)),              # living, front
            ((6.0, 0.0), (7.5, 0.0)),              # kitchen, front
            ((0.0, 6.0), (0.0, 7.5)),              # bedroom, side
            ((2.0, 8.0), (3.5, 8.0)),              # bedroom, rear
            ((5.5, 8.0), (6.5, 8.0)),              # bathroom, rear
            ((9.0, 6.0), (9.0, 7.5)),              # utility, side
        ],
        plot=(30, 40),
        road_ft=30,
        floors="G+1",
    ),
    Plan(
        slug="2bhk",
        heading="2 BHK RESIDENCE - GROUND FLOOR",
        width=10.0,
        height=9.0,
        verticals=[(5.0, 0.0, 4.5), (7.5, 0.0, 4.5), (4.0, 4.5, 9.0), (6.5, 4.5, 9.0)],
        horizontals=[(4.5, 0.0, 10.0), (6.8, 6.5, 10.0)],
        rooms=[
            ("LIVING", [(0.0, 0.0), (5.0, 0.0), (5.0, 4.5), (0.0, 4.5)]),
            ("KITCHEN", [(5.0, 0.0), (7.5, 0.0), (7.5, 4.5), (5.0, 4.5)]),
            ("BEDROOM 1", [(7.5, 0.0), (10.0, 0.0), (10.0, 4.5), (7.5, 4.5)]),
            ("BEDROOM 2", [(0.0, 4.5), (4.0, 4.5), (4.0, 9.0), (0.0, 9.0)]),
            ("HALL", [(4.0, 4.5), (6.5, 4.5), (6.5, 9.0), (4.0, 9.0)]),
            ("BATHROOM", [(6.5, 4.5), (10.0, 4.5), (10.0, 6.8), (6.5, 6.8)]),
            ("UTILITY", [(6.5, 6.8), (10.0, 6.8), (10.0, 9.0), (6.5, 9.0)]),
        ],
        doors=[
            ((0.0, 1.5), (0.0, 2.4), -1),          # outside -> living
            ((4.5, 4.5), (5.4, 4.5), +1),          # living -> hall
            ((4.0, 6.0), (4.0, 6.9), +1),          # hall -> bedroom 2
            ((6.5, 5.2), (6.5, 6.1), -1),          # hall -> bathroom
            ((6.5, 7.4), (6.5, 8.3), -1),          # hall -> utility
            ((5.0, 0.9), (5.0, 1.8), -1),          # living -> kitchen
            ((7.5, 1.3), (7.5, 2.2), -1),          # kitchen -> bedroom 1
        ],
        windows=[
            ((1.5, 0.0), (3.0, 0.0)),              # living, front
            ((5.5, 0.0), (7.0, 0.0)),              # kitchen, front
            ((7.8, 0.0), (9.3, 0.0)),              # bedroom 1, front
            ((0.0, 6.0), (0.0, 7.5)),              # bedroom 2, side
            ((1.5, 9.0), (3.0, 9.0)),              # bedroom 2, rear
            ((10.0, 5.2), (10.0, 6.5)),            # bathroom, side
            ((10.0, 7.4), (10.0, 8.7)),            # utility, side
        ],
        plot=(30, 40),
        road_ft=30,
        floors="G+1",
        label_shift={"BEDROOM 1": (0.0, 0.3), "BATHROOM": (0.15, 0.0)},
    ),
    Plan(
        slug="3bhk",
        heading="3 BHK RESIDENCE - GROUND FLOOR",
        width=12.0,
        height=9.0,
        verticals=[
            (6.0, 0.0, 4.5), (8.5, 0.0, 4.5),
            (3.5, 4.5, 9.0), (6.0, 4.5, 9.0), (9.5, 4.5, 9.0),
        ],
        horizontals=[(4.5, 0.0, 12.0), (6.8, 9.5, 12.0)],
        rooms=[
            ("LIVING", [(0.0, 0.0), (6.0, 0.0), (6.0, 4.5), (0.0, 4.5)]),
            ("KITCHEN", [(6.0, 0.0), (8.5, 0.0), (8.5, 4.5), (6.0, 4.5)]),
            ("BEDROOM 1", [(8.5, 0.0), (12.0, 0.0), (12.0, 4.5), (8.5, 4.5)]),
            ("BEDROOM 2", [(0.0, 4.5), (3.5, 4.5), (3.5, 9.0), (0.0, 9.0)]),
            ("HALL", [(3.5, 4.5), (6.0, 4.5), (6.0, 9.0), (3.5, 9.0)]),
            ("BEDROOM 3", [(6.0, 4.5), (9.5, 4.5), (9.5, 9.0), (6.0, 9.0)]),
            ("BATHROOM", [(9.5, 4.5), (12.0, 4.5), (12.0, 6.8), (9.5, 6.8)]),
            ("UTILITY", [(9.5, 6.8), (12.0, 6.8), (12.0, 9.0), (9.5, 9.0)]),
        ],
        doors=[
            ((0.0, 1.3), (0.0, 2.2), +1),          # outside -> living
            ((4.1, 4.5), (5.0, 4.5), +1),          # living -> hall
            ((3.5, 6.2), (3.5, 7.1), +1),          # hall -> bedroom 2
            ((6.0, 6.2), (6.0, 7.1), -1),          # hall -> bedroom 3
            ((9.5, 5.0), (9.5, 5.9), +1),          # bedroom 3 -> bathroom
            ((9.5, 7.4), (9.5, 8.3), +1),          # bedroom 3 -> utility
            ((6.0, 0.9), (6.0, 1.8), +1),          # living -> kitchen
            ((8.5, 1.3), (8.5, 2.2), -1),          # kitchen -> bedroom 1
        ],
        windows=[
            ((3.0, 0.0), (4.5, 0.0)),              # living, front
            ((6.9, 0.0), (8.4, 0.0)),              # kitchen, front
            ((9.5, 0.0), (11.0, 0.0)),             # bedroom 1, front
            ((1.0, 9.0), (2.5, 9.0)),              # bedroom 2, rear
            ((12.0, 5.0), (12.0, 6.5)),            # bathroom, side
            ((12.0, 7.4), (12.0, 8.9)),            # utility, side
        ],
        plot=(40, 60),
        road_ft=30,
        floors="G+1",
        label_shift={"BEDROOM 3": (0.35, 0.0)},
    ),
    Plan(
        slug="rowhouse",
        heading="ROW HOUSE - GROUND FLOOR",
        width=7.0,
        height=14.0,
        verticals=[(3.5, 4.5, 7.5), (4.5, 9.5, 14.0)],
        horizontals=[(4.5, 0.0, 7.0), (7.5, 0.0, 7.0), (9.5, 0.0, 7.0), (11.5, 4.5, 7.0)],
        rooms=[
            ("LIVING", [(0.0, 0.0), (7.0, 0.0), (7.0, 4.5), (0.0, 4.5)]),
            ("KITCHEN", [(0.0, 4.5), (3.5, 4.5), (3.5, 7.5), (0.0, 7.5)]),
            ("DINING", [(3.5, 4.5), (7.0, 4.5), (7.0, 7.5), (3.5, 7.5)]),
            ("HALL", [(0.0, 7.5), (7.0, 7.5), (7.0, 9.5), (0.0, 9.5)]),
            ("BEDROOM", [(0.0, 9.5), (4.5, 9.5), (4.5, 14.0), (0.0, 14.0)]),
            ("BATHROOM", [(4.5, 9.5), (7.0, 9.5), (7.0, 11.5), (4.5, 11.5)]),
            ("UTILITY", [(4.5, 11.5), (7.0, 11.5), (7.0, 14.0), (4.5, 14.0)]),
        ],
        doors=[
            ((0.0, 1.5), (0.0, 2.4), -1),          # outside -> living
            ((1.5, 4.5), (2.4, 4.5), +1),          # living -> kitchen
            ((4.5, 4.5), (5.4, 4.5), +1),          # living -> dining
            ((1.0, 7.5), (1.9, 7.5), +1),          # kitchen -> hall
            ((4.5, 7.5), (5.4, 7.5), +1),          # dining -> hall
            ((1.5, 9.5), (2.4, 9.5), +1),          # hall -> bedroom
            ((5.2, 9.5), (6.1, 9.5), +1),          # hall -> bathroom
            ((5.2, 11.5), (6.1, 11.5), +1),        # bathroom -> utility
        ],
        windows=[
            ((2.0, 0.0), (3.5, 0.0)),              # living, front
            ((7.0, 1.5), (7.0, 3.0)),              # living, side
            ((0.0, 5.0), (0.0, 6.5)),              # kitchen, side
            ((7.0, 5.0), (7.0, 6.5)),              # dining, side
            ((0.0, 10.5), (0.0, 12.0)),            # bedroom, side
            ((1.5, 14.0), (3.0, 14.0)),            # bedroom, rear
            ((7.0, 9.8), (7.0, 11.0)),             # bathroom, side
            ((7.0, 12.0), (7.0, 13.2)),            # utility, side
        ],
        plot=(20, 50),
        road_ft=20,
        floors="G+1",
        label_shift={"BATHROOM": (0.0, 0.3)},
    ),
    Plan(
        slug="office",
        heading="OFFICE - GROUND FLOOR",
        width=12.0,
        height=9.0,
        verticals=[
            (4.0, 0.0, 4.5), (8.5, 0.0, 4.5),
            (3.5, 6.0, 9.0), (6.0, 6.0, 9.0), (9.0, 6.0, 9.0),
        ],
        horizontals=[(4.5, 0.0, 12.0), (6.0, 0.0, 12.0)],
        rooms=[
            ("LOBBY", [(0.0, 0.0), (4.0, 0.0), (4.0, 4.5), (0.0, 4.5)]),
            ("OPEN OFFICE", [(4.0, 0.0), (8.5, 0.0), (8.5, 4.5), (4.0, 4.5)]),
            ("MANAGER CABIN", [(8.5, 0.0), (12.0, 0.0), (12.0, 4.5), (8.5, 4.5)]),
            ("CORRIDOR", [(0.0, 4.5), (12.0, 4.5), (12.0, 6.0), (0.0, 6.0)]),
            ("PANTRY", [(0.0, 6.0), (3.5, 6.0), (3.5, 9.0), (0.0, 9.0)]),
            ("TOILET", [(3.5, 6.0), (6.0, 6.0), (6.0, 9.0), (3.5, 9.0)]),
            ("STORE", [(6.0, 6.0), (9.0, 6.0), (9.0, 9.0), (6.0, 9.0)]),
            ("SERVER ROOM", [(9.0, 6.0), (12.0, 6.0), (12.0, 9.0), (9.0, 9.0)]),
        ],
        doors=[
            ((0.0, 1.5), (0.0, 2.4), -1),          # outside -> lobby
            ((4.0, 1.5), (4.0, 2.4), -1),          # lobby -> open office
            ((8.5, 1.5), (8.5, 2.4), -1),          # open office -> manager
            ((6.0, 4.5), (6.9, 4.5), +1),          # open office -> corridor
            ((1.5, 6.0), (2.4, 6.0), +1),          # corridor -> pantry
            ((4.0, 6.0), (4.9, 6.0), +1),          # corridor -> toilet
            ((7.0, 6.0), (7.9, 6.0), +1),          # corridor -> store
            ((9.5, 6.0), (10.4, 6.0), +1),         # corridor -> server
        ],
        windows=[
            ((1.0, 0.0), (2.5, 0.0)),              # lobby, front
            ((5.0, 0.0), (6.5, 0.0)),              # open office, front
            ((9.0, 0.0), (10.5, 0.0)),             # manager, front
            ((12.0, 1.5), (12.0, 3.0)),            # manager, side
            ((0.0, 7.0), (0.0, 8.5)),              # pantry, side
            ((7.0, 9.0), (8.5, 9.0)),              # store, rear
            ((12.0, 7.0), (12.0, 8.5)),            # server, side
        ],
        plot=(40, 60),
        road_ft=40,
        floors="G+2",
        label_shift={"MANAGER CABIN": (0.3, 0.0), "CORRIDOR": (-3.0, 0.0)},
    ),
]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def load_font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size)


def render(plan: Plan, out_path: Path) -> Image.Image:
    w_px = int(round(plan.width * PX_PER_M))
    h_px = int(round(plan.height * PX_PER_M))
    width = MARGIN_PX * 2 + w_px
    height = MARGIN_PX * 2 + h_px + TITLE_AREA_PX

    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    black = (0, 0, 0)
    white = (255, 255, 255)

    def px(x: float, y: float) -> tuple[int, int]:
        return (MARGIN_PX + int(round(x * PX_PER_M)),
                MARGIN_PX + int(round(y * PX_PER_M)))

    # Exterior shell.
    if plan.outline is None:
        cv2.rectangle(canvas, px(0.0, 0.0), px(plan.width, plan.height),
                      black, WALL_PX, cv2.LINE_8)
    else:
        ring = np.array([px(x, y) for x, y in plan.outline], dtype=np.int32)
        cv2.polylines(canvas, [ring], True, black, WALL_PX, cv2.LINE_8)

    # Interior partitions.
    for x, y0, y1 in plan.verticals:
        cv2.line(canvas, px(x, y0), px(x, y1), black, WALL_PX, cv2.LINE_8)
    for y, x0, x1 in plan.horizontals:
        cv2.line(canvas, px(x0, y), px(x1, y), black, WALL_PX, cv2.LINE_8)

    # Openings: cut a white slot wider than the wall so anti-aliased edges
    # cannot bridge the gap.
    for a, b, _side in plan.doors:
        cv2.line(canvas, px(*a), px(*b), white, CUT_PX, cv2.LINE_8)
    for a, b in plan.windows:
        cv2.line(canvas, px(*a), px(*b), white, CUT_PX, cv2.LINE_8)

    # Door symbols: leaf perpendicular to the wall + quarter-circle arc.
    for a, b, side in plan.doors:
        pa, pb = px(*a), px(*b)
        ax, ay = float(pa[0]), float(pa[1])
        bx, by = float(pb[0]), float(pb[1])
        length = float(math.hypot(bx - ax, by - ay))
        dx, dy = (bx - ax) / length, (by - ay) / length
        nx, ny = -dy * side, dx * side
        # Nudge 3 px into the opening: the detector snaps gap ends to the
        # anti-aliased wall profile and samples in ~6.5 px steps.
        leaf_x = ax + dx * LEAF_NUDGE
        leaf_y = ay + dy * LEAF_NUDGE
        tip = (int(round(leaf_x + nx * length)), int(round(leaf_y + ny * length)))
        cv2.line(canvas, (int(round(leaf_x)), int(round(leaf_y))), tip,
                 black, 2, cv2.LINE_AA)
        points = []
        for step in range(25):
            theta = math.radians(90.0 * step / 24.0)
            points.append((
                int(round(ax + length * (dx * math.cos(theta) + nx * math.sin(theta)))),
                int(round(ay + length * (dy * math.cos(theta) + ny * math.sin(theta)))),
            ))
        cv2.polylines(canvas, [np.array(points, dtype=np.int32)], False,
                      black, 2, cv2.LINE_AA)

    # Window symbols: two glazing lines just outside the wall band.
    for a, b in plan.windows:
        pa, pb = px(*a), px(*b)
        ax, ay = float(pa[0]), float(pa[1])
        bx, by = float(pb[0]), float(pb[1])
        length = float(math.hypot(bx - ax, by - ay))
        dx, dy = (bx - ax) / length, (by - ay) / length
        nx, ny = -dy, dx
        for offset in (-GLAZING_OFFSET, GLAZING_OFFSET):
            p0 = (int(round(ax + nx * offset)), int(round(ay + ny * offset)))
            p1 = (int(round(bx + nx * offset)), int(round(by + ny * offset)))
            cv2.line(canvas, p0, p1, black, 2, cv2.LINE_AA)

    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)

    # Room labels: name + printed area (drives automatic scale calibration).
    for name, polygon in plan.rooms:
        pts = [px(x, y) for x, y in polygon]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cx = sum(xs) / len(xs)
        cy = sum(ys) / len(ys)
        short_side = min(max(xs) - min(xs), max(ys) - min(ys)) / PX_PER_M
        if short_side >= 3.2:
            name_font, area_font = load_font(26), load_font(22)
        elif short_side >= 2.4:
            name_font, area_font = load_font(23), load_font(19)
        else:
            name_font, area_font = load_font(20), load_font(17)

        shift_x, shift_y = plan.label_shift.get(name, (0.0, 0.0))
        cx += shift_x * PX_PER_M
        cy += shift_y * PX_PER_M

        area_text = f"{sq_ft(polygon_area(polygon))} SQ FT"
        name_box = draw.textbbox((0, 0), name, font=name_font)
        area_box = draw.textbbox((0, 0), area_text, font=area_font)
        name_w, name_h = name_box[2] - name_box[0], name_box[3] - name_box[1]
        area_w, area_h = area_box[2] - area_box[0], area_box[3] - area_box[1]
        block_h = name_h + area_h + 6
        top = cy - block_h / 2
        draw.text((cx - name_w / 2, top), name, fill=(0, 0, 0), font=name_font)
        draw.text((cx - area_w / 2, top + name_h + 6), area_text,
                  fill=(0, 0, 0), font=area_font)

    # Title block: declared GFA, plot, road and floors.
    footprint = polygon_area(plan.outline) if plan.outline else plan.width * plan.height
    title_font = load_font(30)
    body_font = load_font(24)
    tx = MARGIN_PX
    ty = MARGIN_PX + h_px + 30
    draw.text((tx, ty), plan.heading, fill=(0, 0, 0), font=title_font)
    lines = [
        f"GFA {sq_ft(footprint)} SQ FT",
        f"PLOT AREA {plan.plot[0]} FT x {plan.plot[1]} FT",
        f"ROAD WIDTH {plan.road_ft} FT",
        f"NO. OF FLOORS {plan.floors}",
        "SCALE 1:100",
    ]
    for index, line in enumerate(lines):
        draw.text((tx, ty + 48 + index * 32), line, fill=(0, 0, 0), font=body_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, format="PNG", optimize=True)
    return image


def make_overview(images: list[tuple[str, Image.Image]], out_path: Path) -> None:
    cell_w, cell_h = 560, 600
    cols = 2
    rows = math.ceil(len(images) / cols)
    sheet = Image.new("RGB", (cols * cell_w + 40, rows * cell_h + 40), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    label_font = load_font(22)
    for index, (slug, image) in enumerate(images):
        row, col = divmod(index, cols)
        x = 20 + col * cell_w
        y = 20 + row * cell_h
        draw.text((x + 12, y + 10), slug.upper(), fill=(0, 0, 0), font=label_font)
        thumb = image.copy()
        thumb.thumbnail((cell_w - 24, cell_h - 70), Image.LANCZOS)
        sheet.paste(thumb, (x + (cell_w - thumb.width) // 2, y + 50))
    sheet.save(out_path, format="PNG", optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="render one plan slug (default: all)")
    parser.add_argument("--list", action="store_true", help="list plan slugs")
    args = parser.parse_args()

    if args.list:
        for plan in PLANS:
            print(plan.slug)
        return

    selected = [p for p in PLANS if not args.only or p.slug == args.only]
    if not selected:
        raise SystemExit(f"Unknown plan {args.only!r}; use --list")

    rendered: list[tuple[str, Image.Image]] = []
    for plan in selected:
        path = OUT_DIR / f"{plan.slug}.png"
        image = render(plan, path)
        rendered.append((plan.slug, image))
        print(f"Wrote {path} ({image.width}x{image.height} px, {path.stat().st_size} bytes)")
        if plan.slug == "3bhk":
            legacy = ROOT / "public" / "blueprint-template.png"
            image.save(legacy, format="PNG", optimize=True)
            print(f"Wrote {legacy} (3BHK reference copy)")

    if len(rendered) > 1:
        overview = OUT_DIR / "overview.png"
        make_overview(rendered, overview)
        print(f"Wrote {overview} ({overview.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
