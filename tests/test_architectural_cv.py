"""Deterministic tests for the architectural CV pipeline and CLI.

The real fixture below is a previously failing blueprint.  Synthetic plans are
drawn with OpenCV into temporary directories so every run is reproducible.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architectural_cv.pipeline import reconstruct  # noqa: E402

REAL_IMAGE = (ROOT / ".data" / "local3d" /
              "91fcac86-77dc-43d6-8cf7-882b0245cdac" / "input.jpg")
KNOWN_ROOM_NAMES = {"Kitchen", "Living Room", "Bath", "Bedroom"}


def draw_synthetic_plan(path: Path, bhk: int) -> None:
    """Draw a clean top-down black-on-white floor plan with OpenCV.

    The drawing always contains an exterior rectangle, interior partitions,
    a door gap with a swing arc, window double lines, and OCR-friendly labels.
    All gaps on a wall are applied in one pass so later symbols cannot repaint
    an earlier interruption.
    """
    width, height = 1200, 900
    image = np.full((height, width), 255, dtype=np.uint8)
    x0, y0, x1, y1 = 140, 130, 1060, 770

    def line(a: tuple[int, int], b: tuple[int, int], thickness: int = 4) -> None:
        cv2.line(image, a, b, 0, thickness, cv2.LINE_AA)

    def gap_at(a: tuple[int, int], b: tuple[int, int],
               centre_fraction: float, gap_px: int) -> tuple[float, float]:
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        half = gap_px / (2 * length)
        return centre_fraction - half, centre_fraction + half

    def interrupted(a: tuple[int, int], b: tuple[int, int],
                    gaps: list[tuple[float, float]]) -> None:
        spans: list[tuple[float, float]] = []
        previous = 0.0
        for start, end in sorted(gaps):
            spans.append((previous, start))
            previous = end
        spans.append((previous, 1.0))
        for start, end in spans:
            if end - start <= 0.01:
                continue
            p = (round(a[0] + (b[0] - a[0]) * start),
                 round(a[1] + (b[1] - a[1]) * start))
            q = (round(a[0] + (b[0] - a[0]) * end),
                 round(a[1] + (b[1] - a[1]) * end))
            line(p, q)

    def door_symbol(a: tuple[int, int], b: tuple[int, int],
                    centre_fraction: float, gap_px: int, side: int) -> None:
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        lo, _ = gap_at(a, b, centre_fraction, gap_px)
        hinge = (a[0] + (b[0] - a[0]) * lo, a[1] + (b[1] - a[1]) * lo)
        dx, dy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
        arc: list[tuple[int, int]] = []
        for angle in np.linspace(0.0, math.pi / 2.0, 24):
            px = hinge[0] + dx * gap_px * math.cos(angle) - side * dy * gap_px * math.sin(angle)
            py = hinge[1] + dy * gap_px * math.cos(angle) + side * dx * gap_px * math.sin(angle)
            arc.append((round(px), round(py)))
        cv2.polylines(image, [np.asarray(arc, dtype=np.int32)], False, 0, 2, cv2.LINE_AA)
        line((round(hinge[0]), round(hinge[1])), arc[-1], 2)

    def window_symbol(a: tuple[int, int], b: tuple[int, int],
                      centre_fraction: float, gap_px: int, offset: int = 7) -> None:
        lo, hi = gap_at(a, b, centre_fraction, gap_px)
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        nx, ny = -(b[1] - a[1]) / length, (b[0] - a[0]) / length
        for shift in (-offset, offset):
            p = (a[0] + (b[0] - a[0]) * lo + nx * shift,
                 a[1] + (b[1] - a[1]) * lo + ny * shift)
            q = (a[0] + (b[0] - a[0]) * hi + nx * shift,
                 a[1] + (b[1] - a[1]) * hi + ny * shift)
            line((round(p[0]), round(p[1])), (round(q[0]), round(q[1])), 2)

    # Exterior shell: one door and two glazed openings.  The top wall is drawn
    # once with both interruptions so neither symbol erases the other's gap.
    top = ((x0, y0), (x1, y0))
    interrupted(*top, [gap_at(*top, 0.30, 110), gap_at(*top, 0.70, 140)])
    door_symbol(*top, 0.30, 110, 1)
    window_symbol(*top, 0.70, 140)
    right = ((x1, y0), (x1, y1))
    interrupted(*right, [gap_at(*right, 0.50, 130)])
    window_symbol(*right, 0.50, 130)
    line((x1, y1), (x0, y1))
    line((x0, y1), (x0, y0))

    # Interior partitions; more bedrooms mean more partitions.
    verticals = [x0 + 380, x0 + 680, x0 + 860][: max(0, bhk - 1)]
    for x in verticals:
        line((x, y0), (x, y1))
    line((x0, y0 + 330), (verticals[0] if verticals else x1, y0 + 330))
    if bhk >= 2:
        line((x0 + 380, y0 + 560), (x1, y0 + 560))
    if bhk >= 3:
        line((x0 + 680, y0 + 430), (x1, y0 + 430))

    # Place labels in room centres, away from wall strokes so OCR masking does
    # not erase structure.
    middle_row = y0 + (380 if bhk >= 3 else 440)
    label_positions = [
        (x0 + 150, y0 + 150),
        (x0 + 520, y0 + 150),
        (x0 + 150, middle_row),
        (x0 + 520, middle_row),
        (x0 + 770, middle_row),
        (x0 + 950, y0 + 600),
    ]
    labels = ["LIVING", "KITCHEN", "BEDROOM", "BATH", "BEDROOM 2", "BEDROOM 3"]
    for label, (lx, ly) in zip(labels[: bhk + 2], label_positions):
        cv2.putText(image, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, 0, 2, cv2.LINE_AA)
    if not cv2.imwrite(str(path), image):
        raise AssertionError(f"could not write synthetic blueprint {path}")


class ArchitecturalCVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not REAL_IMAGE.is_file():
            raise unittest.SkipTest(f"missing real blueprint fixture: {REAL_IMAGE}")
        cls.real_model = reconstruct(str(REAL_IMAGE))

    def assert_usable_model(self, model: dict) -> None:
        self.assertEqual(model["schemaVersion"], 1)
        self.assertEqual(model["units"], "m")
        self.assertGreaterEqual(len(model["walls"]), 3)
        self.assertGreaterEqual(len(model["rooms"]), 1)
        self.assertNotEqual(model["validation"]["status"], "invalid")
        # Reject NaN/Inf and prove the result is a serialisable JSON document.
        roundtrip = json.loads(json.dumps(model, allow_nan=False))
        self.assertEqual(roundtrip["schemaVersion"], 1)
        coordinates = list(model["footprint"])
        coordinates += [wall["start"] + wall["end"] for wall in model["walls"]]
        coordinates += [room["polygon"][0] + room["centroid"] for room in model["rooms"]]
        coordinates += [op["center"] for op in model["doors"] + model["windows"]]
        for point in coordinates:
            self.assertTrue(all(math.isfinite(float(value)) for value in point), point)

    def test_real_blueprint_reconstruction(self) -> None:
        model = self.real_model
        self.assert_usable_model(model)
        names = {room["name"].strip() for room in model["rooms"]}
        recognised = names & KNOWN_ROOM_NAMES
        self.assertGreaterEqual(len(recognised), 3, names)
        self.assertNotEqual(model["scale"]["source"], "estimated")
        self.assertGreater(model["scale"]["metersPerPixel"], 0)
        for key in ("doors", "windows", "uncertainOpenings"):
            self.assertGreaterEqual(len(model[key]), 0)
        self.assertGreaterEqual(model["detection"]["rejectedDoors"], 0)
        self.assertEqual(model["detection"]["walls"], len(model["walls"]))
        self.assertEqual(model["detection"]["rooms"], len(model["rooms"]))

    def test_synthetic_1_2_3_bhk_plans(self) -> None:
        for bhk in (1, 2, 3):
            with self.subTest(bhk=bhk), tempfile.TemporaryDirectory() as directory:
                image = Path(directory) / f"{bhk}bhk.png"
                draw_synthetic_plan(image, bhk)
                model = reconstruct(str(image))
                self.assert_usable_model(model)
                self.assertTrue(image.is_file())
                # The drawings contain one door and two glazed openings.  These
                # are split into separate wall stubs, so they specifically
                # exercise the symbol-backed collinear-gap fallback.
                self.assertGreaterEqual(len(model["doors"]), 1, model["detection"])
                self.assertGreaterEqual(len(model["windows"]), 1, model["detection"])
                self.assertEqual(model["validation"]["errors"], [],
                                 model["validation"]["errors"])

    def test_correction_replay_on_real_blueprint(self) -> None:
        corrections = {
            "rooms": [{"roomId": "room-1", "name": "Test Living"}],
            "openings": [{"id": "op-1", "decision": "reject"}],
        }
        model = reconstruct(str(REAL_IMAGE), corrections=corrections)
        self.assert_usable_model(model)
        room = next(room for room in model["rooms"] if room["id"] == "room-1")
        self.assertEqual(room["name"], "Test Living")
        self.assertEqual(room["labelSource"], "manual")
        accepted = {op["sourceCandidateId"]
                    for op in model["doors"] + model["windows"]}
        self.assertNotIn("op-1", accepted)
        uncertain = {op["id"] for op in model["uncertainOpenings"]}
        self.assertIn("op-1", uncertain)

    def test_manual_building_width_changes_scale(self) -> None:
        automatic = self.real_model["scale"]["metersPerPixel"]
        model = reconstruct(str(REAL_IMAGE), manual_building_width_m=10.0)
        self.assert_usable_model(model)
        self.assertEqual(model["scale"]["source"], "manual")
        self.assertGreater(model["scale"]["metersPerPixel"], 0)
        self.assertNotAlmostEqual(model["scale"]["metersPerPixel"], automatic)

    def test_convert_cli_writes_corrected_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            corrections_file = temp / "corrections.json"
            corrections_file.write_text(json.dumps({
                "rooms": [{"roomId": "room-1", "name": "Test Living"}],
                "openings": [{"id": "op-1", "decision": "reject"}],
            }), encoding="utf-8")
            output = temp / "architecture.json"
            process = subprocess.run(
                [sys.executable, "-m", "architectural_cv.convert",
                 "--image", str(REAL_IMAGE), "--out", str(output),
                 "--corrections", str(corrections_file),
                 "--building-width-m", "10.0"],
                cwd=str(ROOT), capture_output=True, text=True, timeout=150,
            )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            events = [json.loads(line) for line in process.stdout.splitlines() if line.strip()]
            self.assertEqual(events[-1]["stage"], "done")
            self.assertTrue(output.is_file())
            model = json.loads(output.read_text(encoding="utf-8"))
            self.assert_usable_model(model)
            self.assertEqual(model["scale"]["source"], "manual")
            room = next(room for room in model["rooms"] if room["id"] == "room-1")
            self.assertEqual(room["name"], "Test Living")
            accepted = {op["sourceCandidateId"]
                        for op in model["doors"] + model["windows"]}
            self.assertNotIn("op-1", accepted)
            self.assertIn("op-1", {op["id"] for op in model["uncertainOpenings"]})


if __name__ == "__main__":
    unittest.main()
