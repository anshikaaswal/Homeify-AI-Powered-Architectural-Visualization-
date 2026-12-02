"""Optional local OCR (RapidOCR / ONNX Runtime, fully offline).

OCR is used only for three things: removing labels from the wall mask, naming
rooms, and calibrating the pixel-to-metre scale from printed room areas or
dimensions.  If the dependency is missing the engine still runs and reports
that OCR evidence is unavailable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

import cv2
import numpy as np

SQFT_TO_SQM = 0.09290304
SQFT_PATTERN = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(?:sq\.?\s*ft|sqft|sq\s*ft|ft\s*2|ft²)", re.I)
SQM_PATTERN = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(?:sq\.?\s*m|sqm|sq\s*m|m\s*2|m²)", re.I)
FEET_INCH_PATTERN = re.compile(r"(\d{1,3})\s*['’]\s*(\d{1,2})\s*[\"”]?")
FEET_PATTERN = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*ft\b", re.I)
FEET_TIMES_PATTERN = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*(?:ft|')\s*[x×]\s*(\d{1,3}(?:\.\d+)?)\s*(?:ft|')?", re.I)

ROOM_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("bedroom", ("bedroom", "bed room", "master bedroom", "master bed", "bedr",
                 "guest room", "relax", "bed")),
    ("living", ("living", "live", "lounge", "drawing", "family room", "sitting")),
    ("dining", ("dining", "dinner")),
    ("kitchen", ("kitchen", "cook", "kit", "pantry")),
    ("bathroom", ("bathroom", "bath", "washroom", "restroom", "toilet", "wc", "powder")),
    ("utility", ("utility", "laundry", "wash area", "service")),
    ("balcony", ("balcony", "terrace", "deck")),
    ("porch", ("porch", "verandah", "veranda", "entry", "entrance", "foyer")),
    ("hallway", ("hall", "corridor", "passage", "lobby")),
    ("store", ("store", "storage")),
]


@dataclass
class OcrWord:
    text: str
    box: list[list[float]]
    confidence: float
    center: tuple[float, float]
    height: float
    orientation: str  # 'horizontal' or 'vertical'

    @property
    def clean(self) -> str:
        return re.sub(r"\s+", "", self.text).lower()


@dataclass
class OcrResult:
    available: bool
    words: list[OcrWord] = field(default_factory=list)
    areas_m2: list[tuple[float, tuple[float, float], str]] = field(default_factory=list)
    dimensions_m: list[tuple[float, tuple[float, float], str, str]] = field(default_factory=list)
    declared: dict[str, float] = field(default_factory=dict)
    room_labels: list[tuple[str, str, tuple[float, float]]] = field(default_factory=list)


_ENGINE: Any = None
_ENGINE_FAILED = False


def _engine() -> Any:
    global _ENGINE, _ENGINE_FAILED
    if _ENGINE is None and not _ENGINE_FAILED:
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
            _ENGINE = RapidOCR()
        except Exception:
            _ENGINE_FAILED = True
    return _ENGINE


def run_ocr(rgb: np.ndarray) -> OcrResult:
    engine = _engine()
    if engine is None:
        return OcrResult(available=False)
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    # Upscale small images: OCR is markedly more reliable on >= 1000 px text.
    scale = max(1.0, 1200.0 / max(image.shape[:2]))
    if scale > 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    try:
        raw, _ = engine(image)
    except Exception:
        return OcrResult(available=False)
    if not raw:
        return OcrResult(available=True)
    result = OcrResult(available=True)
    h, w = rgb.shape[:2]
    for entry in raw:
        try:
            box = [[float(p[0]) / scale, float(p[1]) / scale] for p in entry[0]]
            text = str(entry[1])
            confidence = float(entry[2])
        except Exception:
            continue
        pts = np.asarray(box)
        width = float(pts[:, 0].max() - pts[:, 0].min())
        height = float(pts[:, 1].max() - pts[:, 1].min())
        centre = (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
        orientation = "vertical" if height > width * 1.5 else "horizontal"
        word = OcrWord(text, box, confidence, centre, height, orientation)
        result.words.append(word)
        _parse_word(word, result, w, h)
    return result


def _parse_word(word: OcrWord, result: OcrResult, width: int, height: int) -> None:
    text = word.text.strip()
    clean = word.clean.replace("sqft", " sqft").replace("sqft", " sqft")
    # Areas (room labels and GFA/built-up area).
    for match in SQFT_PATTERN.finditer(text):
        value = float(match.group(1).replace(",", "")) * SQFT_TO_SQM
        result.areas_m2.append((value, word.center, text))
    for match in SQM_PATTERN.finditer(text):
        value = float(match.group(1).replace(",", ""))
        result.areas_m2.append((value, word.center, text))
    # Linear dimensions.
    for match in FEET_INCH_PATTERN.finditer(text):
        value = int(match.group(1)) * 0.3048 + int(match.group(2)) * 0.0254
        if 0.5 <= value <= 100:
            result.dimensions_m.append((value, word.center, text, word.orientation))
    for match in FEET_TIMES_PATTERN.finditer(text):
        for value in (float(match.group(1)), float(match.group(2))):
            if 0.5 <= value <= 100:
                result.dimensions_m.append((value * 0.3048, word.center, text, word.orientation))
    for match in FEET_PATTERN.finditer(text):
        value = float(match.group(1))
        if 0.5 <= value <= 100:
            result.dimensions_m.append((value * 0.3048, word.center, text, word.orientation))
    lowered = text.lower()
    if "gfa" in lowered or "built-up" in lowered or "built up area" in lowered:
        for value, _, _ in result.areas_m2[-2:]:
            result.declared["gfa_m2"] = value
    if "plot area" in lowered or "plot size" in lowered:
        for match in FEET_TIMES_PATTERN.finditer(text):
            result.declared["plot_w_m"] = float(match.group(1)) * 0.3048
            result.declared["plot_d_m"] = float(match.group(2)) * 0.3048
    if "road width" in lowered:
        match = FEET_PATTERN.search(text)
        if match:
            result.declared["road_width_m"] = float(match.group(1)) * 0.3048
    if "no. of floors" in lowered or "no of floors" in lowered:
        match = re.search(r"g\s*\+\s*(\d+)", lowered)
        if match:
            result.declared["floors"] = float(int(match.group(1)) + 1)
    # Room names.
    normalised = re.sub(r"[^a-z /]", " ", lowered)
    normalised = re.sub(r"\s+", " ", normalised).strip()
    for room_type, keywords in ROOM_PATTERNS:
        for keyword in keywords:
            if keyword in normalised and len(text) <= 42:
                result.room_labels.append((room_type, text.strip(), word.center))
                break


def match_room_labels(labels: Sequence[tuple[str, str, tuple[float, float]]],
                      polygons: Sequence[Any]) -> dict[int, list[tuple[str, str, float]]]:
    """Assign OCR labels to room indices using point-in-polygon + proximity."""
    assignments: dict[int, list[tuple[str, str, float]]] = {}
    from shapely.geometry import Point, Polygon
    shapes = []
    for poly in polygons:
        try:
            shapes.append(Polygon([tuple(p) for p in poly]))
        except Exception:
            shapes.append(None)
    for room_type, text, centre in labels:
        point = Point(centre[0], centre[1])
        best_index = None
        best_score = 1e18
        for index, shape in enumerate(shapes):
            if shape is None or shape.is_empty:
                continue
            if shape.covers(point):
                score = 0.0
            else:
                score = shape.distance(point)
                if score > max(30.0, 0.04 * max(shape.bounds[2] - shape.bounds[0], shape.bounds[3] - shape.bounds[1])):
                    continue
            if score < best_score:
                best_score = score
                best_index = index
        if best_index is not None:
            assignments.setdefault(best_index, []).append((room_type, text, best_score))
    return assignments
