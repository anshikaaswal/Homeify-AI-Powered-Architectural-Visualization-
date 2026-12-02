"""CLI entry point used by the Node server.

Usage:
  python -m architectural_cv.convert --image <path> --out <architecture.json>
          [--debug-dir <dir>] [--meters-per-pixel <value>]
          [--building-width-m <value>] [--wall-height-m <value>]
          [--corrections <corrections.json>]

Progress and errors are emitted as one compact JSON object per stdout line,
matching the protocol already used by the server's job pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .pipeline import reconstruct


def emit(stage: str, progress: int, message: str, **extra: object) -> None:
    payload = {"stage": stage, "progress": progress, "message": message, **extra}
    print(json.dumps(payload, separators=(",", ":")), flush=True)


def fail(message: str, code: str) -> None:
    emit("error", 100, message, code=code)
    raise SystemExit(2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deterministic blueprint to validated architecture")
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--debug-dir")
    parser.add_argument("--meters-per-pixel", type=float, default=None)
    parser.add_argument("--building-width-m", type=float, default=None)
    parser.add_argument("--wall-height-m", type=float, default=2.8)
    parser.add_argument("--corrections", default=None)
    return parser.parse_args()


def load_corrections(path: str | None) -> dict | None:
    if not path:
        return None
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        fail(f"The correction file could not be read: {exc}", "invalid_corrections")
    if not isinstance(value, dict):
        fail("The correction file must contain a JSON object.", "invalid_corrections")
    return value


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    image = Path(args.image)
    if not image.is_file():
        fail("The uploaded blueprint could not be found.", "invalid_image")
    try:
        emit("load", 4, "Reading blueprint")
        emit("preprocess", 14, "Separating walls from labels and furniture")
        emit("reconstruct", 38, "Reconstructing walls, rooms and openings")
        model = reconstruct(
            str(image), debug_dir=args.debug_dir,
            manual_meters_per_pixel=args.meters_per_pixel,
            manual_building_width_m=args.building_width_m,
            wall_height_m=args.wall_height_m,
            corrections=load_corrections(args.corrections),
        )
        emit("validate", 76, "Validating reconstructed geometry",
             walls=model["detection"]["walls"], rooms=model["detection"]["rooms"],
             doors=model["detection"]["doors"], windows=model["detection"]["windows"])
        if model["validation"]["status"] == "invalid":
            reason = "; ".join(model["validation"]["errors"][:3])
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(model, indent=2), encoding="utf-8")
            fail(f"Geometry validation failed: {reason}", "geometry_invalid")
        emit("export", 92, "Writing structured architectural model")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(model, indent=2), encoding="utf-8")
        emit("done", 100, "Your 3D design is ready", file=str(out),
             bytes=out.stat().st_size, seconds=round(time.perf_counter() - started, 2),
             walls=model["detection"]["walls"], rooms=model["detection"]["rooms"],
             doors=model["detection"]["doors"], windows=model["detection"]["windows"])
        return 0
    except SystemExit:
        raise
    except RuntimeError as exc:
        fail(str(exc), str(exc).split(":", 1)[0])
    except Exception as exc:  # pragma: no cover - defensive CLI boundary
        emit("error", 100, f"Blueprint reconstruction failed: {exc}", code="reconstruction_failed")
        import traceback
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
