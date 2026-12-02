"""Run every blueprint template through the real reconstruction pipeline.

    .venv-3d\\Scripts\\python.exe scripts/verify_blueprint_templates.py

Writes ``.data/template-check/<slug>/architecture.json`` plus debug overlays and
prints a pass/fail table.  Exit code is non-zero when any template regresses.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from architectural_cv.pipeline import reconstruct  # noqa: E402

EXPECTED: dict[str, dict[str, int]] = {
    "studio": {"rooms": 4, "doors": 4, "windows": 3},
    "1bhk": {"rooms": 6, "doors": 6, "windows": 7},
    "2bhk": {"rooms": 7, "doors": 7, "windows": 7},
    "3bhk": {"rooms": 8, "doors": 8, "windows": 6},
    "rowhouse": {"rooms": 7, "doors": 8, "windows": 8},
    "office": {"rooms": 8, "doors": 8, "windows": 7},
}


def verify(slug: str, expected: dict[str, int]) -> bool:
    image = ROOT / "public" / "blueprint-templates" / f"{slug}.png"
    out_dir = ROOT / ".data" / "template-check" / slug
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    model = reconstruct(str(image), debug_dir=str(out_dir / "debug"))
    elapsed = time.perf_counter() - started
    (out_dir / "architecture.json").write_text(
        json.dumps(model, indent=2), encoding="utf-8"
    )

    rooms = model.get("rooms", [])
    doors = model.get("doors", [])
    windows = model.get("windows", [])
    status = model.get("validation", {}).get("status", "unknown")
    errors = model.get("validation", {}).get("errors", [])
    warnings = model.get("validation", {}).get("warnings", [])
    uncertain = model.get("uncertainOpenings", [])
    labelled = sum(1 for room in rooms if room.get("labelSource") == "ocr")
    scale = model.get("scale", {})
    mpp = scale.get("metersPerPixel")

    counts_ok = (
        len(rooms) == expected["rooms"]
        and len(doors) == expected["doors"]
        and len(windows) == expected["windows"]
    )
    ok = counts_ok and status == "valid" and not uncertain and not errors

    print(
        f"{slug:<10} rooms {len(rooms):>2}/{expected['rooms']:<2} "
        f"doors {len(doors):>2}/{expected['doors']:<2} "
        f"windows {len(windows):>2}/{expected['windows']:<2} "
        f"{status:<7} labelled {labelled}/{len(rooms):<2} "
        f"scale {scale.get('source', '-'):<9} {mpp:.5f} m/px  "
        f"{elapsed:5.1f}s"
    )
    if not ok:
        print(f"  FAIL: counts_ok={counts_ok} status={status} "
              f"uncertain={len(uncertain)} errors={len(errors)}")
        for room in rooms:
            print(f"    room {room.get('id')}: {room.get('name')!r} "
                  f"type={room.get('type')} area={room.get('area'):.2f} "
                  f"label={room.get('labelSource')}")
        for item in uncertain:
            print(f"    uncertain: {item.get('reason')}")
    if warnings:
        for warning in warnings:
            print(f"  warning: {warning}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="verify one plan slug (default: all)")
    args = parser.parse_args()

    selected = {
        slug: expected
        for slug, expected in EXPECTED.items()
        if not args.only or slug == args.only
    }
    if not selected:
        raise SystemExit(f"Unknown plan {args.only!r}")

    print(f"Verifying {len(selected)} template(s) through architectural_cv...")
    results = {slug: verify(slug, expected) for slug, expected in selected.items()}
    failed = [slug for slug, ok in results.items() if not ok]
    print()
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        raise SystemExit(1)
    print(f"All {len(results)} templates passed.")


if __name__ == "__main__":
    main()
