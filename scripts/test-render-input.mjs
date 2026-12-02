#!/usr/bin/env node
/** Validate that an ArchitectureModel is safe for the R3F renderer. */

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";

const MODEL_PATH =
  process.argv[2] ||
  path.join(
    process.cwd(),
    ".data",
    "local3d",
    "91fcac86-77dc-43d6-8cf7-882b0245cdac",
    "architecture.json",
  );

const finite = (value) => typeof value === "number" && Number.isFinite(value);

function polygonArea(polygon) {
  let twice = 0;
  for (let i = 0; i < polygon.length; i += 1) {
    const [x1, z1] = polygon[i];
    const [x2, z2] = polygon[(i + 1) % polygon.length];
    twice += x1 * z2 - x2 * z1;
  }
  return Math.abs(twice) / 2;
}

async function main() {
  const model = JSON.parse(await readFile(MODEL_PATH, "utf8"));
  assert.equal(model.schemaVersion, 1);
  assert.equal(model.units, "m");
  assert.ok(finite(model.scale.metersPerPixel) && model.scale.metersPerPixel > 0);
  assert.ok(model.footprint.length >= 3);

  const wallMap = new Map();
  for (const wall of model.walls) {
    assert.ok(finite(wall.start[0]) && finite(wall.start[1]));
    assert.ok(finite(wall.end[0]) && finite(wall.end[1]));
    const length = Math.hypot(wall.end[0] - wall.start[0], wall.end[1] - wall.start[1]);
    assert.ok(length > 0.01, `degenerate wall ${wall.id}`);
    assert.ok(finite(wall.thickness) && wall.thickness > 0);
    assert.ok(finite(wall.height) && wall.height > 0);
    wallMap.set(wall.id, length);
  }

  for (const opening of [...model.doors, ...model.windows]) {
    const length = wallMap.get(opening.wallId);
    assert.ok(length, `${opening.id} does not attach to a wall`);
    assert.ok(finite(opening.alongWall));
    assert.ok(opening.alongWall >= -0.01 && opening.alongWall <= length + 0.01);
    assert.ok(finite(opening.width) && opening.width > 0);
  }

  for (const room of model.rooms) {
    assert.ok(room.polygon.length >= 3, `invalid room polygon ${room.id}`);
    const area = polygonArea(room.polygon);
    assert.ok(area > 0.1 && finite(area), `invalid room area ${room.id}: ${area}`);
    for (const [x, z] of room.polygon) {
      assert.ok(finite(x) && finite(z));
    }
  }

  for (const item of model.furniture) {
    assert.ok(finite(item.position[0]) && finite(item.position[1]) && finite(item.position[2]));
    assert.ok(item.size.every((value) => finite(value) && value > 0));
    assert.ok(finite(item.rotation));
  }

  console.log(
    `[render-input] PASS: ${model.walls.length} walls, ${model.rooms.length} rooms, ` +
      `${model.doors.length} doors, ${model.windows.length} windows, ` +
      `${model.furniture.length} furniture items`,
  );
}

main().catch((error) => {
  console.error("[render-input] FAILED", error);
  process.exitCode = 1;
});
