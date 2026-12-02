/**
 * Deterministic, locally generated textures for the procedural architectural
 * viewer. Everything is painted into a small 2D canvas with a seeded PRNG, so
 * there are no network requests, no external assets and no hydration drift.
 */

import {
  CanvasTexture,
  RepeatWrapping,
  SRGBColorSpace,
  Texture,
} from "three";

const SIZE = 256;
/** ShapeGeometry UVs are in metres, so half a repeat gives ~2m per pattern. */
const FLOOR_REPEAT = 0.5;

export type TextureKind =
  | "wood"
  | "marble"
  | "ceramic"
  | "bathroom"
  | "paving"
  | "plaster"
  | "fabric";

type DrawFn = (context: CanvasRenderingContext2D, random: () => number) => void;

function hashString(value: string): number {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function speckle(
  context: CanvasRenderingContext2D,
  random: () => number,
  count: number,
  color: string,
  maxRadius = 1.1,
) {
  context.fillStyle = color;
  for (let index = 0; index < count; index += 1) {
    const radius = 0.25 + random() * maxRadius;
    context.beginPath();
    context.arc(random() * SIZE, random() * SIZE, radius, 0, Math.PI * 2);
    context.fill();
  }
}

const drawWood: DrawFn = (context, random) => {
  context.fillStyle = "#a97c50";
  context.fillRect(0, 0, SIZE, SIZE);

  const plankHeight = SIZE / 8;
  for (let plank = 0; plank < 8; plank += 1) {
    const top = plank * plankHeight;
    const lightness = 50 + (random() - 0.5) * 9;
    context.fillStyle = `hsl(29 38% ${lightness}%)`;
    context.fillRect(0, top + 1, SIZE, plankHeight - 2);

    for (let line = 0; line < 11; line += 1) {
      const y = top + 3 + random() * (plankHeight - 6);
      context.strokeStyle = `rgba(87, 53, 27, ${0.05 + random() * 0.12})`;
      context.lineWidth = 0.5 + random() * 0.9;
      context.beginPath();
      context.moveTo(0, y);
      context.bezierCurveTo(
        SIZE * 0.32,
        y + (random() - 0.5) * 5,
        SIZE * 0.68,
        y + (random() - 0.5) * 5,
        SIZE,
        y + (random() - 0.5) * 3,
      );
      context.stroke();
    }

    // Staggered board joints.
    const joint = 28 + ((plank * 71) % 170) + random() * 12;
    context.fillStyle = "rgba(66, 42, 23, 0.26)";
    context.fillRect(joint, top, 2, plankHeight);
  }
};

const drawMarble: DrawFn = (context, random) => {
  context.fillStyle = "#eae7e0";
  context.fillRect(0, 0, SIZE, SIZE);

  for (let vein = 0; vein < 16; vein += 1) {
    const startY = random() * SIZE;
    context.strokeStyle = `rgba(116, 122, 128, ${0.06 + random() * 0.14})`;
    context.lineWidth = 0.5 + random() * 2.6;
    context.beginPath();
    context.moveTo(-12, startY);
    context.bezierCurveTo(
      SIZE * 0.28,
      startY + (random() - 0.5) * 90,
      SIZE * 0.72,
      startY + (random() - 0.5) * 90,
      SIZE + 12,
      startY + (random() - 0.5) * 46,
    );
    context.stroke();
  }

  speckle(context, random, 260, "rgba(120, 120, 118, 0.09)", 0.9);
};

function drawTileGrid(
  context: CanvasRenderingContext2D,
  random: () => number,
  columns: number,
  rows: number,
  tileColors: string[],
  groutColor: string,
) {
  const cellWidth = SIZE / columns;
  const cellHeight = SIZE / rows;
  context.fillStyle = groutColor;
  context.fillRect(0, 0, SIZE, SIZE);

  for (let row = 0; row < rows; row += 1) {
    for (let column = 0; column < columns; column += 1) {
      context.fillStyle = tileColors[Math.floor(random() * tileColors.length)];
      context.fillRect(
        column * cellWidth + 1.5,
        row * cellHeight + 1.5,
        cellWidth - 3,
        cellHeight - 3,
      );
      context.fillStyle = "rgba(255, 255, 255, 0.06)";
      context.fillRect(
        column * cellWidth + 2,
        row * cellHeight + 2,
        cellWidth - 4,
        1.5,
      );
    }
  }
}

const drawCeramic: DrawFn = (context, random) => {
  drawTileGrid(
    context,
    random,
    4,
    4,
    ["#e3ddd1", "#e8e2d6", "#ded8cc", "#e6e0d3"],
    "#b6b0a4",
  );
  speckle(context, random, 180, "rgba(90, 85, 78, 0.06)", 0.8);
};

const drawBathroomTile: DrawFn = (context, random) => {
  drawTileGrid(
    context,
    random,
    8,
    8,
    ["#e9f0f1", "#e4ecee", "#eef3f3", "#e2eaec"],
    "#b9c9cc",
  );
  speckle(context, random, 120, "rgba(120, 150, 158, 0.07)", 0.7);
};

const drawPaving: DrawFn = (context, random) => {
  context.fillStyle = "#9f9788";
  context.fillRect(0, 0, SIZE, SIZE);

  const columns = 4;
  const rows = 5;
  const cellWidth = SIZE / columns;
  const cellHeight = SIZE / rows;
  const tones = ["#cfc7b6", "#d6cebd", "#c8c0b0", "#d2caba"];

  for (let row = 0; row < rows; row += 1) {
    for (let column = -1; column <= columns; column += 1) {
      const offset = row % 2 === 0 ? 0 : cellWidth * 0.5;
      const x = column * cellWidth + offset;
      const y = row * cellHeight;
      const jitter = () => (random() - 0.5) * 5;

      context.fillStyle = tones[Math.floor(random() * tones.length)];
      context.beginPath();
      context.moveTo(x + 2 + jitter(), y + 2 + jitter());
      context.lineTo(x + cellWidth - 2 + jitter(), y + 2 + jitter());
      context.lineTo(x + cellWidth - 2 + jitter(), y + cellHeight - 2 + jitter());
      context.lineTo(x + 2 + jitter(), y + cellHeight - 2 + jitter());
      context.closePath();
      context.fill();
    }
  }

  speckle(context, random, 420, "rgba(84, 78, 68, 0.09)", 1.2);
};

const drawPlaster: DrawFn = (context, random) => {
  context.fillStyle = "#efe9de";
  context.fillRect(0, 0, SIZE, SIZE);

  for (let blotch = 0; blotch < 90; blotch += 1) {
    const radius = 8 + random() * 34;
    context.fillStyle =
      random() > 0.5
        ? `rgba(255, 255, 255, ${0.015 + random() * 0.035})`
        : `rgba(150, 135, 112, ${0.012 + random() * 0.026})`;
    context.beginPath();
    context.arc(random() * SIZE, random() * SIZE, radius, 0, Math.PI * 2);
    context.fill();
  }

  const image = context.getImageData(0, 0, SIZE, SIZE);
  for (let index = 0; index < image.data.length; index += 4) {
    const grain = (random() - 0.5) * 12;
    image.data[index] = Math.max(0, Math.min(255, image.data[index] + grain));
    image.data[index + 1] = Math.max(
      0,
      Math.min(255, image.data[index + 1] + grain),
    );
    image.data[index + 2] = Math.max(
      0,
      Math.min(255, image.data[index + 2] + grain),
    );
  }
  context.putImageData(image, 0, 0);
};

const drawFabric: DrawFn = (context, random) => {
  context.fillStyle = "#c6b4a2";
  context.fillRect(0, 0, SIZE, SIZE);

  for (let position = 0; position < SIZE; position += 2) {
    context.fillStyle = `rgba(255, 250, 240, ${0.035 + random() * 0.05})`;
    context.fillRect(position, 0, 1, SIZE);
    context.fillStyle = `rgba(72, 58, 46, ${0.035 + random() * 0.05})`;
    context.fillRect(0, position + 1, SIZE, 1);
  }

  for (let thread = 0; thread < 160; thread += 1) {
    const x = Math.floor(random() * SIZE / 2) * 2;
    const y = Math.floor(random() * SIZE / 2) * 2;
    context.fillStyle = `rgba(90, 72, 58, ${0.02 + random() * 0.04})`;
    context.fillRect(x, y, 2, 2);
  }
};

const DRAWERS: Record<TextureKind, DrawFn> = {
  wood: drawWood,
  marble: drawMarble,
  ceramic: drawCeramic,
  bathroom: drawBathroomTile,
  paving: drawPaving,
  plaster: drawPlaster,
  fabric: drawFabric,
};

const textureCache = new Map<string, Texture>();
let serverTexture: Texture | null = null;

function normalizeKind(kind: string): TextureKind {
  const key = kind.toLowerCase().replace(/[^a-z]/g, "");
  if (/wood|timber|parquet|oak|walnut|floorboard/.test(key)) return "wood";
  if (/marble|stone|granite/.test(key)) return "marble";
  if (/ceramic|porcelain|kitchen/.test(key)) return "ceramic";
  if (/bath|waterproof|walltile/.test(key)) return "bathroom";
  if (/fabric|cloth|textile|upholstery|linen|velvet/.test(key)) return "fabric";
  if (/pav|outdoor|concrete|paver|tile/.test(key)) return "paving";
  return "plaster";
}

function getTexture(kind: TextureKind, repeat: number): Texture {
  // SSR: no canvas is available, so hand back an inert placeholder. The real
  // canvas is created lazily the first time this runs in the browser.
  if (typeof document === "undefined") {
    serverTexture ??= new Texture();
    return serverTexture;
  }

  const key = `${kind}:${repeat.toFixed(3)}`;
  const cached = textureCache.get(key);
  if (cached) return cached;

  const canvas = document.createElement("canvas");
  canvas.width = SIZE;
  canvas.height = SIZE;
  const context = canvas.getContext("2d");
  if (!context) {
    serverTexture ??= new Texture();
    return serverTexture;
  }

  DRAWERS[kind](context, mulberry32(hashString(kind)));

  const texture = new CanvasTexture(canvas);
  texture.wrapS = RepeatWrapping;
  texture.wrapT = RepeatWrapping;
  texture.repeat.set(repeat, repeat);
  texture.colorSpace = SRGBColorSpace;
  texture.needsUpdate = true;
  textureCache.set(key, texture);
  return texture;
}

/** Cached procedural texture for a material hint (wood, fabric, marble, ...). */
export function getMaterialTexture(kind: string): Texture {
  return getTexture(normalizeKind(kind), 1);
}

/** Cached floor texture matched to the semantic room type. */
export function getFloorTexture(roomType: string): Texture {
  const key = roomType.toLowerCase();
  if (/bath|toilet/.test(key)) return getTexture("bathroom", FLOOR_REPEAT);
  if (/kitchen|utility|laundry/.test(key)) {
    return getTexture("ceramic", FLOOR_REPEAT);
  }
  if (/balcony|porch|outdoor|terrace/.test(key)) {
    return getTexture("paving", FLOOR_REPEAT);
  }
  if (/dining/.test(key)) return getTexture("marble", FLOOR_REPEAT);
  return getTexture("wood", FLOOR_REPEAT);
}
