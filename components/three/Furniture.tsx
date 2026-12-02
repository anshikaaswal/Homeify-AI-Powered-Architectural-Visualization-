/**
 * Procedural, recognisable furniture built entirely from three.js primitives.
 * Local space: origin at the centre of the item's footprint on the floor,
 * +Y up, +X width, +Z depth. The wrapper applies the model rotation.
 */

import { useMemo, type ReactNode } from "react";
import { DoubleSide, FrontSide, type Texture } from "three";
import type { FurnitureItem, FurnitureType } from "../../lib/architecture";
import { getMaterialTexture } from "./localTextures";

type Triple = [number, number, number];

type Finish = {
  color: string;
  map?: Texture;
  roughness: number;
  metalness: number;
  transparent?: boolean;
  opacity?: number;
  emissive?: string;
  emissiveIntensity?: number;
};

type Finishes = {
  wood: Finish;
  fabric: Finish;
  pale: Finish;
  dark: Finish;
  metal: Finish;
  glass: Finish;
  accent: Finish;
  leaves: Finish;
  glow: Finish;
};

type Dimensions = { w: number; h: number; d: number; f: Finishes };

function finish(
  color: string,
  roughness = 0.8,
  metalness = 0,
  map?: Texture,
): Finish {
  return { color, roughness, metalness, map };
}

function buildFinishes(material: string): Finishes {
  const key = material.toLowerCase();
  let bodyColor = "#a9774c";
  let bodyMap: Texture | undefined = getMaterialTexture("wood");

  if (/fabric|cloth|linen|velvet|upholster|leather/.test(key)) {
    bodyColor = /leather/.test(key) ? "#7c5540" : "#b9a695";
    bodyMap = /leather/.test(key) ? undefined : getMaterialTexture("fabric");
  } else if (/marble|stone|granite/.test(key)) {
    bodyColor = "#dedbd3";
    bodyMap = getMaterialTexture("marble");
  } else if (/metal|steel|chrome/.test(key)) {
    bodyColor = "#b8bcc0";
    bodyMap = undefined;
  } else if (/white|ceramic|porcelain/.test(key)) {
    bodyColor = "#f0eee8";
    bodyMap = getMaterialTexture("ceramic");
  }

  return {
    wood: finish("#a9774c", 0.72, 0, getMaterialTexture("wood")),
    fabric: finish("#c1ad98", 0.96, 0, getMaterialTexture("fabric")),
    pale: finish("#f1ede5", 0.76, 0, getMaterialTexture("plaster")),
    dark: finish("#403a35", 0.58, 0.08),
    metal: finish("#b8bcc0", 0.3, 0.78),
    glass: {
      color: "#d6e6ee",
      roughness: 0.08,
      metalness: 0.16,
      transparent: true,
      opacity: 0.4,
    },
    accent: finish(bodyColor, 0.76, 0, bodyMap),
    leaves: finish("#5e7d52", 0.94),
    glow: {
      color: "#fff4dc",
      roughness: 0.42,
      metalness: 0,
      emissive: "#ffdca0",
      emissiveIntensity: 1.5,
    },
  };
}

function FinishMaterial({ finish: material }: { finish: Finish }) {
  return (
    <meshStandardMaterial
      color={material.color}
      map={material.map ?? null}
      roughness={material.roughness}
      metalness={material.metalness}
      transparent={material.transparent ?? false}
      opacity={material.opacity ?? 1}
      emissive={material.emissive ?? "#000000"}
      emissiveIntensity={material.emissiveIntensity ?? 0}
      side={material.transparent ? DoubleSide : FrontSide}
      envMapIntensity={material.metalness > 0.4 ? 1.25 : 0.75}
    />
  );
}

const positive = (value: number) => Math.max(value, 0.008);

function Box({
  size,
  at,
  finish: material,
  rot,
}: {
  size: Triple;
  at: Triple;
  finish: Finish;
  rot?: Triple;
}) {
  return (
    <mesh position={at} rotation={rot} castShadow receiveShadow>
      <boxGeometry
        args={[positive(size[0]), positive(size[1]), positive(size[2])]}
      />
      <FinishMaterial finish={material} />
    </mesh>
  );
}

function Cyl({
  radiusTop,
  radiusBottom,
  height,
  at,
  finish: material,
  rot,
  segments = 16,
}: {
  radiusTop: number;
  radiusBottom: number;
  height: number;
  at: Triple;
  finish: Finish;
  rot?: Triple;
  segments?: number;
}) {
  return (
    <mesh position={at} rotation={rot} castShadow receiveShadow>
      <cylinderGeometry
        args={[
          positive(radiusTop),
          positive(radiusBottom),
          positive(height),
          segments,
        ]}
      />
      <FinishMaterial finish={material} />
    </mesh>
  );
}

function Ball({
  radius,
  at,
  finish: material,
  scale,
}: {
  radius: number;
  at: Triple;
  finish: Finish;
  scale?: Triple;
}) {
  return (
    <mesh position={at} scale={scale} castShadow receiveShadow>
      <sphereGeometry args={[positive(radius), 12, 8]} />
      <FinishMaterial finish={material} />
    </mesh>
  );
}

function Ring({
  radius,
  tube,
  at,
  finish: material,
  rot,
}: {
  radius: number;
  tube: number;
  at: Triple;
  finish: Finish;
  rot?: Triple;
}) {
  return (
    <mesh position={at} rotation={rot} castShadow receiveShadow>
      <torusGeometry args={[positive(radius), positive(tube), 8, 20]} />
      <FinishMaterial finish={material} />
    </mesh>
  );
}

function Legs({ w, d, height, at, f }: Dimensions & { height: number; at: number }) {
  const insetW = Math.min(w * 0.44, w / 2 - 0.03);
  const insetD = Math.min(d * 0.44, d / 2 - 0.03);
  return (
    <>
      {([-1, 1] as const).flatMap((sx) =>
        ([-1, 1] as const).map((sz) => (
          <Box
            key={`${sx}:${sz}`}
            size={[Math.max(0.03, w * 0.07), height, Math.max(0.03, d * 0.07)]}
            at={[sx * insetW, at + height / 2, sz * insetD]}
            finish={f.dark}
          />
        )),
      )}
    </>
  );
}

function Bed({ w, h, d, f }: Dimensions) {
  return (
    <>
      <Box size={[w, h * 0.22, d]} at={[0, h * 0.11, 0]} finish={f.wood} />
      <Box
        size={[w * 0.94, h * 0.26, d * 0.9]}
        at={[0, h * 0.35, d * 0.02]}
        finish={f.pale}
      />
      <Box
        size={[w, h * 0.78, Math.max(0.05, d * 0.08)]}
        at={[0, h * 0.39, -d / 2 + d * 0.04]}
        finish={f.wood}
      />
      <Box
        size={[w * 0.94, h * 0.06, d * 0.52]}
        at={[0, h * 0.52, d * 0.21]}
        finish={f.fabric}
      />
      {([-1, 1] as const).map((side) => (
        <Box
          key={side}
          size={[w * 0.36, h * 0.08, d * 0.18]}
          at={[side * w * 0.23, h * 0.53, -d * 0.29]}
          finish={f.pale}
        />
      ))}
    </>
  );
}

function Wardrobe({ w, h, d, f }: Dimensions) {
  const handleHeight = h * 0.14;
  return (
    <>
      <Box size={[w, h * 0.94, d]} at={[0, h * 0.47 + h * 0.03, 0]} finish={f.accent} />
      <Box size={[w * 0.98, h * 0.06, d * 0.98]} at={[0, h * 0.03, 0]} finish={f.dark} />
      {([-1, 1] as const).map((side) => (
        <Box
          key={side}
          size={[w * 0.46, h * 0.82, Math.max(0.02, d * 0.04)]}
          at={[side * w * 0.245, h * 0.5, d / 2 + d * 0.018]}
          finish={f.wood}
        />
      ))}
      {([-1, 1] as const).map((side) => (
        <Cyl
          key={`handle-${side}`}
          radiusTop={0.012}
          radiusBottom={0.012}
          height={handleHeight}
          at={[side * w * 0.035, h * 0.52, d / 2 + d * 0.042]}
          finish={f.metal}
        />
      ))}
    </>
  );
}

function Nightstand({ w, h, d, f }: Dimensions) {
  return (
    <>
      <Legs w={w} h={h} d={d} f={f} height={h * 0.14} at={0} />
      <Box size={[w, h * 0.66, d]} at={[0, h * 0.47, 0]} finish={f.accent} />
      <Box
        size={[w * 1.04, h * 0.08, d * 1.04]}
        at={[0, h * 0.86, 0]}
        finish={f.wood}
      />
      <Box
        size={[w * 0.86, h * 0.22, Math.max(0.02, d * 0.04)]}
        at={[0, h * 0.58, d / 2 + d * 0.015]}
        finish={f.wood}
      />
      <Ball radius={Math.max(0.018, w * 0.035)} at={[0, h * 0.58, d / 2 + d * 0.05]} finish={f.metal} />
    </>
  );
}

function DressingTable({ w, h, d, f }: Dimensions) {
  const mirrorWidth = w * 0.46;
  return (
    <>
      <Box size={[w, h * 0.07, d]} at={[0, h * 0.75, 0]} finish={f.wood} />
      <Legs w={w} h={h} d={d} f={f} height={h * 0.72} at={0} />
      <Box
        size={[w * 0.86, h * 0.16, d * 0.62]}
        at={[0, h * 0.64, d * 0.12]}
        finish={f.accent}
      />
      <Box
        size={[mirrorWidth, h * 0.34, Math.max(0.02, d * 0.04)]}
        at={[0, h * 0.82, -d / 2 + d * 0.06]}
        finish={f.glass}
      />
      <Ring
        radius={Math.min(mirrorWidth * 0.55, h * 0.2)}
        tube={0.016}
        at={[0, h * 0.82, -d / 2 + d * 0.05]}
        finish={f.metal}
      />
    </>
  );
}

function StudyTable({ w, h, d, f }: Dimensions) {
  return (
    <>
      <Box size={[w, h * 0.07, d]} at={[0, h * 0.94, 0]} finish={f.wood} />
      <Legs w={w} h={h} d={d} f={f} height={h * 0.9} at={0} />
      <Box
        size={[w * 0.92, h * 0.06, d * 0.5]}
        at={[0, h * 0.85, -d * 0.22]}
        finish={f.accent}
      />
      <Box
        size={[w * 0.16, h * 0.025, d * 0.22]}
        at={[-w * 0.24, h * 0.98, d * 0.1]}
        finish={f.dark}
      />
      <Box
        size={[w * 0.15, h * 0.022, d * 0.2]}
        at={[-w * 0.24, h * 1.002, d * 0.1]}
        finish={f.fabric}
      />
    </>
  );
}

function Sofa({ w, h, d, f }: Dimensions) {
  return (
    <>
      <Box size={[w, h * 0.34, d]} at={[0, h * 0.3, 0]} finish={f.accent} />
      <Box
        size={[w, h * 0.62, Math.max(0.08, d * 0.2)]}
        at={[0, h * 0.66, -d / 2 + d * 0.1]}
        finish={f.accent}
      />
      {([-1, 1] as const).map((side) => (
        <Box
          key={side}
          size={[Math.max(0.08, w * 0.12), h * 0.5, d * 0.92]}
          at={[side * (w / 2 - w * 0.06), h * 0.55, 0]}
          finish={f.fabric}
        />
      ))}
      {[-1, 0, 1].map((index) => (
        <Box
          key={index}
          size={[w * 0.26, h * 0.12, d * 0.62]}
          at={[index * w * 0.28, h * 0.53, d * 0.06]}
          finish={f.fabric}
        />
      ))}
      <Legs w={w} h={h} d={d} f={f} height={h * 0.13} at={0} />
    </>
  );
}

function CoffeeTable({ w, h, d, f }: Dimensions) {
  return (
    <>
      <Legs w={w} h={h} d={d} f={f} height={h * 0.86} at={0} />
      <Box size={[w, h * 0.14, d]} at={[0, h * 0.93, 0]} finish={f.wood} />
      <Box
        size={[w * 0.22, h * 0.03, d * 0.3]}
        at={[-w * 0.2, h * 1.015, 0]}
        finish={f.fabric}
      />
    </>
  );
}

function TvUnit({ w, h, d, f }: Dimensions) {
  return (
    <>
      <Box size={[w, h * 0.82, d]} at={[0, h * 0.49, 0]} finish={f.accent} />
      <Box size={[w * 1.02, h * 0.06, d * 1.02]} at={[0, h * 0.93, 0]} finish={f.wood} />
      {([-1, 1] as const).map((side) => (
        <Box
          key={side}
          size={[w * 0.45, h * 0.6, Math.max(0.02, d * 0.04)]}
          at={[side * w * 0.24, h * 0.48, d / 2 + d * 0.015]}
          finish={f.wood}
        />
      ))}
      <Legs w={w} h={h} d={d} f={f} height={h * 0.08} at={0} />
    </>
  );
}

function Television({ w, h, d, f }: Dimensions) {
  return (
    <>
      <Box
        size={[Math.max(0.12, w * 0.32), h * 0.04, Math.max(0.12, d * 0.6)]}
        at={[0, h * 0.02, 0]}
        finish={f.dark}
      />
      <Box
        size={[Math.max(0.04, w * 0.06), h * 0.18, Math.max(0.04, d * 0.08)]}
        at={[0, h * 0.13, 0]}
        finish={f.metal}
      />
      <Box
        size={[w, h * 0.78, Math.max(0.03, d * 0.24)]}
        at={[0, h * 0.61, 0]}
        finish={f.dark}
      />
      <Box
        size={[w * 0.94, h * 0.7, Math.max(0.006, d * 0.02)]}
        at={[0, h * 0.61, d * 0.12 + d * 0.012]}
        finish={f.glass}
      />
    </>
  );
}

function Rug({ w, h, d, f }: Dimensions) {
  const thickness = Math.max(0.012, h * 0.3);
  return (
    <>
      <Box size={[w, thickness, d]} at={[0, thickness / 2, 0]} finish={f.fabric} />
      <Box
        size={[w * 0.84, thickness * 0.35, d * 0.84]}
        at={[0, thickness * 1.03, 0]}
        finish={f.accent}
      />
      <Box
        size={[w * 0.7, thickness * 0.2, d * 0.7]}
        at={[0, thickness * 1.22, 0]}
        finish={f.fabric}
      />
    </>
  );
}

function Plant({ w, h, d, f }: Dimensions) {
  const radius = Math.min(w, d) * 0.32;
  return (
    <>
      <Cyl
        radiusTop={radius}
        radiusBottom={radius * 0.7}
        height={h * 0.34}
        at={[0, h * 0.17, 0]}
        finish={f.accent}
      />
      <Cyl
        radiusTop={radius * 0.94}
        radiusBottom={radius * 0.94}
        height={Math.max(0.01, h * 0.02)}
        at={[0, h * 0.34, 0]}
        finish={f.dark}
      />
      <Cyl
        radiusTop={0.012}
        radiusBottom={0.02}
        height={h * 0.32}
        at={[0, h * 0.5, 0]}
        finish={f.leaves}
        segments={8}
      />
      <Ball radius={radius * 1.25} at={[0, h * 0.75, 0]} finish={f.leaves} scale={[1, 0.78, 1]} />
      <Ball radius={radius * 0.88} at={[-radius * 0.8, h * 0.62, radius * 0.2]} finish={f.leaves} />
      <Ball radius={radius * 0.82} at={[radius * 0.78, h * 0.86, -radius * 0.15]} finish={f.leaves} />
    </>
  );
}

function DiningTable({ w, h, d, f }: Dimensions) {
  return (
    <>
      <Box size={[w, h * 0.08, d]} at={[0, h * 0.96, 0]} finish={f.wood} />
      <Legs w={w} h={h} d={d} f={f} height={h * 0.92} at={0} />
      <Box
        size={[w * 0.86, h * 0.05, d * 0.1]}
        at={[0, h * 0.86, 0]}
        finish={f.accent}
      />
    </>
  );
}

function DiningChair({ w, h, d, f }: Dimensions) {
  return (
    <>
      <Box size={[w * 0.9, h * 0.08, d * 0.86]} at={[0, h * 0.52, 0]} finish={f.accent} />
      <Legs w={w} h={h} d={d} f={f} height={h * 0.5} at={0} />
      <Box
        size={[w * 0.88, h * 0.38, Math.max(0.03, d * 0.07)]}
        at={[0, h * 0.78, -d / 2 + d * 0.06]}
        finish={f.wood}
      />
      <Box
        size={[w * 0.7, h * 0.06, Math.max(0.03, d * 0.06)]}
        at={[0, h * 0.94, -d / 2 + d * 0.06]}
        finish={f.fabric}
      />
    </>
  );
}

function StorageUnit({ w, h, d, f }: Dimensions) {
  const panel = Math.max(0.025, w * 0.045);
  return (
    <>
      <Box size={[panel, h, d]} at={[-w / 2 + panel / 2, h / 2, 0]} finish={f.accent} />
      <Box size={[panel, h, d]} at={[w / 2 - panel / 2, h / 2, 0]} finish={f.accent} />
      <Box size={[w, h, Math.max(0.02, d * 0.04)]} at={[0, h / 2, -d / 2]} finish={f.wood} />
      {[0, 0.25, 0.5, 0.75, 1].map((level) => (
        <Box
          key={level}
          size={[w - panel * 2, Math.max(0.02, h * 0.025), d]}
          at={[0, h * level, 0]}
          finish={f.wood}
        />
      ))}
      <Box size={[w * 0.24, h * 0.17, d * 0.6]} at={[-w * 0.2, h * 0.58, 0]} finish={f.fabric} />
      <Box size={[w * 0.2, h * 0.12, d * 0.55]} at={[w * 0.22, h * 0.3, 0]} finish={f.dark} />
    </>
  );
}

function KitchenCounter({ w, h, d, f }: Dimensions) {
  return (
    <>
      <Box size={[w, h * 0.88, d]} at={[0, h * 0.44, 0]} finish={f.accent} />
      <Box size={[w * 1.03, h * 0.06, d * 1.05]} at={[0, h * 0.91, 0]} finish={f.pale} />
      {([-1, 1] as const).map((side) => (
        <Box
          key={side}
          size={[w * 0.44, h * 0.7, Math.max(0.02, d * 0.035)]}
          at={[side * w * 0.235, h * 0.44, d / 2 + d * 0.012]}
          finish={f.wood}
        />
      ))}
      <Box
        size={[w, h * 0.16, Math.max(0.02, d * 0.04)]}
        at={[0, h * 0.87, -d / 2 + d * 0.02]}
        finish={f.pale}
      />
    </>
  );
}

function Refrigerator({ w, h, d, f }: Dimensions) {
  return (
    <>
      <Box size={[w, h, d]} at={[0, h / 2, 0]} finish={f.pale} />
      <Box
        size={[w * 0.97, h * 0.62, Math.max(0.02, d * 0.035)]}
        at={[0, h * 0.66, d / 2 + d * 0.016]}
        finish={f.metal}
      />
      <Box
        size={[w * 0.97, h * 0.32, Math.max(0.02, d * 0.035)]}
        at={[0, h * 0.17, d / 2 + d * 0.016]}
        finish={f.metal}
      />
      <Cyl
        radiusTop={0.013}
        radiusBottom={0.013}
        height={h * 0.2}
        at={[w * 0.36, h * 0.66, d / 2 + d * 0.05]}
        finish={f.dark}
      />
      <Cyl
        radiusTop={0.013}
        radiusBottom={0.013}
        height={h * 0.14}
        at={[w * 0.36, h * 0.17, d / 2 + d * 0.05]}
        finish={f.dark}
      />
    </>
  );
}

function Sink({ w, h, d, f }: Dimensions) {
  const radius = Math.min(w, d) * 0.14;
  return (
    <>
      <Box size={[w * 0.82, h * 0.7, d * 0.74]} at={[0, h * 0.38, 0]} finish={f.metal} />
      <Box size={[w, h * 0.1, d]} at={[0, h * 0.92, 0]} finish={f.pale} />
      <Ring
        radius={radius}
        tube={0.01}
        at={[0, h * 0.97, 0]}
        rot={[Math.PI / 2, 0, 0]}
        finish={f.dark}
      />
      <Cyl
        radiusTop={0.016}
        radiusBottom={0.022}
        height={h * 0.55}
        at={[0, h * 1.22, -d * 0.38]}
        finish={f.metal}
      />
      <Cyl
        radiusTop={0.016}
        radiusBottom={0.016}
        height={Math.max(0.08, d * 0.3)}
        at={[0, h * 1.5, -d * 0.23]}
        rot={[Math.PI / 2, 0, 0]}
        finish={f.metal}
      />
    </>
  );
}

function Stove({ w, h, d, f }: Dimensions) {
  const burnerRadius = Math.min(w, d) * 0.13;
  return (
    <>
      <Box size={[w, h * 0.9, d]} at={[0, h * 0.45, 0]} finish={f.metal} />
      <Box size={[w * 0.97, h * 0.05, d * 0.96]} at={[0, h * 0.93, 0]} finish={f.dark} />
      {([-1, 1] as const).flatMap((sx) =>
        ([-1, 1] as const).map((sz) => (
          <Ring
            key={`${sx}:${sz}`}
            radius={burnerRadius}
            tube={0.012}
            at={[sx * w * 0.24, h * 0.965, sz * d * 0.23]}
            rot={[Math.PI / 2, 0, 0]}
            finish={f.dark}
          />
        )),
      )}
      <Box
        size={[w * 0.88, h * 0.5, Math.max(0.02, d * 0.035)]}
        at={[0, h * 0.46, d / 2 + d * 0.015]}
        finish={f.dark}
      />
      <Cyl
        radiusTop={0.012}
        radiusBottom={0.012}
        height={w * 0.5}
        at={[0, h * 0.66, d / 2 + d * 0.04]}
        rot={[0, 0, Math.PI / 2]}
        finish={f.metal}
      />
    </>
  );
}

function Toilet({ w, h, d, f }: Dimensions) {
  const radius = Math.min(w, d) * 0.34;
  return (
    <>
      <Cyl
        radiusTop={radius * 0.82}
        radiusBottom={radius * 0.6}
        height={h * 0.52}
        at={[0, h * 0.26, d * 0.04]}
        finish={f.pale}
        segments={20}
      />
      <mesh position={[0, h * 0.56, d * 0.05]} scale={[1, 0.38, 1.22]} castShadow receiveShadow>
        <cylinderGeometry args={[radius, radius * 0.92, h * 0.12, 20]} />
        <FinishMaterial finish={f.pale} />
      </mesh>
      <mesh position={[0, h * 0.63, d * 0.05]} scale={[1, 0.32, 1.2]} castShadow receiveShadow>
        <cylinderGeometry args={[radius * 1.04, radius * 1.04, h * 0.08, 20]} />
        <FinishMaterial finish={f.pale} />
      </mesh>
      <Box
        size={[w * 0.8, h * 0.46, Math.max(0.08, d * 0.2)]}
        at={[0, h * 0.73, -d / 2 + d * 0.1]}
        finish={f.pale}
      />
      <Box
        size={[w * 0.26, h * 0.03, Math.max(0.02, d * 0.04)]}
        at={[0, h * 0.98, -d / 2 + d * 0.1]}
        finish={f.metal}
      />
    </>
  );
}

function Washbasin({ w, h, d, f }: Dimensions) {
  const radius = Math.min(w, d) * 0.36;
  return (
    <>
      <Cyl
        radiusTop={radius * 0.42}
        radiusBottom={radius * 0.62}
        height={h * 0.7}
        at={[0, h * 0.35, 0]}
        finish={f.pale}
      />
      <Cyl
        radiusTop={radius}
        radiusBottom={radius * 0.62}
        height={h * 0.22}
        at={[0, h * 0.82, 0]}
        finish={f.pale}
        segments={20}
      />
      <Cyl
        radiusTop={radius * 0.86}
        radiusBottom={radius * 0.86}
        height={Math.max(0.008, h * 0.02)}
        at={[0, h * 0.94, 0]}
        finish={f.dark}
        segments={20}
      />
      <Cyl
        radiusTop={0.014}
        radiusBottom={0.018}
        height={h * 0.24}
        at={[0, h * 1.06, -d * 0.3]}
        finish={f.metal}
      />
      <Cyl
        radiusTop={0.014}
        radiusBottom={0.014}
        height={Math.max(0.06, d * 0.22)}
        at={[0, h * 1.17, -d * 0.2]}
        rot={[Math.PI / 2, 0, 0]}
        finish={f.metal}
      />
    </>
  );
}

function Shower({ w, h, d, f }: Dimensions) {
  return (
    <>
      <Box size={[w, h * 0.06, d]} at={[0, h * 0.03, 0]} finish={f.pale} />
      <Box
        size={[w, h * 0.94, Math.max(0.016, d * 0.03)]}
        at={[0, h * 0.53, -d / 2 + d * 0.015]}
        finish={f.glass}
      />
      <Box
        size={[Math.max(0.016, w * 0.03), h * 0.94, d]}
        at={[-w / 2 + w * 0.015, h * 0.53, 0]}
        finish={f.glass}
      />
      <Cyl
        radiusTop={0.012}
        radiusBottom={0.012}
        height={h * 0.8}
        at={[w * 0.34, h * 0.52, -d * 0.34]}
        finish={f.metal}
      />
      <Cyl
        radiusTop={Math.min(w, d) * 0.12}
        radiusBottom={Math.min(w, d) * 0.12}
        height={Math.max(0.01, h * 0.03)}
        at={[w * 0.18, h * 0.94, -d * 0.34]}
        finish={f.metal}
      />
      <Ring
        radius={Math.min(w, d) * 0.07}
        tube={0.008}
        at={[0, h * 0.065, 0]}
        rot={[Math.PI / 2, 0, 0]}
        finish={f.dark}
      />
    </>
  );
}

function Mirror({ w, h, d, f }: Dimensions) {
  const frame = Math.max(0.02, Math.min(w, h) * 0.06);
  return (
    <>
      <Box size={[w, h * 0.06, Math.max(0.04, d * 0.5)]} at={[0, h * 0.03, 0]} finish={f.metal} />
      <Cyl
        radiusTop={0.016}
        radiusBottom={0.02}
        height={h * 0.2}
        at={[0, h * 0.15, 0]}
        finish={f.metal}
      />
      <Box
        size={[w, h * 0.74, Math.max(0.02, d * 0.3)]}
        at={[0, h * 0.62, 0]}
        finish={f.glass}
      />
      {([-1, 1] as const).map((side) => (
        <Box
          key={`v-${side}`}
          size={[frame, h * 0.78, Math.max(0.03, d * 0.4)]}
          at={[side * (w / 2 - frame / 2), h * 0.62, 0]}
          finish={f.metal}
        />
      ))}
      {([-1, 1] as const).map((side) => (
        <Box
          key={`h-${side}`}
          size={[w, frame, Math.max(0.03, d * 0.4)]}
          at={[0, h * (side < 0 ? 0.25 : 0.99), 0]}
          finish={f.metal}
        />
      ))}
    </>
  );
}

function BathroomStorage({ w, h, d, f }: Dimensions) {
  const panel = Math.max(0.02, w * 0.04);
  return (
    <>
      <Box size={[w, h, d]} at={[0, h / 2, 0]} finish={f.pale} />
      <Box
        size={[w * 0.86, h * 0.78, Math.max(0.012, d * 0.02)]}
        at={[0, h * 0.52, d / 2 + d * 0.006]}
        finish={f.glass}
      />
      {[0.32, 0.56, 0.8].map((level) => (
        <Box
          key={level}
          size={[w * 0.84, Math.max(0.015, h * 0.02), d * 0.9]}
          at={[0, h * level, d * 0.02]}
          finish={f.pale}
        />
      ))}
      <Cyl
        radiusTop={0.01}
        radiusBottom={0.01}
        height={w * 0.6}
        at={[0, h * 0.12, d / 2 + panel]}
        rot={[0, 0, Math.PI / 2]}
        finish={f.metal}
      />
    </>
  );
}

function WashingMachine({ w, h, d, f }: Dimensions) {
  const radius = Math.min(w, h) * 0.3;
  return (
    <>
      <Box size={[w, h, d]} at={[0, h / 2, 0]} finish={f.pale} />
      <Box
        size={[w * 0.94, h * 0.13, Math.max(0.014, d * 0.02)]}
        at={[0, h * 0.9, d / 2 + d * 0.008]}
        finish={f.metal}
      />
      <Ring
        radius={radius}
        tube={Math.max(0.012, radius * 0.12)}
        at={[0, h * 0.48, d / 2 + d * 0.02]}
        finish={f.metal}
      />
      <Cyl
        radiusTop={radius * 0.86}
        radiusBottom={radius * 0.86}
        height={Math.max(0.008, d * 0.02)}
        at={[0, h * 0.48, d / 2 + d * 0.014]}
        rot={[Math.PI / 2, 0, 0]}
        finish={f.dark}
        segments={20}
      />
      {[-1, 1].map((side) => (
        <Cyl
          key={side}
          radiusTop={Math.max(0.014, w * 0.03)}
          radiusBottom={Math.max(0.014, w * 0.03)}
          height={Math.max(0.008, d * 0.02)}
          at={[side * w * 0.3, h * 0.9, d / 2 + d * 0.024]}
          rot={[Math.PI / 2, 0, 0]}
          finish={f.dark}
        />
      ))}
    </>
  );
}

function UtilitySink({ w, h, d, f }: Dimensions) {
  const wall = Math.max(0.02, Math.min(w, d) * 0.05);
  return (
    <>
      <Box size={[w, wall, d]} at={[0, h * 0.72, 0]} finish={f.metal} />
      <Box size={[wall, h * 0.72, d]} at={[-w / 2 + wall / 2, h * 0.36, 0]} finish={f.metal} />
      <Box size={[wall, h * 0.72, d]} at={[w / 2 - wall / 2, h * 0.36, 0]} finish={f.metal} />
      <Box size={[w, wall, d]} at={[0, wall / 2, 0]} finish={f.metal} />
      <Box size={[w, h * 0.06, Math.max(0.02, d * 0.06)]} at={[0, h * 0.78, -d / 2]} finish={f.pale} />
      <Cyl
        radiusTop={0.016}
        radiusBottom={0.02}
        height={h * 0.5}
        at={[0, h * 1.05, -d * 0.36]}
        finish={f.metal}
      />
      <Cyl
        radiusTop={0.016}
        radiusBottom={0.016}
        height={Math.max(0.08, d * 0.28)}
        at={[0, h * 1.28, -d * 0.22]}
        rot={[Math.PI / 2, 0, 0]}
        finish={f.metal}
      />
    </>
  );
}

function CeilingLight({ w, h, d, f }: Dimensions) {
  const radius = Math.min(w, d) * 0.36;
  return (
    <>
      <Cyl
        radiusTop={radius * 0.42}
        radiusBottom={radius * 0.42}
        height={Math.max(0.02, h * 0.08)}
        at={[0, h * 0.96, 0]}
        finish={f.metal}
      />
      <Cyl
        radiusTop={0.012}
        radiusBottom={0.012}
        height={h * 0.36}
        at={[0, h * 0.78, 0]}
        finish={f.metal}
        segments={8}
      />
      <Cyl
        radiusTop={radius * 0.42}
        radiusBottom={radius}
        height={h * 0.28}
        at={[0, h * 0.49, 0]}
        finish={f.pale}
        segments={20}
      />
      <Ball radius={radius * 0.52} at={[0, h * 0.34, 0]} finish={f.glow} />
    </>
  );
}

const RENDERERS: Record<FurnitureType, (dimensions: Dimensions) => ReactNode> = {
  bed: Bed,
  wardrobe: Wardrobe,
  nightstand: Nightstand,
  dressing_table: DressingTable,
  study_table: StudyTable,
  sofa: Sofa,
  coffee_table: CoffeeTable,
  tv_unit: TvUnit,
  television: Television,
  rug: Rug,
  plant: Plant,
  dining_table: DiningTable,
  dining_chair: DiningChair,
  storage_unit: StorageUnit,
  kitchen_counter: KitchenCounter,
  refrigerator: Refrigerator,
  sink: Sink,
  stove: Stove,
  toilet: Toilet,
  washbasin: Washbasin,
  shower: Shower,
  mirror: Mirror,
  bathroom_storage: BathroomStorage,
  washing_machine: WashingMachine,
  utility_sink: UtilitySink,
  ceiling_light: CeilingLight,
};

export function FurnitureMesh({ item }: { item: FurnitureItem }) {
  const finishes = useMemo(() => buildFinishes(item.material), [item.material]);
  const width = Math.max(item.size[0], 0.04);
  const height = Math.max(item.size[1], 0.02);
  const depth = Math.max(item.size[2], 0.04);

  // Model positions are floor-relative centres. Clamp so a floor-seated item
  // whose y is 0 (or slightly below half its height) still rests on the floor.
  const baseY = Math.max(0, item.position[1] - height / 2);

  const render = RENDERERS[item.type] ?? StorageUnit;

  return (
    <group
      position={[item.position[0], baseY, item.position[2]]}
      rotation={[0, item.rotation, 0]}
    >
      {render({ w: width, h: height, d: depth, f: finishes })}
    </group>
  );
}
