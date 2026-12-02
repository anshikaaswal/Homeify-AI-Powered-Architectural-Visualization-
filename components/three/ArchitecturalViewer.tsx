/**
 * Top-down architectural viewer for the validated deterministic model.
 * No GLB / pixel input: walls, openings, floors and furniture are generated
 * directly from the ArchitectureModel contract in lib/architecture.ts.
 */

import {
  Component,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ComponentRef,
  type MutableRefObject,
  type ReactNode,
} from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import {
  ContactShadows,
  Environment,
  Lightformer,
  OrbitControls,
  OrthographicCamera,
} from "@react-three/drei";
import {
  ACESFilmicToneMapping,
  DoubleSide,
  Object3D,
  Shape,
  ShapeGeometry,
  SRGBColorSpace,
  type MeshStandardMaterial,
} from "three";
import {
  Layers,
  Maximize2,
  Minus,
  Plus,
  RotateCcw,
  View,
} from "lucide-react";
import type {
  ArchitectureModel,
  Door,
  Point2,
  Room,
  Wall,
  Window as ArchitecturalWindow,
} from "../../lib/architecture";
import { FurnitureMesh } from "./Furniture";
import { getFloorTexture, getMaterialTexture } from "./localTextures";

type Props = {
  model: ArchitectureModel;
  onSnapshot?: (dataUrl: string) => void;
  onError?: (message: string) => void;
  showCeiling?: boolean;
};

type Triple = [number, number, number];

type Bounds = {
  centreX: number;
  centreZ: number;
  spanX: number;
  spanZ: number;
  maxSpan: number;
  highY: number;
  far: number;
  shadowExtent: number;
};

type WallSpan = {
  key: string;
  position: Triple;
  size: Triple;
  yaw: number;
  kind: Wall["kind"];
};

type Opening = {
  start: number;
  end: number;
  sill: number;
  head: number;
  kind: "door" | "window";
};

type CameraApi = {
  zoomBy: (factor: number) => void;
  fit: () => void;
  reset: () => void;
};

type ViewerErrorBoundaryProps = {
  children: ReactNode;
  onError: (message: string) => void;
  resetKey: number;
};

type ViewerErrorBoundaryState = { error: Error | null };

class ViewerErrorBoundary extends Component<
  ViewerErrorBoundaryProps,
  ViewerErrorBoundaryState
> {
  state: ViewerErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error) {
    this.props.onError(
      error.message || "The architectural viewer could not be rendered.",
    );
  }

  componentDidUpdate(previous: ViewerErrorBoundaryProps) {
    if (
      previous.resetKey !== this.props.resetKey &&
      this.state.error !== null
    ) {
      this.setState({ error: null });
    }
  }

  render() {
    if (this.state.error) return null;
    return this.props.children;
  }
}

function clamp(value: number, minimum: number, maximum: number) {
  return Math.max(minimum, Math.min(maximum, value));
}

function computeBounds(model: ArchitectureModel): Bounds {
  let minX = Infinity;
  let maxX = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;

  const add = (x: number, z: number, padX = 0.12, padZ = 0.12) => {
    minX = Math.min(minX, x - padX);
    maxX = Math.max(maxX, x + padX);
    minZ = Math.min(minZ, z - padZ);
    maxZ = Math.max(maxZ, z + padZ);
  };

  model.footprint.forEach(([x, z]) => add(x, z));
  model.walls.forEach((wall) => {
    add(wall.start[0], wall.start[1], wall.thickness * 0.5 + 0.12);
    add(wall.end[0], wall.end[1], wall.thickness * 0.5 + 0.12);
  });
  model.rooms.forEach((room) => {
    room.polygon.forEach(([x, z]) => add(x, z, 0.06));
  });
  model.furniture.forEach((item) => {
    add(
      item.position[0],
      item.position[2],
      item.size[0] * 0.5 + 0.1,
      item.size[2] * 0.5 + 0.1,
    );
  });

  if (!Number.isFinite(minX)) {
    minX = -4;
    maxX = 4;
    minZ = -4;
    maxZ = 4;
  }

  const spanX = Math.max(maxX - minX, 1);
  const spanZ = Math.max(maxZ - minZ, 1);
  const maxSpan = Math.max(spanX, spanZ, 2);
  const highY = maxSpan * 2.5 + 8;

  return {
    centreX: (minX + maxX) / 2,
    centreZ: (minZ + maxZ) / 2,
    spanX,
    spanZ,
    maxSpan,
    highY,
    far: highY + maxSpan * 4 + 24,
    shadowExtent: maxSpan * 0.85,
  };
}

/** Split every wall into solid/low/header spans around its openings. */
function buildWallSpans(model: ArchitectureModel): WallSpan[] {
  const spans: WallSpan[] = [];
  const seen = new Set<string>();

  const addSpan = (
    wall: Wall,
    from: number,
    to: number,
    base: number,
    top: number,
  ) => {
    const length = to - from;
    const height = top - base;
    if (length < 0.02 || height < 0.02) return;

    const dx = wall.end[0] - wall.start[0];
    const dz = wall.end[1] - wall.start[1];
    const total = Math.hypot(dx, dz);
    if (total < 0.001) return;

    const ux = dx / total;
    const uz = dz / total;
    const middle = (from + to) / 2;
    const key = [
      wall.id,
      from.toFixed(2),
      to.toFixed(2),
      base.toFixed(2),
      top.toFixed(2),
    ].join(":");
    if (seen.has(key)) return;
    seen.add(key);

    spans.push({
      key,
      position: [
        wall.start[0] + ux * middle,
        base + height / 2,
        wall.start[1] + uz * middle,
      ],
      size: [length, height, wall.thickness],
      // three.js rotates local +X towards -Z for a positive Y rotation, so
      // negate the plan yaw to align the box with start -> end.
      yaw: Math.atan2(dz, dx),
      kind: wall.kind,
    });
  };

  for (const wall of model.walls) {
    const wallLength = Math.hypot(
      wall.end[0] - wall.start[0],
      wall.end[1] - wall.start[1],
    );
    if (wallLength < 0.001) continue;

    const openings: Opening[] = [];
    for (const door of model.doors) {
      if (door.wallId !== wall.id) continue;
      openings.push({
        start: clamp(door.alongWall - door.width / 2, 0, wallLength),
        end: clamp(door.alongWall + door.width / 2, 0, wallLength),
        sill: 0,
        head: Math.min(door.height, wall.height),
        kind: "door",
      });
    }
    for (const window of model.windows) {
      if (window.wallId !== wall.id) continue;
      openings.push({
        start: clamp(window.alongWall - window.width / 2, 0, wallLength),
        end: clamp(window.alongWall + window.width / 2, 0, wallLength),
        sill: clamp(window.sillHeight, 0, wall.height),
        head: Math.min(window.sillHeight + window.height, wall.height),
        kind: "window",
      });
    }

    openings.sort((left, right) => left.start - right.start);
    let cursor = 0;
    for (const opening of openings) {
      if (opening.end <= opening.start) continue;
      if (opening.start > cursor + 0.02) {
        addSpan(wall, cursor, opening.start, 0, wall.height);
      }
      if (opening.kind === "window") {
        addSpan(wall, opening.start, opening.end, 0, opening.sill);
      }
      addSpan(wall, opening.start, opening.end, opening.head, wall.height);
      cursor = Math.max(cursor, opening.end);
    }
    if (cursor < wallLength - 0.02) {
      addSpan(wall, cursor, wallLength, 0, wall.height);
    }
  }

  return spans;
}

function usePolygonGeometry(polygon: Point2[]) {
  const geometry = useMemo(() => {
    // ShapeGeometry is in the XY plane; negating z here and rotating the mesh
    // -90 degrees about X maps local (x, y) back to world (x, z).
    const shape = new Shape();
    polygon.forEach(([x, z], index) => {
      if (index === 0) shape.moveTo(x, -z);
      else shape.lineTo(x, -z);
    });
    shape.closePath();
    return new ShapeGeometry(shape);
  }, [polygon]);

  useEffect(() => () => geometry.dispose(), [geometry]);
  return geometry;
}

function Floors({ rooms }: { rooms: Room[] }) {
  return (
    <group>
      {rooms.map((room) => (
        <Floor key={room.id} room={room} />
      ))}
    </group>
  );
}

function Floor({ room }: { room: Room }) {
  const geometry = usePolygonGeometry(room.polygon);
  const texture = useMemo(() => getFloorTexture(room.type), [room.type]);

  return (
    <mesh
      geometry={geometry}
      rotation={[-Math.PI / 2, 0, 0]}
      position={[0, -0.02, 0]}
      receiveShadow
    >
      <meshStandardMaterial
        color="#ffffff"
        map={texture}
        roughness={0.86}
        metalness={0}
        side={DoubleSide}
      />
    </mesh>
  );
}

function Ceilings({ rooms, walls, visible }: { rooms: Room[]; walls: Wall[]; visible: boolean }) {
  const height = useMemo(() => {
    const tallest = walls.reduce((max, wall) => Math.max(max, wall.height), 0);
    return Math.max(tallest, 2.6);
  }, [walls]);
  const texture = useMemo(() => getMaterialTexture("plaster"), []);

  return (
    <group visible={visible}>
      {rooms.map((room) => (
        <Ceiling key={room.id} room={room} height={height} texture={texture} />
      ))}
    </group>
  );
}

function Ceiling({ room, height, texture }: { room: Room; height: number; texture: ReturnType<typeof getMaterialTexture> }) {
  const geometry = usePolygonGeometry(room.polygon);
  return (
    <mesh
      geometry={geometry}
      rotation={[-Math.PI / 2, 0, 0]}
      position={[0, height + 0.01, 0]}
      receiveShadow
    >
      <meshStandardMaterial color="#f6f2ea" map={texture} roughness={0.98} side={DoubleSide} />
    </mesh>
  );
}

function Walls({ model }: { model: ArchitectureModel }) {
  const spans = useMemo(() => buildWallSpans(model), [model]);
  const texture = useMemo(() => getMaterialTexture("plaster"), []);

  return (
    <group>
      {spans.map((span) => (
        <mesh
          key={span.key}
          position={span.position}
          rotation={[0, -span.yaw, 0]}
          castShadow
          receiveShadow
        >
          <boxGeometry args={span.size} />
          <meshStandardMaterial
            color={span.kind === "exterior" ? "#e8e1d4" : "#f7f2e9"}
            map={texture}
            roughness={0.95}
          />
        </mesh>
      ))}
    </group>
  );
}

/** Shared placement helpers for doors and windows on the same wall. */
function wallPlacement(wall: Wall, alongWall: number) {
  const dx = wall.end[0] - wall.start[0];
  const dz = wall.end[1] - wall.start[1];
  const length = Math.hypot(dx, dz);
  const ux = length > 0.001 ? dx / length : 1;
  const uz = length > 0.001 ? dz / length : 0;
  return {
    length,
    ux,
    uz,
    yaw: Math.atan2(dz, dx),
    x: wall.start[0] + ux * alongWall,
    z: wall.start[1] + uz * alongWall,
  };
}

function DoorFixture({ door, wall }: { door: Door; wall: Wall }) {
  const placement = wallPlacement(wall, door.alongWall);
  if (placement.length < 0.001) return null;

  const width = Math.min(door.width, Math.max(0.2, placement.length));
  const height = Math.min(door.height, wall.height - 0.02);
  if (height <= 0.05) return null;

  const jamb = Math.max(0.035, wall.thickness * 0.24);
  const depth = wall.thickness + 0.02;
  const hingeSign = door.hinge === "left" ? 1 : -1;
  const hingeAlong = door.alongWall - hingeSign * width * 0.5;
  const hinge = wallPlacement(wall, hingeAlong);
  const openingAngle =
    (door.swing === "in" ? 1 : -1) * hingeSign * Math.PI * 0.36;

  return (
    <group>
      <group position={[placement.x, 0, placement.z]} rotation={[0, -placement.yaw, 0]}>
        {([-1, 1] as const).map((side) => (
          <mesh
            key={side}
            position={[side * width * 0.5, height / 2, 0]}
            castShadow
            receiveShadow
          >
            <boxGeometry args={[jamb, height, depth]} />
            <meshStandardMaterial color="#b18a5d" roughness={0.68} />
          </mesh>
        ))}
        <mesh position={[0, height + jamb / 2, 0]} castShadow receiveShadow>
          <boxGeometry args={[width + jamb * 2, jamb, depth]} />
          <meshStandardMaterial color="#b18a5d" roughness={0.68} />
        </mesh>
      </group>

      <group position={[hinge.x, 0, hinge.z]} rotation={[0, -placement.yaw + openingAngle, 0]}>
        <mesh position={[hingeSign * width * 0.5, height * 0.49, 0]} castShadow receiveShadow>
          <boxGeometry args={[Math.max(0.03, width - jamb), Math.max(0.05, height - jamb), 0.04]} />
          <meshStandardMaterial color="#a57b52" roughness={0.62} />
        </mesh>
        <mesh
          position={[hingeSign * (width - 0.1), height * 0.5, 0.04]}
          castShadow
        >
          <sphereGeometry args={[0.022, 8, 6]} />
          <meshStandardMaterial color="#c8b489" metalness={0.7} roughness={0.3} />
        </mesh>
      </group>
    </group>
  );
}

function Doors({ model }: { model: ArchitectureModel }) {
  const walls = useMemo(
    () => new Map(model.walls.map((wall) => [wall.id, wall])),
    [model.walls],
  );
  return (
    <group>
      {model.doors.map((door) => {
        const wall = walls.get(door.wallId);
        return wall ? <DoorFixture key={door.id} door={door} wall={wall} /> : null;
      })}
    </group>
  );
}

function WindowFixture({
  window,
  wall,
}: {
  window: ArchitecturalWindow;
  wall: Wall;
}) {
  const placement = wallPlacement(wall, window.alongWall);
  if (placement.length < 0.001) return null;

  const width = Math.min(window.width, Math.max(0.2, placement.length));
  const sill = clamp(window.sillHeight, 0, Math.max(0, wall.height - 0.1));
  const head = Math.min(sill + window.height, wall.height);
  if (head - sill <= 0.05) return null;

  const frame = Math.max(0.035, wall.thickness * 0.22);
  const depth = wall.thickness + 0.015;
  const middle = (sill + head) / 2;
  const divisions = clamp(Math.round(window.divisions || 1), 1, 6);

  return (
    <group position={[placement.x, 0, placement.z]} rotation={[0, -placement.yaw, 0]}>
      {([-1, 1] as const).map((side) => (
        <mesh key={side} position={[side * width * 0.5, middle, 0]} castShadow receiveShadow>
          <boxGeometry args={[frame, head - sill, depth]} />
          <meshStandardMaterial color="#e9e3d8" roughness={0.8} />
        </mesh>
      ))}
      {[sill, head].map((level) => (
        <mesh key={level} position={[0, level, 0]} castShadow receiveShadow>
          <boxGeometry args={[width, frame, depth]} />
          <meshStandardMaterial color="#e9e3d8" roughness={0.8} />
        </mesh>
      ))}
      <mesh position={[0, middle, 0]} receiveShadow>
        <boxGeometry
          args={[Math.max(0.02, width - frame * 2), Math.max(0.02, head - sill - frame * 2), 0.016]}
        />
        <meshPhysicalMaterial
          color="#d2e5ef"
          transparent
          opacity={0.4}
          roughness={0.08}
          metalness={0.14}
          envMapIntensity={1.6}
          side={DoubleSide}
        />
      </mesh>
      {Array.from({ length: Math.max(0, divisions - 1) }, (_, index) => (
        <mesh key={index} position={[-width / 2 + (width * (index + 1)) / divisions, middle, 0]} castShadow>
          <boxGeometry args={[frame * 0.65, head - sill - frame, depth * 0.8]} />
          <meshStandardMaterial color="#e9e3d8" roughness={0.8} />
        </mesh>
      ))}
      <mesh position={[0, sill - frame * 0.3, 0]} castShadow receiveShadow>
        <boxGeometry args={[width + frame * 2, frame, wall.thickness + 0.14]} />
        <meshStandardMaterial color="#ded5c6" roughness={0.9} />
      </mesh>
    </group>
  );
}

function Windows({ model }: { model: ArchitectureModel }) {
  const walls = useMemo(
    () => new Map(model.walls.map((wall) => [wall.id, wall])),
    [model.walls],
  );
  return (
    <group>
      {model.windows.map((window) => {
        const wall = walls.get(window.wallId);
        return wall ? (
          <WindowFixture key={window.id} window={window} wall={wall} />
        ) : null;
      })}
    </group>
  );
}

function Lighting({ bounds }: { bounds: Bounds }) {
  const target = useMemo(() => new Object3D(), []);
  useEffect(() => {
    target.position.set(bounds.centreX, 0, bounds.centreZ);
  }, [target, bounds]);

  return (
    <>
      <primitive object={target} />
      <ambientLight intensity={0.46} />
      <hemisphereLight args={["#fffaf2", "#d7cec0", 0.55]} />
      <directionalLight
        castShadow
        target={target}
        position={[
          bounds.centreX + bounds.maxSpan * 0.6,
          bounds.highY * 0.75,
          bounds.centreZ + bounds.maxSpan * 0.5,
        ]}
        intensity={1.7}
        color="#fff4e6"
        shadow-mapSize-width={2048}
        shadow-mapSize-height={2048}
        shadow-camera-near={0.5}
        shadow-camera-far={bounds.far}
        shadow-camera-left={-bounds.shadowExtent}
        shadow-camera-right={bounds.shadowExtent}
        shadow-camera-top={bounds.shadowExtent}
        shadow-camera-bottom={-bounds.shadowExtent}
        shadow-bias={-0.0004}
      />
      <directionalLight
        position={[
          bounds.centreX - bounds.maxSpan * 0.7,
          bounds.highY * 0.5,
          bounds.centreZ - bounds.maxSpan * 0.6,
        ]}
        intensity={0.62}
        color="#dbeafe"
      />
      <ContactShadows
        position={[bounds.centreX, 0.005, bounds.centreZ]}
        opacity={0.3}
        scale={bounds.maxSpan * 1.6}
        blur={2.6}
        far={4}
        resolution={1024}
        color="#5b4c3b"
      />
      <Suspense fallback={null}>
        <Environment resolution={256} frames={1}>
          <Lightformer
            form="rect"
            intensity={2.4}
            position={[
              bounds.centreX,
              bounds.highY * 0.5,
              bounds.centreZ - bounds.maxSpan,
            ]}
            scale={[bounds.maxSpan * 1.4, bounds.maxSpan * 0.8, 1]}
          />
          <Lightformer
            form="rect"
            intensity={1.4}
            position={[
              bounds.centreX - bounds.maxSpan,
              bounds.highY * 0.35,
              bounds.centreZ,
            ]}
            rotation-y={Math.PI / 2}
            scale={[bounds.maxSpan, bounds.maxSpan * 0.7, 1]}
            color="#ffe7cf"
          />
          <Lightformer
            form="ring"
            intensity={1.5}
            position={[
              bounds.centreX + bounds.maxSpan * 0.6,
              bounds.highY * 0.8,
              bounds.centreZ + bounds.maxSpan * 0.4,
            ]}
            scale={bounds.maxSpan * 0.6}
            color="#ffffff"
          />
        </Environment>
      </Suspense>
    </>
  );
}

/**
 * Fixed straight-down orthographic rig. Rotation is disabled; pan and zoom
 * only. Zoom buttons/fit/reset talk to this rig through a small imperative API.
 */
function CameraRig({
  bounds,
  cameraRef,
  controlsRef,
  apiRef,
  onReady,
}: {
  bounds: Bounds;
  cameraRef: MutableRefObject<ComponentRef<typeof OrthographicCamera> | null>;
  controlsRef: MutableRefObject<ComponentRef<typeof OrbitControls> | null>;
  apiRef: MutableRefObject<CameraApi | null>;
  onReady: () => void;
}) {
  const size = useThree((state) => state.size);
  const fitZoom = useMemo(() => {
    const width = Math.max(1, bounds.spanX * 1.18);
    const height = Math.max(1, bounds.spanZ * 1.18);
    return clamp(Math.min(size.width / width, size.height / height), 0.1, 40);
  }, [bounds.spanX, bounds.spanZ, size.width, size.height]);
  const minZoom = Math.max(0.08, fitZoom * 0.35);
  const maxZoom = Math.min(80, Math.max(fitZoom * 8, 2));

  const applyFit = useCallback(() => {
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!camera || !controls) return;

    camera.up.set(0, 0, 1);
    camera.position.set(bounds.centreX, bounds.highY, bounds.centreZ);
    controls.target.set(bounds.centreX, 0, bounds.centreZ);
    camera.lookAt(bounds.centreX, 0, bounds.centreZ);
    camera.zoom = fitZoom;
    camera.updateProjectionMatrix();
    controls.update();
  }, [bounds, fitZoom, cameraRef, controlsRef]);

  // Recompute the fit whenever the model bounds or the viewport change.
  useEffect(() => {
    applyFit();
    const frame = requestAnimationFrame(onReady);
    return () => cancelAnimationFrame(frame);
  }, [applyFit, onReady]);

  useEffect(() => {
    const api: CameraApi = {
      zoomBy(factor) {
        const camera = cameraRef.current;
        if (!camera) return;
        camera.zoom = clamp(camera.zoom * factor, minZoom, maxZoom);
        camera.updateProjectionMatrix();
        controlsRef.current?.update();
      },
      fit: applyFit,
      reset: applyFit,
    };
    apiRef.current = api;
    return () => {
      if (apiRef.current === api) apiRef.current = null;
    };
  }, [apiRef, applyFit, cameraRef, controlsRef, minZoom, maxZoom]);

  return (
    <>
      <OrthographicCamera
        ref={cameraRef}
        makeDefault
        position={[bounds.centreX, bounds.highY, bounds.centreZ]}
        zoom={fitZoom}
        near={0.1}
        far={bounds.far}
      />
      <OrbitControls
        ref={controlsRef}
        makeDefault
        enableRotate={false}
        enablePan
        enableZoom
        enableDamping
        dampingFactor={0.08}
        screenSpacePanning
        minZoom={minZoom}
        maxZoom={maxZoom}
      />
    </>
  );
}

function canvasToJpeg(source: HTMLCanvasElement) {
  const width = source.width || source.clientWidth;
  const height = source.height || source.clientHeight;
  if (!width || !height) return null;

  const scale = Math.min(1, 1280 / width);
  const targetWidth = Math.max(1, Math.round(width * scale));
  const targetHeight = Math.max(1, Math.round(height * scale));

  const target = document.createElement("canvas");
  target.width = targetWidth;
  target.height = targetHeight;

  const context = target.getContext("2d");
  if (!context) return null;

  // JPEG has no alpha channel: paint the viewer background first.
  context.fillStyle = "#f3efe8";
  context.fillRect(0, 0, targetWidth, targetHeight);
  context.drawImage(source, 0, 0, targetWidth, targetHeight);
  return target.toDataURL("image/jpeg", 0.88);
}

function CaptureView({
  ready,
  onCaptured,
}: {
  ready: boolean;
  onCaptured: (dataUrl: string) => void;
}) {
  const { gl, camera } = useThree();
  const capturedRef = useRef(false);
  const readyAtRef = useRef<number | null>(null);
  const stableSinceRef = useRef<number | null>(null);
  const signatureRef = useRef("");
  const callbackRef = useRef(onCaptured);

  useEffect(() => {
    callbackRef.current = onCaptured;
  }, [onCaptured]);

  useFrame(() => {
    if (!ready || capturedRef.current) return;

    const now = performance.now();
    if (readyAtRef.current === null) readyAtRef.current = now;

    const signature = [
      camera.position.x,
      camera.position.y,
      camera.position.z,
      camera.zoom,
      camera.up.x,
      camera.up.y,
      camera.up.z,
    ]
      .map((value) => value.toFixed(3))
      .join(":");
    if (signature !== signatureRef.current) {
      signatureRef.current = signature;
      stableSinceRef.current = now;
      return;
    }

    if (now - readyAtRef.current < 700) return;
    if (now - (stableSinceRef.current ?? now) < 250) return;

    const dataUrl = canvasToJpeg(gl.domElement);
    if (!dataUrl) return;
    capturedRef.current = true;
    callbackRef.current(dataUrl);
  });

  return null;
}

export default function ArchitecturalViewer({
  model,
  onSnapshot,
  onError,
  showCeiling,
}: Props) {
  const bounds = useMemo(() => computeBounds(model), [model]);
  const [ceilingVisible, setCeilingVisible] = useState(showCeiling ?? false);
  const [isReady, setIsReady] = useState(false);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const [retryKey, setRetryKey] = useState(0);
  const containerRef = useRef<HTMLDivElement>(null);
  const cameraRef = useRef<ComponentRef<typeof OrthographicCamera> | null>(null);
  const controlsRef = useRef<ComponentRef<typeof OrbitControls> | null>(null);
  const cameraApiRef = useRef<CameraApi | null>(null);

  useEffect(() => {
    if (showCeiling !== undefined) setCeilingVisible(showCeiling);
  }, [showCeiling]);

  const handleReady = useCallback(() => setIsReady(true), []);
  const handleSnapshot = useCallback(
    (dataUrl: string) => onSnapshot?.(dataUrl),
    [onSnapshot],
  );
  const handleViewerError = useCallback(
    (message: string) => {
      setViewerError(message);
      onError?.(message);
    },
    [onError],
  );

  const handleFullscreen = useCallback(() => {
    const container = containerRef.current;
    if (!container) return;
    if (document.fullscreenElement) {
      void document.exitFullscreen();
    } else {
      void container.requestFullscreen?.();
    }
  }, []);

  return (
    <div className="viewer-stage" ref={containerRef}>
      <ViewerErrorBoundary
        key={retryKey}
        resetKey={retryKey}
        onError={handleViewerError}
      >
        <Canvas
          shadows
          dpr={[1, 2]}
          gl={{
            antialias: true,
            alpha: true,
            preserveDrawingBuffer: true,
            powerPreference: "high-performance",
          }}
          onCreated={({ gl }) => {
            gl.toneMapping = ACESFilmicToneMapping;
            gl.toneMappingExposure = 1.02;
            gl.outputColorSpace = SRGBColorSpace;
          }}
        >
          <Lighting bounds={bounds} />

          <Floors rooms={model.rooms} />
          <Walls model={model} />
          <Doors model={model} />
          <Windows model={model} />
          <group>
            {model.furniture.map((item) => (
              <FurnitureMesh key={item.id} item={item} />
            ))}
          </group>
          <Ceilings
            rooms={model.rooms}
            walls={model.walls}
            visible={ceilingVisible}
          />

          <CameraRig
            bounds={bounds}
            cameraRef={cameraRef}
            controlsRef={controlsRef}
            apiRef={cameraApiRef}
            onReady={handleReady}
          />
          <CaptureView ready={isReady} onCaptured={handleSnapshot} />
        </Canvas>
      </ViewerErrorBoundary>

      {viewerError && (
        <div className="viewer-error" role="alert">
          <p>{viewerError}</p>
          <button
            type="button"
            onClick={() => {
              setViewerError(null);
              setRetryKey((key) => key + 1);
            }}
          >
            Try again
          </button>
        </div>
      )}

      <div className="viewer-hint" aria-hidden="true">
        <span>Straight-down view</span>
        <span>Drag to pan</span>
        <span>Scroll to zoom</span>
      </div>

      <div className="viewer-controls">
        <button
          type="button"
          className="view-btn is-active"
          onClick={() => cameraApiRef.current?.fit()}
          title="Straight-down top view"
        >
          <View size={13} />
          Top
        </button>
        <button
          type="button"
          className="view-btn"
          onClick={() => cameraApiRef.current?.zoomBy(1.25)}
          title="Zoom in"
        >
          <Plus size={13} />
          In
        </button>
        <button
          type="button"
          className="view-btn"
          onClick={() => cameraApiRef.current?.zoomBy(0.8)}
          title="Zoom out"
        >
          <Minus size={13} />
          Out
        </button>
        <button
          type="button"
          className="view-btn"
          onClick={() => cameraApiRef.current?.reset()}
          title="Reset view"
        >
          <RotateCcw size={13} />
          Reset
        </button>
        <button
          type="button"
          className="view-btn"
          onClick={() => cameraApiRef.current?.fit()}
          title="Fit whole floor plan"
        >
          <Maximize2 size={13} />
          Fit
        </button>
        <button
          type="button"
          className={ceilingVisible ? "view-btn is-active" : "view-btn"}
          onClick={() => setCeilingVisible((value) => !value)}
          title={ceilingVisible ? "Hide ceiling" : "Show ceiling"}
        >
          <Layers size={13} />
          Ceiling
        </button>
        <button type="button" className="view-btn" onClick={handleFullscreen} title="Fullscreen">
          <Maximize2 size={13} />
          Fullscreen
        </button>
      </div>
    </div>
  );
}
