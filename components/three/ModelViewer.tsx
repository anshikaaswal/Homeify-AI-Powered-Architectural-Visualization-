import {
  Component,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import {
  ContactShadows,
  Environment,
  Lightformer,
  OrbitControls,
  useGLTF,
} from "@react-three/drei";
import {
  ACESFilmicToneMapping,
  Box3,
  DoubleSide,
  SRGBColorSpace,
  Vector3,
  type Material,
  type Mesh,
  type MeshStandardMaterial,
  type Object3D,
  type PerspectiveCamera,
} from "three";
import {
  Eye,
  Layers,
  Maximize2,
  Pause,
  Play,
  RefreshCcw,
  RotateCcw,
  View,
} from "lucide-react";

type ModelViewerProps = {
  modelUrl: string;
  onSnapshot?: (dataUrl: string) => void;
  onError?: (message: string) => void;
};

type ViewerErrorBoundaryProps = {
  children: ReactNode;
  onError: (message: string) => void;
  resetKey: number;
};

type ViewerErrorBoundaryState = {
  error: Error | null;
};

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
      error.message || "The 3D model could not be rendered in this browser.",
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

function prepareModel(scene: Object3D) {
  scene.traverse((object) => {
    const mesh = object as Mesh;
    if (!mesh.isMesh) return;

    mesh.castShadow = true;
    mesh.receiveShadow = true;

    const materials = Array.isArray(mesh.material)
      ? mesh.material
      : [mesh.material];

    for (const material of materials) {
      if (!material) continue;
      const typedMaterial = material as MeshStandardMaterial & Material;

      if ("envMapIntensity" in typedMaterial) {
        typedMaterial.envMapIntensity = 1.15;
      }

      // Double-sided rendering keeps interior walls visible when the camera
      // moves inside an AI-generated room.
      typedMaterial.side = DoubleSide;
      typedMaterial.needsUpdate = true;
    }
  });

  return scene;
}

type ViewMode = "orbit" | "top" | "interior";

/**
 * Loads the GLB, normalises it so the floor sits on y=0 and the footprint is
 * centred, and exposes the scene for camera presets / ceiling toggling.
 */
function LoadedModel({
  url,
  showCeiling,
  onReady,
  onScene,
}: {
  url: string;
  showCeiling: boolean;
  onReady: () => void;
  onScene: (scene: Object3D) => void;
}) {
  const { scene } = useGLTF(url);
  const clonedScene = useMemo(() => {
    const clone = prepareModel((scene as Object3D).clone(true));
    clone.updateMatrixWorld(true);
    const bounds = new Box3().setFromObject(clone);
    const centre = bounds.getCenter(new Vector3());
    clone.position.set(-centre.x, -bounds.min.y, -centre.z);
    clone.updateMatrixWorld(true);
    return clone;
  }, [scene]);

  useEffect(() => {
    clonedScene.traverse((object) => {
      const name = object.name.toLowerCase();
      if (name.startsWith("__")) {
        object.visible = false;
        return;
      }
      if (name === "ceiling" || name.startsWith("ceiling-")) {
        object.visible = showCeiling;
      }
    });
    onScene(clonedScene);
    const frame = requestAnimationFrame(onReady);
    return () => cancelAnimationFrame(frame);
  }, [clonedScene, showCeiling, onReady, onScene]);

  return <primitive object={clonedScene} />;
}

/**
 * Applies orbit/top/interior camera presets from the scene bounds and the
 * embedded __view_eye / __view_target markers.
 */
function CameraRig({
  mode,
  request,
  scene,
  controlsRef,
  onReady,
}: {
  mode: ViewMode;
  request: number;
  scene: Object3D | null;
  controlsRef: React.MutableRefObject<any>;
  onReady: () => void;
}) {
  const { camera: baseCamera, scene: rootScene } = useThree();
  const camera = baseCamera as PerspectiveCamera;

  useEffect(() => {
    if (!scene) return;
    const controls = controlsRef.current;
    if (!controls) return;

    const bounds = new Box3().setFromObject(scene);
    const size = bounds.getSize(new Vector3());
    const centre = bounds.getCenter(new Vector3());
    const maxDim = Math.max(size.x, size.z, 2);

    if (mode === "top") {
      camera.up.set(0, 0, 1);
      camera.position.set(centre.x, bounds.max.y + maxDim * 1.05 + 1.5, centre.z + 0.001);
      controls.target.set(centre.x, 0, centre.z);
      camera.lookAt(controls.target);
    } else if (mode === "interior") {
      const eye =
        scene.getObjectByName("__view_eye") ??
        rootScene.getObjectByName("__view_eye");
      const target =
        scene.getObjectByName("__view_target") ??
        rootScene.getObjectByName("__view_target");
      const eyePosition = new Vector3();
      const targetPosition = new Vector3();
      if (eye && target) {
        // Trimesh writes geometry in absolute coordinates with identity node
        // transforms, so the mesh origin is not the marker position.
        new Box3().setFromObject(eye).getCenter(eyePosition);
        new Box3().setFromObject(target).getCenter(targetPosition);
      } else {
        eyePosition.set(centre.x, 1.55, centre.z);
        targetPosition.set(centre.x, 1.1, centre.z + 2);
      }
      camera.up.set(0, 1, 0);
      camera.fov = 62;
      camera.position.copy(eyePosition);
      controls.target.copy(targetPosition);
      camera.lookAt(targetPosition);
    } else {
      camera.up.set(0, 1, 0);
      camera.fov = 38;
      const radius = Math.max(size.length() / 2, 2.2);
      const distance =
        (radius / Math.sin((camera.fov * Math.PI) / 360)) * 1.02;
      const direction = new Vector3(0.92, 1.02, 0.92).normalize();
      camera.position.copy(centre).addScaledVector(direction, distance);
      controls.target.copy(centre);
      camera.lookAt(centre);
    }

    camera.near = 0.05;
    camera.far = 240;
    camera.updateProjectionMatrix();
    controls.update();
    const frame = requestAnimationFrame(onReady);
    return () => cancelAnimationFrame(frame);
  }, [mode, request, scene, camera, rootScene, controlsRef, onReady]);

  return null;
}

/** Soft fill light that follows the camera so eye-level interiors stay lit. */
function FollowLight({ active }: { active: boolean }) {
  const lightRef = useRef<any>(null);
  const { camera } = useThree();

  useFrame(() => {
    if (!lightRef.current) return;
    lightRef.current.position.copy(camera.position);
    lightRef.current.intensity = active ? 5.5 : 0;
  });

  return (
    <pointLight
      ref={lightRef}
      color="#fff0d8"
      intensity={0}
      distance={11}
      decay={2}
    />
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

  // JPEG has no alpha channel, so paint the viewer background first.
  context.fillStyle = "#f3efe8";
  context.fillRect(0, 0, targetWidth, targetHeight);
  context.drawImage(source, 0, 0, targetWidth, targetHeight);

  return target.toDataURL("image/jpeg", 0.88);
}

function CaptureView({
  ready,
  controlsRef,
  onCaptured,
}: {
  ready: boolean;
  controlsRef: React.MutableRefObject<any>;
  onCaptured: (dataUrl: string) => void;
}) {
  const { gl, camera } = useThree();
  const capturedRef = useRef(false);
  const stableSinceRef = useRef<number | null>(null);
  const signatureRef = useRef("");
  const initialSignatureRef = useRef<string | null>(null);
  const readyAtRef = useRef<number | null>(null);

  useFrame(() => {
    if (!ready || capturedRef.current) return;

    const now = performance.now();
    if (readyAtRef.current === null) readyAtRef.current = now;

    const target = controlsRef.current?.target;
    const signature = [
      camera.position.x,
      camera.position.y,
      camera.position.z,
      target?.x ?? 0,
      target?.y ?? 0,
      target?.z ?? 0,
    ]
      .map((value) => value.toFixed(3))
      .join(":");
    if (initialSignatureRef.current === null) {
      initialSignatureRef.current = signature;
    }

    if (signature !== signatureRef.current) {
      signatureRef.current = signature;
      stableSinceRef.current = now;
      return;
    }

    // Wait for the Bounds fit to move the camera off its starting pose, then
    // capture once the framing animation has settled. Fall back to whatever
    // the camera is showing if the fit never arrives.
    const forced = now - readyAtRef.current > 4000;
    if (!forced) {
      if (signature === initialSignatureRef.current) return;
      if (now - (stableSinceRef.current ?? now) < 400) return;
      if (now - readyAtRef.current < 900) return;
    }

    capturedRef.current = true;
    controlsRef.current?.saveState?.();

    const dataUrl = canvasToJpeg(gl.domElement);
    if (dataUrl) onCaptured(dataUrl);
  });

  return null;
}

export default function ModelViewer({
  modelUrl,
  onSnapshot,
  onError,
}: ModelViewerProps) {
  const [isModelReady, setIsModelReady] = useState(false);
  const [isAutoRotating, setIsAutoRotating] = useState(false);
  const [showCeiling, setShowCeiling] = useState(false);
  const [viewMode, setViewMode] = useState<ViewMode>("orbit");
  const [viewRequest, setViewRequest] = useState(0);
  const [modelScene, setModelScene] = useState<Object3D | null>(null);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const [retryKey, setRetryKey] = useState(0);
  const containerRef = useRef<HTMLDivElement>(null);
  const controlsRef = useRef<any>(null);

  useEffect(() => {
    setIsModelReady(false);
    setModelScene(null);
  }, [modelUrl]);

  const handleSnapshot = useCallback(
    (dataUrl: string) => {
      onSnapshot?.(dataUrl);
    },
    [onSnapshot],
  );

  const handleModelReady = useCallback(() => setIsModelReady(true), []);
  const handleScene = useCallback((scene: Object3D) => setModelScene(scene), []);

  const handleViewerError = useCallback(
    (message: string) => {
      setViewerError(message);
      onError?.(message);
    },
    [onError],
  );

  const applyView = useCallback((mode: ViewMode) => {
    setViewMode(mode);
    setViewRequest((value) => value + 1);
  }, []);

  const handleReset = useCallback(() => {
    setIsAutoRotating(false);
    applyView("orbit");
  }, [applyView]);

  const handleFullscreen = useCallback(() => {
    const container = containerRef.current;
    if (!container) return;

    if (document.fullscreenElement) {
      void document.exitFullscreen();
    } else {
      void container.requestFullscreen?.();
    }
  }, []);

  const handleRetry = useCallback(() => {
    setViewerError(null);
    setIsModelReady(false);
    setRetryKey((key) => key + 1);
  }, []);

  return (
    <div className="viewer-stage" ref={containerRef}>
      {!isModelReady && !viewerError && (
        <div className="viewer-loading" role="status">
          <RefreshCcw className="spinner" />
          <span>Loading 3D model…</span>
        </div>
      )}

      <ViewerErrorBoundary
        key={retryKey}
        resetKey={retryKey}
        onError={handleViewerError}
      >
        <Canvas
          shadows
          dpr={[1, 2]}
          camera={{
            position: [5, 6.5, 5.5],
            fov: 38,
            near: 0.05,
            far: 400,
          }}
          gl={{
            antialias: true,
            // ContactShadows renders into a transparent render target; an
            // opaque canvas makes that target clear opaque and tints the floor.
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
          <color attach="background" args={["#f3efe8"]} />

          <ambientLight intensity={0.46} />
          <hemisphereLight args={["#fffaf2", "#d7cec0", 0.55]} />
          <directionalLight
            castShadow
            position={[6, 9, 5]}
            intensity={1.8}
            color="#fff4e6"
            shadow-mapSize-width={2048}
            shadow-mapSize-height={2048}
            shadow-camera-near={0.5}
            shadow-camera-far={60}
            shadow-camera-left={-14}
            shadow-camera-right={14}
            shadow-camera-top={14}
            shadow-camera-bottom={-14}
            shadow-bias={-0.0004}
          />
          <directionalLight
            position={[-6, 4, -4]}
            intensity={0.65}
            color="#dbeafe"
          />

          <Environment resolution={256} frames={1}>
            <Lightformer
              form="rect"
              intensity={2.6}
              position={[0, 6, -8]}
              scale={[12, 6, 1]}
            />
            <Lightformer
              form="rect"
              intensity={1.4}
              position={[-8, 4, 4]}
              rotation-y={Math.PI / 2}
              scale={[7, 6, 1]}
              color="#ffe7cf"
            />
            <Lightformer
              form="rect"
              intensity={1.2}
              position={[8, 3, 5]}
              rotation-y={-Math.PI / 2}
              scale={[7, 6, 1]}
              color="#dce9ff"
            />
            <Lightformer
              form="ring"
              intensity={1.5}
              position={[5, 7, -4]}
              scale={4}
              color="#ffffff"
            />
          </Environment>

          <mesh
            rotation={[-Math.PI / 2, 0, 0]}
            position={[0, -0.035, 0]}
            receiveShadow
          >
            <circleGeometry args={[18, 72]} />
            <meshStandardMaterial color="#e7e0d4" roughness={0.98} />
          </mesh>

          <Suspense fallback={null}>
            <LoadedModel
              url={modelUrl}
              showCeiling={showCeiling}
              onReady={handleModelReady}
              onScene={handleScene}
            />
          </Suspense>

          <ContactShadows
            position={[0, 0.002, 0]}
            opacity={0.3}
            scale={18}
            blur={2.6}
            far={4}
            resolution={1024}
            color="#5b4c3b"
          />

          <OrbitControls
            ref={controlsRef}
            makeDefault
            enableDamping
            dampingFactor={0.06}
            minDistance={0.35}
            maxDistance={48}
            maxPolarAngle={Math.PI * 0.94}
            autoRotate={isAutoRotating}
            autoRotateSpeed={0.85}
          />

          <CameraRig
            mode={viewMode}
            request={viewRequest}
            scene={modelScene}
            controlsRef={controlsRef}
            onReady={handleModelReady}
          />
          <FollowLight active={viewMode === "interior"} />

          <CaptureView
            ready={isModelReady}
            controlsRef={controlsRef}
            onCaptured={handleSnapshot}
          />
        </Canvas>
      </ViewerErrorBoundary>

      {viewerError && (
        <div className="viewer-error" role="alert">
          <p>{viewerError}</p>
          <button type="button" onClick={handleRetry}>
            Try again
          </button>
        </div>
      )}

      <div className="viewer-hint" aria-hidden="true">
        <span>Drag to orbit</span>
        <span>Scroll to zoom</span>
        <span>Right-drag to pan</span>
      </div>

      <div className="viewer-controls">
        <button
          type="button"
          className={viewMode === "orbit" ? "is-active" : ""}
          onClick={handleReset}
          title="Dollhouse view"
        >
          <RotateCcw size={13} />
          Dollhouse
        </button>
        <button
          type="button"
          className={viewMode === "top" ? "is-active" : ""}
          onClick={() => applyView("top")}
          title="Top-down floor plan view"
        >
          <View size={13} />
          Top
        </button>
        <button
          type="button"
          className={viewMode === "interior" ? "is-active" : ""}
          onClick={() => applyView("interior")}
          title="Eye-level interior view"
        >
          <Eye size={13} />
          Interior
        </button>
        <button
          type="button"
          className={showCeiling ? "is-active" : ""}
          onClick={() => setShowCeiling((value) => !value)}
          title={showCeiling ? "Hide ceiling" : "Show ceiling"}
        >
          <Layers size={13} />
          Ceiling
        </button>
        <button
          type="button"
          className={isAutoRotating ? "is-active" : ""}
          onClick={() => setIsAutoRotating((value) => !value)}
          title={isAutoRotating ? "Stop auto-rotate" : "Start auto-rotate"}
        >
          {isAutoRotating ? <Pause size={13} /> : <Play size={13} />}
          Auto-rotate
        </button>
        <button type="button" onClick={handleFullscreen} title="Fullscreen">
          <Maximize2 size={13} />
          Fullscreen
        </button>
      </div>
    </div>
  );
}
