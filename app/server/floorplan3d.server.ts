import { spawn } from "node:child_process";
import { existsSync, promises as fs } from "node:fs";
import path from "node:path";
import { createInterface } from "node:readline";
import { getServerEnv } from "./env.server";
import { GenerationError } from "./generation-error.server";
import {
  getJob,
  saveJob,
  type GenerationJobRecord,
} from "./jobs.server";
import {
  cacheArchitectureModel,
  cacheLocalModel,
} from "./model-cache.server";
import type {
  ArchitectureCorrections,
  ManualScaleOptions,
} from "../../lib/architecture";

const DETERMINISTIC_MODEL_ID = "deterministic-opencv-v1";
const LEGACY_MODEL_ID = "resnet34-unet-cubicasa5k";
const CONVERSION_TIMEOUT_MS = 10 * 60 * 1000;
const MAX_IMAGE_BYTES = 20 * 1024 * 1024;
const MAX_STDERR_CHARS = 8_000;

export type FloorplanConfig = {
  available: boolean;
  provider: "floorplan3d";
  engine: "deterministic" | "legacy";
  model: string;
  reason?: string;
};

export type FloorplanConversionOptions = {
  scaleOptions?: ManualScaleOptions;
  corrections?: ArchitectureCorrections;
};

type ProgressPayload = {
  stage?: string;
  progress?: number;
  message?: string;
  code?: string;
};

/**
 * The local engine lives in a project-local virtualenv. An explicit
 * FLOORPLAN3D_PYTHON wins so advanced users can point at a conda/uv env.
 */
function pythonExecutable() {
  const explicit = getServerEnv("FLOORPLAN3D_PYTHON");
  if (explicit) return path.resolve(process.cwd(), explicit);

  const candidates = [
    path.join(process.cwd(), ".venv-3d", "Scripts", "python.exe"),
    path.join(process.cwd(), ".venv-3d", "bin", "python"),
  ];
  return candidates.find((candidate) => existsSync(candidate));
}

/**
 * Deterministic OpenCV reconstruction is the default. The original learned
 * segmentation path remains available explicitly for old projects/comparison.
 */
export function floorplanEngine(): "deterministic" | "legacy" {
  return getServerEnv("ROMIFY_LEGACY_3D") === "1" ? "legacy" : "deterministic";
}

export function floorplanWeightsPath() {
  const configured = getServerEnv("FLOORPLAN3D_WEIGHTS");
  if (configured) {
    const resolved = path.resolve(process.cwd(), configured);
    return path.extname(resolved)
      ? resolved
      : path.join(resolved, "best.safetensors");
  }
  return path.join(process.cwd(), "floorplan3d", "weights", "best.safetensors");
}

export function getFloorplanConfig(): FloorplanConfig {
  const engine = floorplanEngine();
  const python = pythonExecutable();
  const script =
    engine === "legacy"
      ? path.join(process.cwd(), "floorplan3d", "infer.py")
      : path.join(process.cwd(), "architectural_cv", "convert.py");
  const model = engine === "legacy" ? LEGACY_MODEL_ID : DETERMINISTIC_MODEL_ID;

  if (!existsSync(script)) {
    return {
      available: false,
      provider: "floorplan3d",
      engine,
      model,
      reason: "The local 3D engine is missing from this checkout.",
    };
  }

  if (!python) {
    return {
      available: false,
      provider: "floorplan3d",
      engine,
      model,
      reason:
        "The local 3D engine is not installed yet. Run `npm run setup:3d`, then restart the app.",
    };
  }

  if (engine === "legacy" && !existsSync(floorplanWeightsPath())) {
    return {
      available: false,
      provider: "floorplan3d",
      engine,
      model,
      reason:
        "The legacy model weights are missing. Run `npm run setup:3d -- --weights`, then restart the app.",
    };
  }

  return { available: true, provider: "floorplan3d", engine, model };
}

function extensionFromMime(mime: string) {
  if (/png/i.test(mime)) return "png";
  if (/webp/i.test(mime)) return "webp";
  return "jpg";
}

/**
 * Persist the uploaded plan so a conversion can be retried after a server
 * restart (the job JSON only stores a path, not a 20 MB base64 string).
 */
export async function materializeSourceImage(
  jobId: string,
  sourceImage: string,
): Promise<string> {
  const directory = path.join(process.cwd(), ".data", "local3d", jobId);
  await fs.mkdir(directory, { recursive: true });

  if (sourceImage.startsWith("data:")) {
    const match = /^data:image\/(png|jpe?g|webp);base64,/i.exec(sourceImage);
    if (!match) {
      throw new GenerationError(
        "invalid_request",
        "The uploaded floor plan must be a PNG, JPG, or WebP image.",
        400,
      );
    }

    const buffer = Buffer.from(sourceImage.slice(match[0].length), "base64");
    if (buffer.length === 0) {
      throw new GenerationError(
        "invalid_request",
        "The uploaded floor plan was empty. Upload the image again.",
        400,
      );
    }
    if (buffer.length > MAX_IMAGE_BYTES) {
      throw new GenerationError(
        "invalid_request",
        "The uploaded image is larger than 20 MB. Use a smaller floor plan and try again.",
        413,
      );
    }

    const extension = match[1].toLowerCase() === "jpeg" ? "jpg" : match[1].toLowerCase();
    const filePath = path.join(directory, `input.${extension}`);
    await fs.writeFile(filePath, buffer);
    return filePath;
  }

  if (!/^https?:\/\//i.test(sourceImage)) {
    throw new GenerationError(
      "invalid_request",
      "The uploaded floor plan must be an image file.",
      400,
    );
  }

  let response: Response;
  try {
    response = await fetch(sourceImage, {
      signal: AbortSignal.timeout(60_000),
    });
  } catch {
    throw new GenerationError(
      "invalid_request",
      "The uploaded floor plan could not be downloaded. Upload the image again.",
      400,
    );
  }

  if (!response.ok) {
    throw new GenerationError(
      "invalid_request",
      `The uploaded floor plan could not be downloaded (${response.status}).`,
      400,
    );
  }

  const mime = response.headers.get("content-type") || "";
  if (!/^image\//i.test(mime)) {
    throw new GenerationError(
      "invalid_request",
      "The uploaded floor plan is not a PNG, JPG, or WebP image.",
      400,
    );
  }

  const buffer = Buffer.from(await response.arrayBuffer());
  if (buffer.length === 0 || buffer.length > MAX_IMAGE_BYTES) {
    throw new GenerationError(
      "invalid_request",
      "The uploaded image was empty or larger than 20 MB.",
      400,
    );
  }

  const filePath = path.join(directory, `input.${extensionFromMime(mime)}`);
  await fs.writeFile(filePath, buffer);
  return filePath;
}

async function updateJobNow(
  id: string,
  patch: Partial<GenerationJobRecord>,
): Promise<GenerationJobRecord | null> {
  const job = await getJob(id);
  if (!job) return null;
  if (job.status === "succeeded" || job.status === "failed") return job;

  Object.assign(job, patch, { updatedAt: Date.now() });
  await saveJob(job);
  return job;
}

// Serialize read-modify-write cycles so a fast progress line cannot make a
// slower one regress the percentage.
const jobUpdates = new Map<string, Promise<GenerationJobRecord | null>>();

function updateJob(id: string, patch: Partial<GenerationJobRecord>) {
  const previous = jobUpdates.get(id) ?? Promise.resolve(null);
  const next = previous.then(
    () => updateJobNow(id, patch),
    () => updateJobNow(id, patch),
  );
  jobUpdates.set(id, next);
  void next
    .finally(() => {
      if (jobUpdates.get(id) === next) jobUpdates.delete(id);
    })
    .catch(() => undefined);
  return next;
}

async function finishWithFailure(id: string, message: string) {
  await updateJob(id, {
    status: "failed",
    phase: "failed",
    message,
    error: message,
  });
}

function friendlySpawnError(error: NodeJS.ErrnoException) {
  if (error.code === "ENOENT") {
    return "The local 3D engine could not start. Run `npm run setup:3d` and restart the app.";
  }
  return `The local 3D engine could not start (${error.message}).`;
}

function positiveNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) && value > 0
    ? value
    : undefined;
}

async function deterministicArguments(
  jobId: string,
  inputPath: string,
  outputPath: string,
  debugDirectory: string,
  options: FloorplanConversionOptions,
): Promise<string[]> {
  const args = [
    "-m",
    "architectural_cv.convert",
    "--image",
    inputPath,
    "--out",
    outputPath,
    "--debug-dir",
    debugDirectory,
  ];
  const scale = options.scaleOptions ?? {};
  const metersPerPixel = positiveNumber(scale.metersPerPixel);
  const buildingWidthM = positiveNumber(scale.buildingWidthM);
  const wallHeightM = positiveNumber(scale.wallHeightM);
  // Values outside these ranges describe no real building and would make every
  // metric threshold (door widths, room areas, furniture fit) fail.  Let the
  // Python engine calibrate automatically instead of failing the job.
  if (metersPerPixel && metersPerPixel >= 0.0001 && metersPerPixel <= 10) {
    args.push("--meters-per-pixel", String(metersPerPixel));
  }
  if (buildingWidthM && buildingWidthM >= 1.5 && buildingWidthM <= 300) {
    args.push("--building-width-m", String(buildingWidthM));
  }
  if (wallHeightM && wallHeightM >= 1.5 && wallHeightM <= 10) {
    args.push("--wall-height-m", String(wallHeightM));
  }

  const corrections = options.corrections;
  if (
    corrections &&
    ((corrections.rooms?.length ?? 0) > 0 ||
      (corrections.openings?.length ?? 0) > 0)
  ) {
    const filePath = path.join(
      process.cwd(),
      ".data",
      "local3d",
      jobId,
      "corrections.json",
    );
    await fs.writeFile(filePath, JSON.stringify(corrections), "utf8");
    args.push("--corrections", filePath);
  }
  return args;
}

async function runConversion(jobId: string): Promise<void> {
  const job = await getJob(jobId);
  if (!job || job.status === "succeeded" || job.status === "failed") return;

  const python = pythonExecutable();
  if (!python) {
    await finishWithFailure(
      jobId,
      "The local 3D engine is not installed. Run `npm run setup:3d` and restart the app.",
    );
    return;
  }

  const engine = job.engine ?? floorplanEngine();
  const weights = floorplanWeightsPath();
  if (engine === "legacy" && !existsSync(weights)) {
    await finishWithFailure(
      jobId,
      "The legacy model weights are missing. Run `npm run setup:3d -- --weights` and restart the app.",
    );
    return;
  }

  let inputPath = job.sourceImagePath;
  if (!inputPath || !existsSync(inputPath)) {
    await finishWithFailure(
      jobId,
      "The uploaded floor plan is no longer available. Upload it again and regenerate.",
    );
    return;
  }

  inputPath = path.resolve(inputPath);
  const workDirectory = path.join(process.cwd(), ".data", "local3d", jobId);
  const outputPath = path.join(
    workDirectory,
    engine === "legacy" ? "model.glb" : "architecture.json",
  );
  const debugDirectory = path.join(workDirectory, "debug");
  if (engine === "deterministic") {
    await fs.rm(outputPath, { force: true });
    await fs.rm(debugDirectory, { recursive: true, force: true });
  }
  const args =
    engine === "legacy"
      ? [
          path.join(process.cwd(), "floorplan3d", "infer.py"),
          "--image",
          inputPath,
          "--out",
          outputPath,
          "--weights",
          weights,
        ]
      : await deterministicArguments(jobId, inputPath, outputPath, debugDirectory, {
          scaleOptions: job.scaleOptions,
          corrections: job.corrections,
        });

  await updateJob(jobId, {
    phase: "local",
    status: "processing",
    engine,
    progress: Math.max(job.progress, 3),
    message:
      engine === "legacy"
        ? "Preparing the local 3D engine"
        : "Preparing the deterministic blueprint engine",
  });

  let reportedError: string | undefined;
  let stderr = "";
  let timedOut = false;

  const child = spawn(
    python,
    args,
    {
      cwd: process.cwd(),
      env: {
        ...process.env,
        PYTHONUNBUFFERED: "1",
        PYTHONIOENCODING: "utf-8",
      },
      windowsHide: true,
    },
  );

  const stdout = createInterface({ input: child.stdout });

  const timer = setTimeout(() => {
    timedOut = true;
    child.kill();
  }, CONVERSION_TIMEOUT_MS);

  stdout.on("line", (line) => {
    const trimmed = line.trim();
    if (!trimmed.startsWith("{")) return;

    let payload: ProgressPayload;
    try {
      payload = JSON.parse(trimmed) as ProgressPayload;
    } catch {
      return;
    }

    if (payload.stage === "error") {
      reportedError =
        typeof payload.message === "string" ? payload.message : undefined;
      return;
    }

    if (
      typeof payload.progress !== "number" ||
      !Number.isFinite(payload.progress)
    ) {
      return;
    }

    const progress = Math.max(
      3,
      Math.min(99, Math.round(payload.progress)),
    );
    const message =
      typeof payload.message === "string" && payload.message.trim()
        ? payload.message.trim()
        : "Reconstructing your floor plan in 3D";

    void updateJob(jobId, {
      phase: "local",
      status: "processing",
      progress,
      message,
    }).catch((error) => {
      console.warn(`Could not persist local 3D progress for ${jobId}:`, error);
    });
  });

  child.stderr.on("data", (chunk: Buffer) => {
    stderr += chunk.toString("utf8");
    if (stderr.length > MAX_STDERR_CHARS) {
      stderr = stderr.slice(-MAX_STDERR_CHARS);
    }
  });

  const exitCode = await new Promise<number | null>((resolve) => {
    let settled = false;
    const finish = (code: number | null) => {
      if (settled) return;
      settled = true;
      resolve(code);
    };

    child.on("error", (error) => {
      clearTimeout(timer);
      reportedError = friendlySpawnError(error as NodeJS.ErrnoException);
      finish(null);
    });
    child.on("close", (code) => finish(code));
  });
  clearTimeout(timer);
  stdout.close();

  if (reportedError) {
    await finishWithFailure(jobId, reportedError);
    return;
  }

  if (timedOut) {
    await finishWithFailure(
      jobId,
      "The local 3D conversion timed out. Try a simpler floor plan or a smaller image.",
    );
    return;
  }

  if (exitCode !== 0) {
    const tail = stderr
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter(Boolean)
      .slice(-3)
      .join(" ");
    console.error(`Local 3D conversion failed (${jobId}):\n${stderr}`);
    await finishWithFailure(
      jobId,
      tail
        ? `The local 3D engine could not finish this plan: ${tail.slice(0, 400)}`
        : "The local 3D engine could not finish this plan. Try a clearer, top-down floor plan.",
    );
    return;
  }

  try {
    if (engine === "legacy") {
      const modelUrl = await cacheLocalModel(outputPath, jobId);
      await updateJob(jobId, {
        phase: "done",
        status: "succeeded",
        progress: 100,
        message: "Your 3D design is ready",
        error: undefined,
        modelUrl,
      });
      return;
    }

    const { url, model } = await cacheArchitectureModel(
      outputPath,
      debugDirectory,
      jobId,
    );
    const detection = model.detection as Record<string, unknown> | undefined;
    await updateJob(jobId, {
      phase: "done",
      status: "succeeded",
      progress: 100,
      message: "Your 3D design is ready",
      error: undefined,
      architectureUrl: url,
      architectureDetection:
        detection && typeof detection === "object"
          ? {
              walls: Number(detection.walls) || 0,
              rooms: Number(detection.rooms) || 0,
              doors: Number(detection.doors) || 0,
              windows: Number(detection.windows) || 0,
              furniture: Number(detection.furniture) || 0,
            }
          : undefined,
      architectureValidation:
        model.validation && typeof model.validation === "object"
          ? ((model.validation as Record<string, unknown>).status as
              | "valid"
              | "valid-with-warnings"
              | "invalid")
          : undefined,
    });
  } catch (error) {
    const message =
      error instanceof GenerationError
        ? error.message
        : "The 3D model was created, but it could not be prepared for the viewer.";
    console.error(`Could not cache the local 3D model (${jobId}):`, error);
    await finishWithFailure(jobId, message);
  }
}

const activeConversions = new Set<string>();
let conversionQueue: Promise<void> = Promise.resolve();

export function isFloorplanConversionActive(jobId: string) {
  return activeConversions.has(jobId);
}

/**
 * Queue a conversion. Only one runs at a time so the CPU/RAM footprint stays
 * predictable on laptops; additional jobs wait their turn.
 */
export function startFloorplanConversion(job: GenerationJobRecord) {
  if (activeConversions.has(job.id)) return;
  activeConversions.add(job.id);

  const run = () => runConversion(job.id);
  const task = conversionQueue.then(run, run);

  conversionQueue = task.catch(() => undefined);
  void task
    .catch(async (error) => {
      console.error(`Unexpected local 3D failure (${job.id}):`, error);
      await finishWithFailure(
        job.id,
        "The local 3D generation failed unexpectedly. Please try again.",
      );
    })
    .finally(() => {
      activeConversions.delete(job.id);
    });
}
