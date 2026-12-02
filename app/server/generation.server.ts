import { randomUUID } from "node:crypto";
import { existsSync } from "node:fs";
import { getServerEnv, getServerEnvNumber } from "./env.server";
import {
  GenerationError,
  toGenerationError,
} from "./generation-error.server";
import {
  createImageTask,
  createTextPreviewTask,
  createTextRefineTask,
  getMeshyConfig,
  getMeshyTask,
  type MeshyTaskSnapshot,
} from "./meshy.server";
import {
  getFloorplanConfig,
  isFloorplanConversionActive,
  materializeSourceImage,
  startFloorplanConversion,
} from "./floorplan3d.server";
import type {
  ArchitectureCorrections,
  ManualScaleOptions,
  RoomType,
} from "../../lib/architecture";
import {
  downloadGeneratedModel,
  downloadPreviewImage,
} from "./model-cache.server";
import {
  getJob,
  pruneOldJobs,
  saveJob,
  toPublicJob,
  type GenerationJobRecord,
  type PublicGenerationJob,
} from "./jobs.server";

const MAX_PROMPT_LENGTH = 800;
const MAX_SOURCE_IMAGE_BYTES = 20 * 1024 * 1024;

export type StartGenerationInput = {
  prompt?: unknown;
  sourceImage?: unknown;
  projectId?: unknown;
  scaleOptions?: unknown;
  corrections?: unknown;
};

type ProviderPreference = "auto" | "local" | "meshy";

function providerPreference(): ProviderPreference {
  const raw = (getServerEnv("ROMIFY_3D_PROVIDER") || "auto").toLowerCase();
  return raw === "local" || raw === "meshy" ? raw : "auto";
}

export function isGenerationConfigured() {
  const meshy = getMeshyConfig();
  const local = getFloorplanConfig();
  const preference = providerPreference();

  if (preference === "local") {
    return {
      configured: local.available,
      provider: "floorplan3d" as const,
      engine: local.engine,
      model: local.model,
      reason: local.available ? undefined : local.reason,
    };
  }

  if (preference === "meshy") {
    return {
      configured: meshy.configured,
      provider: "meshy" as const,
      model: meshy.model,
      reason: meshy.configured
        ? undefined
        : "Add MESHY_API_KEY to .env, or set ROMIFY_3D_PROVIDER=local to use the built-in floor-plan engine.",
    };
  }

  if (meshy.configured) {
    return {
      configured: true,
      provider: "meshy" as const,
      model: meshy.model,
      reason: undefined,
    };
  }

  return {
    configured: local.available,
    provider: "floorplan3d" as const,
    engine: local.engine,
    model: local.model,
    reason: local.available ? undefined : local.reason,
  };
}

function normalizePrompt(value: unknown) {
  if (typeof value !== "string") return "";
  return value.trim().slice(0, MAX_PROMPT_LENGTH);
}

function normalizeSourceImage(value: unknown) {
  if (typeof value !== "string") return undefined;
  const image = value.trim();
  if (!image) return undefined;

  const isDataUri = /^data:image\/(?:png|jpe?g|webp);base64,/i.test(image);
  const isRemoteUrl = /^https?:\/\//i.test(image);

  if (!isDataUri && !isRemoteUrl) {
    throw new GenerationError(
      "invalid_request",
      "The uploaded floor plan must be a PNG, JPG, or WebP image.",
      400,
    );
  }

  if (isDataUri && Buffer.byteLength(image, "utf8") > MAX_SOURCE_IMAGE_BYTES) {
    throw new GenerationError(
      "invalid_request",
      "The uploaded image is larger than 20 MB. Use a smaller floor plan and try again.",
      413,
    );
  }

  return image;
}

function boundedNumber(value: unknown, minimum: number, maximum: number) {
  if (typeof value !== "number" || !Number.isFinite(value)) return undefined;
  if (value < minimum || value > maximum) return undefined;
  return value;
}

function normalizeScaleOptions(value: unknown): ManualScaleOptions | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const input = value as Record<string, unknown>;
  const result: ManualScaleOptions = {};
  const metersPerPixel = boundedNumber(input.metersPerPixel, 0.0001, 10);
  const buildingWidthM = boundedNumber(input.buildingWidthM, 1, 300);
  const wallHeightM = boundedNumber(input.wallHeightM, 1.5, 10);
  if (metersPerPixel) result.metersPerPixel = metersPerPixel;
  if (buildingWidthM) result.buildingWidthM = buildingWidthM;
  if (wallHeightM) result.wallHeightM = wallHeightM;
  return Object.keys(result).length > 0 ? result : undefined;
}

const ROOM_TYPES = new Set([
  "bedroom", "living", "dining", "kitchen", "bathroom", "toilet",
  "utility", "balcony", "porch", "hallway", "store", "unknown",
]);

function normalizeCorrections(value: unknown): ArchitectureCorrections | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const input = value as Record<string, unknown>;
  const result: ArchitectureCorrections = {};

  if (Array.isArray(input.rooms)) {
    result.rooms = input.rooms.slice(0, 100).flatMap((item) => {
      if (!item || typeof item !== "object") return [];
      const correction = item as Record<string, unknown>;
      const roomId = typeof correction.roomId === "string"
        ? correction.roomId.slice(0, 80)
        : "";
      const name = typeof correction.name === "string"
        ? correction.name.trim().slice(0, 80)
        : undefined;
      const type = typeof correction.type === "string" && ROOM_TYPES.has(correction.type)
        ? correction.type as RoomType
        : undefined;
      return roomId && (name || type) ? [{ roomId, name, type }] : [];
    });
  }

  if (Array.isArray(input.openings)) {
    result.openings = input.openings.slice(0, 100).flatMap((item) => {
      if (!item || typeof item !== "object") return [];
      const correction = item as Record<string, unknown>;
      const id = typeof correction.id === "string" ? correction.id.slice(0, 80) : "";
      const decision = correction.decision === "accept" || correction.decision === "reject"
        ? correction.decision
        : undefined;
      const kind = correction.kind === "door" || correction.kind === "window"
        ? correction.kind
        : undefined;
      return id && decision ? [{ id, decision, kind }] : [];
    });
  }

  return (result.rooms?.length || result.openings?.length) ? result : undefined;
}

export async function startGeneration(
  input: StartGenerationInput,
): Promise<PublicGenerationJob> {
  const config = isGenerationConfigured();
  if (!config.configured) {
    throw new GenerationError(
      "not_configured",
      config.reason ||
        "3D generation is not configured. Run `npm run setup:3d` or add MESHY_API_KEY to your .env file and restart the app.",
      503,
    );
  }

  const prompt = normalizePrompt(input.prompt);
  const sourceImage = normalizeSourceImage(input.sourceImage);
  const scaleOptions = normalizeScaleOptions(input.scaleOptions);
  const corrections = normalizeCorrections(input.corrections);

  if (!prompt && !sourceImage) {
    throw new GenerationError(
      "invalid_request",
      "Enter a design prompt or upload a floor plan before generating.",
      400,
    );
  }

  const mode = prompt ? "text" : "image";
  const preference = providerPreference();
  const local = getFloorplanConfig();
  const meshy = getMeshyConfig();

  // In auto mode an uploaded floor plan goes to the local engine even when a
  // Meshy key is present: it reconstructs architecture instead of fusing the
  // drawing into a generic mesh. Text prompts still use Meshy.
  let useLocal = false;
  if (mode === "image" && preference !== "meshy") {
    useLocal = local.available;
  }

  if (mode === "image" && !useLocal && !meshy.configured) {
    throw new GenerationError(
      "not_configured",
      local.reason ||
        "Local 3D generation is unavailable. Run `npm run setup:3d` and restart the app.",
      503,
    );
  }

  if (mode === "text" && !meshy.configured) {
    throw new GenerationError(
      "not_configured",
      preference === "local"
        ? "The local open-source engine needs an uploaded floor plan. Set ROMIFY_3D_PROVIDER=auto and add a Meshy key for text prompts."
        : "Text-only 3D generation needs a Meshy API key. Add MESHY_API_KEY to .env, or upload a floor plan to use the local open-source engine.",
      503,
    );
  }

  const now = Date.now();
  const id = randomUUID();

  const job: GenerationJobRecord = {
    id,
    provider: useLocal ? "floorplan3d" : "meshy",
    mode,
    phase: "queued",
    status: "queued",
    progress: 0,
    message: "Preparing your 3D generation",
    prompt,
    engine: useLocal ? local.engine : undefined,
    scaleOptions: useLocal ? scaleOptions : undefined,
    corrections: useLocal ? corrections : undefined,
    projectId:
      typeof input.projectId === "string"
        ? input.projectId.slice(0, 120)
        : undefined,
    createdAt: now,
    updatedAt: now,
  };

  await saveJob(job);
  void pruneOldJobs();

  try {
    if (useLocal) {
      job.sourceImagePath = await materializeSourceImage(id, sourceImage!);
      job.phase = "local";
      job.status = "processing";
      job.progress = 3;
      job.message = "Preparing the local 3D engine";
      job.updatedAt = Date.now();
      await saveJob(job);
      startFloorplanConversion(job);
      return toPublicJob(job);
    }

    if (mode === "text") {
      const previewTaskId = await createTextPreviewTask(prompt);
      job.previewTaskId = previewTaskId;
      job.taskId = previewTaskId;
      job.phase = "text_preview";
      job.status = "processing";
      job.progress = 4;
      job.message = "Generating 3D geometry from your prompt";
    } else {
      const imageTaskId = await createImageTask(sourceImage!, prompt);
      job.taskId = imageTaskId;
      job.phase = "image";
      job.status = "processing";
      job.progress = 4;
      job.message = "Reconstructing your floor plan in 3D";
    }

    job.updatedAt = Date.now();
    await saveJob(job);
    return toPublicJob(job);
  } catch (error) {
    const generationError = toGenerationError(error);
    job.status = "failed";
    job.phase = "failed";
    job.error = generationError.message;
    job.message = generationError.message;
    job.updatedAt = Date.now();
    await saveJob(job);
    throw generationError;
  }
}

function markFailed(job: GenerationJobRecord, message: string) {
  job.status = "failed";
  job.phase = "failed";
  job.error = message;
  job.message = message;
  job.updatedAt = Date.now();
}

function providerFailureMessage(task: MeshyTaskSnapshot, fallback: string) {
  return task.error || fallback;
}

async function completeJob(
  job: GenerationJobRecord,
  task: MeshyTaskSnapshot,
): Promise<PublicGenerationJob> {
  if (!task.glbUrl) {
    markFailed(
      job,
      "The 3D generation finished, but the AI service did not return a model file. Please regenerate the design.",
    );
    await saveJob(job);
    return toPublicJob(job);
  }

  job.phase = "downloading";
  job.status = "processing";
  job.progress = 96;
  job.message = "Downloading the finished 3D model";
  job.updatedAt = Date.now();
  await saveJob(job);

  try {
    job.modelUrl = await downloadGeneratedModel(task.glbUrl, job.id);

    const previewSource = task.alphaThumbnailUrl || task.thumbnailUrl;
    if (previewSource) {
      const cachedPreview = await downloadPreviewImage(previewSource, job.id);
      job.previewImageUrl = cachedPreview || previewSource;
      job.thumbnailUrl = previewSource;
    }

    job.phase = "done";
    job.status = "succeeded";
    job.progress = 100;
    job.message = "Your 3D design is ready";
    job.error = undefined;
    job.updatedAt = Date.now();
    await saveJob(job);
    return toPublicJob(job);
  } catch (error) {
    const generationError = toGenerationError(error);
    markFailed(job, generationError.message);
    await saveJob(job);
    return toPublicJob(job);
  }
}

async function advanceJob(job: GenerationJobRecord) {
  if (job.phase === "local") {
    // The conversion is a background process and writes its own progress.
    // If it is not running, the server was restarted mid-job: retry from the
    // persisted upload when possible instead of failing a long computation.
    if (!isFloorplanConversionActive(job.id)) {
      if (job.sourceImagePath && existsSync(job.sourceImagePath)) {
        startFloorplanConversion(job);
      } else {
        markFailed(
          job,
          "The local 3D conversion was interrupted. Upload the floor plan again and regenerate.",
        );
        await saveJob(job);
      }
    }
    return;
  }

  if (job.phase === "text_preview") {
    if (!job.taskId) {
      markFailed(job, "The text-to-3D job is missing its provider task ID.");
      await saveJob(job);
      return;
    }

    const task = await getMeshyTask(job.taskId, "text");

    if (task.status === "FAILED" || task.status === "CANCELED") {
      markFailed(
        job,
        providerFailureMessage(
          task,
          "Meshy could not generate a 3D model from this prompt. Try describing the design differently.",
        ),
      );
      await saveJob(job);
      return;
    }

    if (task.status === "SUCCEEDED") {
      job.progress = Math.max(job.progress, 52);
      job.message = "Adding realistic materials and lighting";
      job.phase = "text_refine";
      job.updatedAt = Date.now();
      await saveJob(job);

      const refineTaskId = await createTextRefineTask(task.id || job.taskId);
      job.refineTaskId = refineTaskId;
      job.taskId = refineTaskId;
      job.progress = 55;
      job.updatedAt = Date.now();
      await saveJob(job);
      return;
    }

    job.progress = Math.max(job.progress, 4 + task.progress * 0.48);
    job.message = `Generating 3D geometry (${task.progress}%)`;
    job.updatedAt = Date.now();
    await saveJob(job);
    return;
  }

  if (job.phase === "text_refine" || job.phase === "image") {
    if (!job.taskId) {
      markFailed(job, "The 3D job is missing its provider task ID.");
      await saveJob(job);
      return;
    }

    const kind = job.phase === "text_refine" ? "text" : "image";
    const task = await getMeshyTask(job.taskId, kind);

    if (task.status === "FAILED" || task.status === "CANCELED") {
      markFailed(
        job,
        providerFailureMessage(
          task,
          "The AI service could not finish the 3D model. Please try again.",
        ),
      );
      await saveJob(job);
      return;
    }

    if (task.status === "SUCCEEDED") {
      await completeJob(job, task);
      return;
    }

    job.progress = Math.max(
      job.progress,
      job.phase === "text_refine"
        ? 55 + task.progress * 0.4
        : 4 + task.progress * 0.9,
    );
    job.message =
      job.phase === "text_refine"
        ? `Applying materials and textures (${task.progress}%)`
        : `Reconstructing your design in 3D (${task.progress}%)`;
    job.updatedAt = Date.now();
    await saveJob(job);
    return;
  }

  if (job.phase === "queued" || job.phase === "downloading") {
    // The provider task has not been created yet, or a download was interrupted.
    if (job.status === "processing" && job.taskId && job.phase === "queued") {
      job.phase = job.mode === "text" ? "text_preview" : "image";
      await saveJob(job);
      return;
    }

    markFailed(job, "The 3D generation was interrupted. Please try again.");
    await saveJob(job);
  }
}

const inFlightJobs = new Map<string, Promise<PublicGenerationJob>>();

async function refreshJob(id: string): Promise<PublicGenerationJob> {
  const job = await getJob(id);
  if (!job) {
    throw new GenerationError(
      "not_found",
      "That 3D generation job could not be found.",
      404,
    );
  }

  if (job.status === "succeeded" || job.status === "failed") {
    return toPublicJob(job);
  }

  const maxAgeMs = getServerEnvNumber(
    "ROMIFY_MAX_GENERATION_MS",
    15 * 60 * 1000,
  );

  if (Date.now() - job.createdAt > maxAgeMs) {
    markFailed(
      job,
      "The 3D generation took too long and timed out. Please try again with a simpler prompt or image.",
    );
    await saveJob(job);
    return toPublicJob(job);
  }

  try {
    await advanceJob(job);
  } catch (error) {
    const generationError = toGenerationError(error);
    markFailed(job, generationError.message);
    await saveJob(job);
  }

  // Local conversions are advanced by a background process. Re-read so the
  // poll response reflects progress it wrote after this request loaded the
  // job.
  const latest = await getJob(id);
  return toPublicJob(latest ?? job);
}

export function refreshGeneration(id: string): Promise<PublicGenerationJob> {
  const existing = inFlightJobs.get(id);
  if (existing) return existing;

  const promise = refreshJob(id).finally(() => {
    inFlightJobs.delete(id);
  });

  inFlightJobs.set(id, promise);
  return promise;
}
