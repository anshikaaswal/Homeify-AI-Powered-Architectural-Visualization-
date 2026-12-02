import { getServerEnv, getServerEnvNumber } from "./env.server";
import { GenerationError, toGenerationError } from "./generation-error.server";

const DEFAULT_MESHY_API_BASE = "https://api.meshy.ai";
const MESHY_REQUEST_TIMEOUT_MS = 90_000;

type MeshyTaskStatus =
  | "PENDING"
  | "IN_PROGRESS"
  | "SUCCEEDED"
  | "FAILED"
  | "CANCELED";

type MeshyTaskResponse = {
  id?: string;
  status?: string;
  progress?: number;
  model_urls?: {
    glb?: string;
  } | null;
  thumbnail_url?: string | null;
  alpha_thumbnail_url?: string | null;
  task_error?: { message?: string; code?: string } | string | null;
};

export type MeshyTaskSnapshot = {
  id: string;
  status: MeshyTaskStatus;
  progress: number;
  glbUrl?: string;
  thumbnailUrl?: string;
  alphaThumbnailUrl?: string;
  error?: string;
};

export type MeshyConfig = {
  configured: boolean;
  provider: "meshy";
  model: string;
};

const INTERIOR_PROMPT_PATTERN =
  /\b(room|interior|interiors|house|home|apartment|villa|building|kitchen|bedroom|living|bathroom|dining|office|studio|loft|hotel|cafe|restaurant|store|showroom|floor\s*plan|architecture|architectural|indoor)\b/i;

const INTERIOR_PROMPT_SUFFIX =
  "Detailed architectural 3D model, realistic PBR materials, accurate scale, complete furniture and fixtures, soft natural lighting, high quality.";

function getApiBase() {
  return (getServerEnv("MESHY_API_BASE") || DEFAULT_MESHY_API_BASE).replace(
    /\/+$/,
    "",
  );
}

function getApiKey() {
  return getServerEnv("MESHY_API_KEY");
}

function getAllowedValue<T extends string>(
  name: string,
  allowed: readonly T[],
  fallback: T,
): T {
  const raw = getServerEnv(name)?.toLowerCase();
  return raw && (allowed as readonly string[]).includes(raw)
    ? (raw as T)
    : fallback;
}

export function getMeshyConfig(): MeshyConfig {
  const model = getServerEnv("MESHY_AI_MODEL") || "latest";
  return {
    configured: Boolean(getApiKey()),
    provider: "meshy",
    model,
  };
}

export function buildMeshyPrompt(userPrompt: string) {
  const prompt = userPrompt.trim();
  if (!prompt) return "";

  if (!INTERIOR_PROMPT_PATTERN.test(prompt)) {
    return prompt.slice(0, 800);
  }

  const combined = `${prompt}. ${INTERIOR_PROMPT_SUFFIX}`;
  return combined.length <= 800 ? combined : prompt.slice(0, 800);
}

function extractTaskError(taskError: MeshyTaskResponse["task_error"]) {
  if (!taskError) return undefined;
  if (typeof taskError === "string") return taskError;
  return taskError.message || taskError.code || "The 3D generation task failed.";
}

function mapProviderHttpError(status: number, detail: string): GenerationError {
  if (status === 401) {
    return new GenerationError(
      "provider_auth",
      "The Meshy API key is invalid or missing. Check MESHY_API_KEY in your .env file and restart the app.",
      502,
    );
  }

  if (status === 402) {
    return new GenerationError(
      "provider_credits",
      "Your Meshy account has insufficient credits (or is on a plan that cannot create API tasks). Add credits in the Meshy dashboard and try again.",
      402,
    );
  }

  if (status === 403) {
    return new GenerationError(
      "provider_rejected",
      "Meshy rejected this prompt or image. Try a different description or image.",
      422,
    );
  }

  if (status === 429) {
    return new GenerationError(
      "provider_rate_limit",
      "Meshy is rate limiting requests right now. Wait a moment and try again.",
      429,
      true,
    );
  }

  if (status >= 500) {
    return new GenerationError(
      "provider_unavailable",
      "Meshy is temporarily unavailable. Please try again in a moment.",
      502,
      true,
    );
  }

  const safeDetail = detail.replace(/<[^>]+>/g, "").trim().slice(0, 300);
  return new GenerationError(
    "provider_rejected",
    `Meshy could not process this request${safeDetail ? `: ${safeDetail}` : "."}`,
    status === 400 ? 422 : 502,
    status >= 500,
  );
}

async function meshyRequest<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const apiKey = getApiKey();
  if (!apiKey) {
    throw new GenerationError(
      "not_configured",
      "3D generation is not configured. Add MESHY_API_KEY to your .env file and restart the app.",
      503,
    );
  }

  let response: Response;
  try {
    response = await fetch(`${getApiBase()}${path}`, {
      ...init,
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
        ...init.headers,
      },
      signal: AbortSignal.timeout(MESHY_REQUEST_TIMEOUT_MS),
    });
  } catch (error) {
    throw toGenerationError(error);
  }

  const bodyText = await response.text();

  if (!response.ok) {
    throw mapProviderHttpError(response.status, bodyText);
  }

  if (!bodyText) return {} as T;

  try {
    return JSON.parse(bodyText) as T;
  } catch {
    throw new GenerationError(
      "provider_unavailable",
      "Meshy returned an unreadable response. Please try again.",
      502,
      true,
    );
  }
}

function taskPath(kind: "text" | "image", taskId: string) {
  const encodedId = encodeURIComponent(taskId);
  return kind === "text"
    ? `/openapi/v2/text-to-3d/${encodedId}`
    : `/openapi/v1/image-to-3d/${encodedId}`;
}

function normalizeTask(task: MeshyTaskResponse): MeshyTaskSnapshot {
  const rawStatus = (task.status || "PENDING").toUpperCase();
  const status: MeshyTaskStatus = (
    ["PENDING", "IN_PROGRESS", "SUCCEEDED", "FAILED", "CANCELED"].includes(
      rawStatus,
    )
      ? rawStatus
      : "PENDING"
  ) as MeshyTaskStatus;

  return {
    id: task.id || "",
    status,
    progress: Math.max(0, Math.min(100, Math.round(task.progress ?? 0))),
    glbUrl: task.model_urls?.glb || undefined,
    thumbnailUrl: task.thumbnail_url || undefined,
    alphaThumbnailUrl: task.alpha_thumbnail_url || undefined,
    error: extractTaskError(task.task_error),
  };
}

export async function createTextPreviewTask(prompt: string) {
  const aiModel = getServerEnv("MESHY_AI_MODEL") || "latest";
  const requestedResolution = getAllowedValue(
    "MESHY_GEOMETRY_RESOLUTION",
    ["standard", "2k", "4k"] as const,
    "standard",
  );
  const geometryResolution =
    requestedResolution !== "standard" &&
    !["latest", "meshy-7.1", "meshy-7"].includes(aiModel)
      ? "standard"
      : requestedResolution;

  const response = await meshyRequest<{ result?: string }>(
    "/openapi/v2/text-to-3d",
    {
      method: "POST",
      body: JSON.stringify({
        mode: "preview",
        prompt: buildMeshyPrompt(prompt),
        ai_model: aiModel,
        geometry_resolution: geometryResolution,
        should_remesh: true,
        target_polycount: getServerEnvNumber("MESHY_TARGET_POLYCOUNT", 150_000),
        topology: "triangle",
        target_formats: ["glb"],
        moderation: true,
      }),
    },
  );

  if (!response.result) {
    throw new GenerationError(
      "provider_unavailable",
      "Meshy did not return a task ID for the text-to-3D job.",
      502,
      true,
    );
  }

  return response.result;
}

export async function createTextRefineTask(previewTaskId: string) {
  const textureResolution = getAllowedValue(
    "MESHY_TEXTURE_RESOLUTION",
    ["2k", "4k", "8k"] as const,
    "2k",
  );

  const response = await meshyRequest<{ result?: string }>(
    "/openapi/v2/text-to-3d",
    {
      method: "POST",
      body: JSON.stringify({
        mode: "refine",
        preview_task_id: previewTaskId,
        enable_pbr: true,
        texture_resolution: textureResolution,
        target_formats: ["glb"],
        alpha_thumbnail: true,
      }),
    },
  );

  if (!response.result) {
    throw new GenerationError(
      "provider_unavailable",
      "Meshy did not return a task ID for the texturing job.",
      502,
      true,
    );
  }

  return response.result;
}

export async function createImageTask(imageUrl: string, prompt?: string) {
  const aiModel = getServerEnv("MESHY_AI_MODEL") || "latest";
  const textureResolution = getAllowedValue(
    "MESHY_TEXTURE_RESOLUTION",
    ["2k", "4k", "8k"] as const,
    "2k",
  );

  const body: Record<string, unknown> = {
    image_url: imageUrl,
    ai_model: aiModel,
    should_texture: true,
    enable_pbr: true,
    texture_resolution: textureResolution,
    should_remesh: true,
    target_polycount: getServerEnvNumber("MESHY_TARGET_POLYCOUNT", 150_000),
    topology: "triangle",
    target_formats: ["glb"],
    auto_size: true,
    origin_at: "bottom",
    alpha_thumbnail: true,
    moderation: true,
  };

  if (prompt?.trim()) {
    body.texture_prompt = prompt.trim().slice(0, 800);
  }

  const response = await meshyRequest<{ result?: string }>(
    "/openapi/v1/image-to-3d",
    {
      method: "POST",
      body: JSON.stringify(body),
    },
  );

  if (!response.result) {
    throw new GenerationError(
      "provider_unavailable",
      "Meshy did not return a task ID for the image-to-3D job.",
      502,
      true,
    );
  }

  return response.result;
}

export async function getMeshyTask(
  taskId: string,
  kind: "text" | "image",
): Promise<MeshyTaskSnapshot> {
  const response = await meshyRequest<MeshyTaskResponse>(taskPath(kind, taskId));
  const normalized = normalizeTask(response);
  return { ...normalized, id: normalized.id || taskId };
}
