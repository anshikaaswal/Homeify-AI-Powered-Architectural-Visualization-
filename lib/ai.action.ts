import {PROGRESS_INTERVAL_MS} from "./constants";
import type {
  ArchitectureCorrections,
  ManualScaleOptions,
} from "./architecture";

export type GenerationJobStatus = "queued" | "processing" | "succeeded" | "failed";

export type GenerationJob = {
  jobId: string;
  provider: string;
  mode: "text" | "image";
  phase: string;
  status: GenerationJobStatus;
  progress: number;
  message: string;
  prompt: string;
  modelUrl?: string;
  architectureUrl?: string;
  architectureValidation?: "valid" | "valid-with-warnings" | "invalid";
  previewImageUrl?: string;
  thumbnailUrl?: string;
  error?: string;
  createdAt: number;
  updatedAt: number;
};

export type GenerationConfig = {
  configured: boolean;
  provider: string;
  engine?: string;
  model: string;
  reason?: string;
};

export type Generate3DViewParams = {
  prompt?: string;
  sourceImage?: string | null;
  projectId?: string | null;
  scaleOptions?: ManualScaleOptions;
  corrections?: ArchitectureCorrections;
  onProgress?: (job: GenerationJob) => void;
  signal?: AbortSignal;
  pollIntervalMs?: number;
  timeoutMs?: number;
};

export type Generate3DViewResult = {
  jobId: string;
  provider: string;
  mode: "text" | "image";
  prompt: string;
  modelUrl?: string;
  architectureUrl?: string;
  architectureValidation?: "valid" | "valid-with-warnings" | "invalid";
  previewImageUrl?: string;
  thumbnailUrl?: string;
};

export class GenerationRequestError extends Error {
  code?: string;
  retryable: boolean;

  constructor(message: string, code?: string, retryable = false) {
    super(message);
    this.name = "GenerationRequestError";
    this.code = code;
    this.retryable = retryable;
  }
}

type ApiErrorPayload = {
  error?: string;
  code?: string;
  retryable?: boolean;
};

async function requestJson<T>(
  url: string,
  init: RequestInit = {},
): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: {
      Accept: "application/json",
      ...init.headers,
    },
  });

  const payload = (await response.json().catch(() => null)) as
    | (T & ApiErrorPayload)
    | null;

  if (!response.ok) {
    throw new GenerationRequestError(
      payload?.error ||
        `The 3D generation request failed (${response.status}). Please try again.`,
      payload?.code,
      payload?.retryable ?? response.status >= 500,
    );
  }

  return payload as T;
}

export const getGenerationConfig = async (signal?: AbortSignal) => {
  return requestJson<GenerationConfig>("/api/generate", { signal });
};

export const startGeneration = async ({
  prompt,
  sourceImage,
  projectId,
  scaleOptions,
  corrections,
  signal,
}: {
  prompt: string;
  sourceImage?: string | null;
  projectId?: string | null;
  scaleOptions?: ManualScaleOptions;
  corrections?: ArchitectureCorrections;
  signal?: AbortSignal;
}) => {
  return requestJson<GenerationJob>("/api/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt,
      sourceImage,
      projectId,
      scaleOptions,
      corrections,
    }),
    signal,
  });
};

export const getGenerationStatus = async (
  jobId: string,
  signal?: AbortSignal,
) => {
  return requestJson<GenerationJob>(
    `/api/generate/${encodeURIComponent(jobId)}`,
    { signal, headers: { "Cache-Control": "no-cache" } },
  );
};

export const getArchitectureModel = async (
  url: string,
  signal?: AbortSignal,
) => {
  return requestJson<import("./architecture").ArchitectureModel>(url, {
    signal,
    headers: { "Cache-Control": "no-cache" },
  });
};

function wait(ms: number, signal?: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Generation cancelled.", "AbortError"));
      return;
    }

    const timeout = setTimeout(() => {
      signal?.removeEventListener("abort", handleAbort);
      resolve();
    }, ms);

    const handleAbort = () => {
      clearTimeout(timeout);
      reject(new DOMException("Generation cancelled.", "AbortError"));
    };

    signal?.addEventListener("abort", handleAbort, { once: true });
  });
}

/**
 * Starts an AI 3D generation and polls until the model is ready.
 * Throws with a user-facing message if generation fails.
 */
export const generate3DView = async ({
  prompt = "",
  sourceImage,
  projectId,
  scaleOptions,
  corrections,
  onProgress,
  signal,
  pollIntervalMs = Math.max(2000, PROGRESS_INTERVAL_MS * 25),
  timeoutMs = 15 * 60 * 1000,
}: Generate3DViewParams): Promise<Generate3DViewResult> => {
  const trimmedPrompt = prompt.trim();
  let job = await startGeneration({
    prompt: trimmedPrompt,
    sourceImage: trimmedPrompt ? undefined : sourceImage,
    projectId,
    scaleOptions: trimmedPrompt ? undefined : scaleOptions,
    corrections: trimmedPrompt ? undefined : corrections,
    signal,
  });

  onProgress?.(job);

  if (job.status === "failed") {
    throw new GenerationRequestError(
      job.error || "The 3D generation failed. Please try again.",
      "generation_failed",
    );
  }

  const startedAt = Date.now();
  let consecutivePollErrors = 0;

  while (job.status !== "succeeded") {
    if (Date.now() - startedAt > timeoutMs) {
      throw new GenerationRequestError(
        "The 3D generation took too long. Please try again with a simpler prompt or image.",
        "timeout",
        true,
      );
    }

    await wait(pollIntervalMs, signal);

    try {
      job = await getGenerationStatus(job.jobId, signal);
      consecutivePollErrors = 0;
    } catch (error) {
      if (signal?.aborted) throw error;

      consecutivePollErrors += 1;
      if (
        error instanceof GenerationRequestError &&
        !error.retryable &&
        error.code === "not_found"
      ) {
        throw error;
      }

      if (consecutivePollErrors >= 4) {
        throw error instanceof Error
          ? error
          : new GenerationRequestError(
              "Lost contact with the 3D generation service. Please try again.",
              "poll_failed",
              true,
            );
      }

      continue;
    }

    onProgress?.(job);

    if (job.status === "failed") {
      throw new GenerationRequestError(
        job.error || "The 3D generation failed. Please try again.",
        "generation_failed",
      );
    }
  }

  if (!job.modelUrl && !job.architectureUrl) {
    throw new GenerationRequestError(
      "The 3D model finished generating but no model file was returned.",
      "missing_model",
      true,
    );
  }

  return {
    jobId: job.jobId,
    provider: job.provider,
    mode: job.mode,
    prompt: job.prompt,
    modelUrl: job.modelUrl,
    architectureUrl: job.architectureUrl,
    architectureValidation: job.architectureValidation,
    previewImageUrl: job.previewImageUrl,
    thumbnailUrl: job.thumbnailUrl,
  };
};
