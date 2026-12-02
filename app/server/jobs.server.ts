import { promises as fs } from "node:fs";
import path from "node:path";
import type {
  ArchitectureCorrections,
  ManualScaleOptions,
} from "../../lib/architecture";
import { getServerEnv } from "./env.server";

export type GenerationPhase =
  | "queued"
  | "local"
  | "text_preview"
  | "text_refine"
  | "image"
  | "downloading"
  | "done"
  | "failed";

export type GenerationStatus =
  | "queued"
  | "processing"
  | "succeeded"
  | "failed";

export type GenerationMode = "text" | "image";

export type GenerationProvider = "meshy" | "floorplan3d";
export type FloorplanEngine = "deterministic" | "legacy";

export type ArchitectureDetectionSummary = {
  walls: number;
  rooms: number;
  doors: number;
  windows: number;
  furniture: number;
};

export type GenerationJobRecord = {
  id: string;
  provider: GenerationProvider;
  mode: GenerationMode;
  phase: GenerationPhase;
  status: GenerationStatus;
  progress: number;
  message: string;
  prompt: string;
  projectId?: string;
  taskId?: string;
  previewTaskId?: string;
  refineTaskId?: string;
  /** Local engine only: persisted upload so a restart can retry the job. */
  sourceImagePath?: string;
  engine?: FloorplanEngine;
  modelUrl?: string;
  architectureUrl?: string;
  architectureDetection?: ArchitectureDetectionSummary;
  architectureValidation?: "valid" | "valid-with-warnings" | "invalid";
  scaleOptions?: ManualScaleOptions;
  corrections?: ArchitectureCorrections;
  previewImageUrl?: string;
  thumbnailUrl?: string;
  error?: string;
  createdAt: number;
  updatedAt: number;
};

export type PublicGenerationJob = {
  jobId: string;
  provider: GenerationProvider;
  mode: GenerationMode;
  phase: GenerationPhase;
  status: GenerationStatus;
  progress: number;
  message: string;
  prompt: string;
  modelUrl?: string;
  architectureUrl?: string;
  architectureDetection?: ArchitectureDetectionSummary;
  architectureValidation?: "valid" | "valid-with-warnings" | "invalid";
  previewImageUrl?: string;
  thumbnailUrl?: string;
  error?: string;
  createdAt: number;
  updatedAt: number;
};

const JOB_ID_PATTERN = /^[A-Za-z0-9_-]+$/;

function jobDirectory() {
  return path.resolve(
    process.cwd(),
    getServerEnv("ROMIFY_JOB_DIR") || ".data/jobs",
  );
}

function jobFilePath(id: string) {
  if (!JOB_ID_PATTERN.test(id)) {
    throw new Error("Invalid generation job ID.");
  }
  return path.join(jobDirectory(), `${id}.json`);
}

export function toPublicJob(job: GenerationJobRecord): PublicGenerationJob {
  return {
    jobId: job.id,
    provider: job.provider,
    mode: job.mode,
    phase: job.phase,
    status: job.status,
    progress: Math.max(0, Math.min(100, Math.round(job.progress))),
    message: job.message,
    prompt: job.prompt,
    modelUrl: job.status === "succeeded" ? job.modelUrl : undefined,
    architectureUrl:
      job.status === "succeeded" ? job.architectureUrl : undefined,
    architectureDetection:
      job.status === "succeeded" ? job.architectureDetection : undefined,
    architectureValidation:
      job.status === "succeeded" ? job.architectureValidation : undefined,
    previewImageUrl: job.status === "succeeded" ? job.previewImageUrl : undefined,
    thumbnailUrl: job.status === "succeeded" ? job.thumbnailUrl : undefined,
    error: job.error,
    createdAt: job.createdAt,
    updatedAt: job.updatedAt,
  };
}

export async function saveJob(job: GenerationJobRecord) {
  const directory = jobDirectory();
  await fs.mkdir(directory, { recursive: true });
  const filePath = jobFilePath(job.id);
  const temporary = `${filePath}.${process.pid}.${Date.now()}.tmp`;
  const contents = JSON.stringify(job, null, 2);

  // Multiple progress callbacks can save the same job at once (local Python
  // output, provider polling, and the request that started the job). Writing
  // the final path directly can therefore interleave two JSON documents.
  // Write beside it, then atomically swap it into place.
  await fs.writeFile(temporary, contents, "utf8");
  try {
    await fs.rename(temporary, filePath);
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code !== "EEXIST" && code !== "EPERM" && code !== "EACCES") {
      await fs.rm(temporary, { force: true });
      throw error;
    }
    // Windows/OneDrive can briefly refuse a replace; remove and retry.
    await fs.rm(filePath, { force: true });
    await fs.rename(temporary, filePath);
  }
  return job;
}

function parseJobContents(contents: string): GenerationJobRecord | null {
  try {
    return JSON.parse(contents) as GenerationJobRecord;
  } catch {
    // Recover jobs written by older builds where two writers could leave
    // trailing bytes after a complete JSON object.
    const start = contents.indexOf("{");
    if (start < 0) return null;
    let depth = 0;
    let inString = false;
    let escaped = false;
    for (let index = start; index < contents.length; index += 1) {
      const character = contents[index];
      if (inString) {
        if (escaped) escaped = false;
        else if (character === "\\") escaped = true;
        else if (character === '"') inString = false;
        continue;
      }
      if (character === '"') inString = true;
      else if (character === "{") depth += 1;
      else if (character === "}") {
        depth -= 1;
        if (depth === 0) {
          try {
            return JSON.parse(contents.slice(start, index + 1)) as GenerationJobRecord;
          } catch {
            return null;
          }
        }
      }
    }
    return null;
  }
}

export async function getJob(id: string): Promise<GenerationJobRecord | null> {
  try {
    const filePath = jobFilePath(id);
    const contents = await fs.readFile(filePath, "utf8");
    const job = parseJobContents(contents);
    if (!job) {
      console.error(`Could not read generation job ${id}: invalid JSON.`);
      return null;
    }
    return job;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
    console.error(`Could not read generation job ${id}:`, error);
    return null;
  }
}

export async function deleteJob(id: string) {
  const filePath = jobFilePath(id);
  try {
    await fs.rm(filePath, { force: true });
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
  }
}

export async function pruneOldJobs(maxAgeMs = 7 * 24 * 60 * 60 * 1000) {
  const directory = jobDirectory();
  let entries: string[];
  try {
    entries = await fs.readdir(directory);
  } catch {
    return;
  }

  const cutoff = Date.now() - maxAgeMs;
  await Promise.all(
    entries
      .filter((entry) => entry.endsWith(".json"))
      .map(async (entry) => {
        const filePath = path.join(directory, entry);
        try {
          const stats = await fs.stat(filePath);
          if (stats.mtimeMs < cutoff) await fs.unlink(filePath);
        } catch {
          // A concurrent cleanup already removed it, or it is unreadable.
        }
      }),
  );

  // Local engine uploads/work files live beside the job JSON.
  const localDirectory = path.resolve(process.cwd(), ".data", "local3d");
  let localEntries: string[];
  try {
    localEntries = await fs.readdir(localDirectory);
  } catch {
    return;
  }

  await Promise.all(
    localEntries.map(async (entry) => {
      const entryPath = path.join(localDirectory, entry);
      try {
        const stats = await fs.stat(entryPath);
        if (stats.mtimeMs < cutoff) {
          await fs.rm(entryPath, { recursive: true, force: true });
        }
      } catch {
        // Best-effort cleanup only.
      }
    }),
  );
}
