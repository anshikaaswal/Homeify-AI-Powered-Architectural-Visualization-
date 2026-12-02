import { promises as fs } from "node:fs";
import path from "node:path";
import { getServerEnv } from "./env.server";
import { GenerationError } from "./generation-error.server";

const FILE_NAME_PATTERN = /^[A-Za-z0-9_-]+\.(glb|json|png|jpg|jpeg|webp)$/i;
const MAX_MODEL_BYTES = 200 * 1024 * 1024;
const DOWNLOAD_TIMEOUT_MS = 180_000;

const MIME_TYPES: Record<string, string> = {
  ".glb": "model/gltf-binary",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
};

function modelDirectory() {
  return path.resolve(
    process.cwd(),
    getServerEnv("ROMIFY_MODEL_DIR") || ".data/models",
  );
}

function modelPathForId(id: string, extension: string) {
  if (!/^[A-Za-z0-9_-]+$/.test(id)) {
    throw new GenerationError(
      "internal",
      "The generated model has an invalid identifier.",
      500,
    );
  }
  return path.join(modelDirectory(), `${id}.${extension}`);
}

export function isValidModelFileName(fileName: string) {
  return FILE_NAME_PATTERN.test(fileName);
}

export async function downloadGeneratedModel(url: string, jobId: string) {
  let response: Response;
  try {
    response = await fetch(url, {
      signal: AbortSignal.timeout(DOWNLOAD_TIMEOUT_MS),
    });
  } catch (error) {
    throw new GenerationError(
      "model_download",
      "The AI model was generated, but the download failed. Please regenerate the design.",
      502,
      true,
    );
  }

  if (!response.ok) {
    throw new GenerationError(
      "model_download",
      `The AI model was generated, but the download failed (${response.status}). Please regenerate the design.`,
      502,
      true,
    );
  }

  const buffer = Buffer.from(await response.arrayBuffer());
  if (buffer.length === 0 || buffer.length > MAX_MODEL_BYTES) {
    throw new GenerationError(
      "model_download",
      "The AI model file was empty or too large to display.",
      502,
    );
  }

  if (buffer.subarray(0, 4).toString("ascii") !== "glTF") {
    throw new GenerationError(
      "model_download",
      "The AI service did not return a valid GLB model.",
      502,
      true,
    );
  }

  const filePath = modelPathForId(jobId, "glb");
  await fs.mkdir(path.dirname(filePath), { recursive: true });
  await fs.writeFile(filePath, buffer);

  return `/api/models/${jobId}.glb`;
}

/**
 * Copy a GLB produced by the local engine into the public model cache.
 * Mirrors the validation applied to provider downloads so the viewer never
 * receives a truncated or non-GLB file.
 */
export async function cacheLocalModel(sourcePath: string, jobId: string) {
  const buffer = await fs.readFile(sourcePath).catch(() => null);
  if (!buffer || buffer.length === 0 || buffer.length > MAX_MODEL_BYTES) {
    throw new GenerationError(
      "model_download",
      "The local 3D engine produced an empty or oversized model file.",
      500,
    );
  }

  if (buffer.subarray(0, 4).toString("ascii") !== "glTF") {
    throw new GenerationError(
      "model_download",
      "The local 3D engine did not produce a valid GLB model.",
      500,
    );
  }

  const filePath = modelPathForId(jobId, "glb");
  await fs.mkdir(path.dirname(filePath), { recursive: true });
  await fs.writeFile(filePath, buffer);

  return `/api/models/${jobId}.glb`;
}

/**
 * Publish the deterministic engine's structured model and its stage debug
 * images. Debug paths in the JSON are rewritten to public cache URLs so the
 * visualizer can show them without filesystem access.
 */
export async function cacheArchitectureModel(
  sourcePath: string,
  debugDirectory: string | undefined,
  jobId: string,
) {
  if (!/^[A-Za-z0-9_-]+$/.test(jobId)) {
    throw new GenerationError(
      "internal",
      "The architecture model has an invalid identifier.",
      500,
    );
  }

  const raw = await fs.readFile(sourcePath, "utf8");
  if (!raw || raw.length > MAX_MODEL_BYTES) {
    throw new GenerationError(
      "model_download",
      "The local engine produced an empty or oversized architecture model.",
      500,
    );
  }

  let model: Record<string, unknown>;
  try {
    model = JSON.parse(raw) as Record<string, unknown>;
  } catch {
    throw new GenerationError(
      "model_download",
      "The local engine produced an invalid architecture model.",
      500,
    );
  }

  if (
    model.schemaVersion !== 1 ||
    !Array.isArray(model.walls) ||
    !Array.isArray(model.rooms) ||
    !Array.isArray(model.doors) ||
    !Array.isArray(model.windows) ||
    !model.validation ||
    !model.scale
  ) {
    throw new GenerationError(
      "model_download",
      "The local engine produced an incomplete architecture model.",
      500,
    );
  }

  const directory = modelDirectory();
  await fs.mkdir(directory, { recursive: true });
  const target = path.join(directory, `${jobId}.json`);
  await fs.writeFile(target, JSON.stringify(model), "utf8");

  const artifacts = Array.isArray(model.debugArtifacts) ? model.debugArtifacts : [];
  const published: Array<{ key: string; label: string; path: string }> = [];
  for (const item of artifacts) {
    if (!item || typeof item !== "object") continue;
    const artifact = item as Record<string, unknown>;
    const baseName = path.basename(String(artifact.path || ""));
    const extension = path.extname(baseName).toLowerCase();
    if (![".png", ".jpg", ".jpeg", ".webp"].includes(extension)) continue;
    const stem = path.basename(baseName, extension).replace(/[^A-Za-z0-9_-]/g, "_");
    const fileName = `${stem}${extension}`;
    if (!debugDirectory) continue;

    try {
      const source = path.join(debugDirectory, baseName);
      const buffer = await fs.readFile(source);
      const publishedName = `${jobId}-${fileName}`;
      await fs.writeFile(path.join(directory, publishedName), buffer);
      published.push({
        key: String(artifact.key || fileName),
        label: String(artifact.label || fileName),
        path: `/api/models/${publishedName}`,
      });
    } catch {
      // A missing debug image must not invalidate the architecture model.
    }
  }
  model.debugArtifacts = published;
  await fs.writeFile(target, JSON.stringify(model), "utf8");

  return { url: `/api/models/${jobId}.json`, model };
}

export async function downloadPreviewImage(url: string, jobId: string) {
  try {
    const response = await fetch(url, {
      signal: AbortSignal.timeout(60_000),
    });

    if (!response.ok) return undefined;

    const contentType = (response.headers.get("content-type") || "").toLowerCase();
    const extension = contentType.includes("png")
      ? "png"
      : contentType.includes("webp")
        ? "webp"
        : "jpg";

    const buffer = Buffer.from(await response.arrayBuffer());
    if (buffer.length === 0 || buffer.length > 20 * 1024 * 1024) return undefined;

    const filePath = modelPathForId(jobId, extension);
    await fs.mkdir(path.dirname(filePath), { recursive: true });
    await fs.writeFile(filePath, buffer);

    return `/api/models/${jobId}.${extension}`;
  } catch (error) {
    console.warn(`Could not cache the 3D preview image for ${jobId}:`, error);
    return undefined;
  }
}

export async function deleteCachedModelFiles(jobId: string) {
  if (!/^[A-Za-z0-9_-]+$/.test(jobId)) return;

  await Promise.all(
    ["glb", "json", "png", "jpg", "jpeg", "webp"].map(async (extension) => {
      try {
        await fs.rm(modelPathForId(jobId, extension), { force: true });
      } catch {
        // Best-effort cleanup only.
      }
    }),
  );

  try {
    const entries = await fs.readdir(modelDirectory());
    await Promise.all(
      entries
        .filter((entry) => entry.startsWith(`${jobId}-`) &&
          /\.(png|jpg|jpeg|webp)$/i.test(entry))
        .map((entry) => fs.rm(path.join(modelDirectory(), entry), { force: true })),
    );
  } catch {
    // Best-effort cleanup only.
  }
}

export async function readModelFile(fileName: string) {
  if (!isValidModelFileName(fileName)) return null;

  const filePath = path.join(modelDirectory(), fileName);
  try {
    const [buffer, stats] = await Promise.all([
      fs.readFile(filePath),
      fs.stat(filePath),
    ]);
    const extension = path.extname(fileName).toLowerCase();

    return {
      buffer,
      contentType: MIME_TYPES[extension] || "application/octet-stream",
      lastModified: stats.mtime.toUTCString(),
    };
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw error;
  }
}
