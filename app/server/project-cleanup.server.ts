import { promises as fs } from "node:fs";
import path from "node:path";
import { isFloorplanConversionActive } from "./floorplan3d.server";
import { deleteJob } from "./jobs.server";
import { deleteCachedModelFiles } from "./model-cache.server";

const JOB_ID_PATTERN = /^[A-Za-z0-9_-]+$/;

/**
 * Remove the server-side artifacts produced for a deleted project. This is
 * best-effort: the local project record is already gone if a file is locked.
 */
export async function deleteGeneratedArtifacts(jobId: string) {
  if (!JOB_ID_PATTERN.test(jobId)) return false;
  if (isFloorplanConversionActive(jobId)) return false;

  await Promise.all([
    deleteCachedModelFiles(jobId),
    deleteJob(jobId),
    fs.rm(path.resolve(process.cwd(), ".data", "local3d", jobId), {
      recursive: true,
      force: true,
    }).catch(() => undefined),
  ]);

  return true;
}
