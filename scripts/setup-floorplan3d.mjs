#!/usr/bin/env node
/**
 * Install the local floor-plan -> 3D engines.
 *
 * Creates a project-local Python virtualenv (.venv-3d) and installs the
 * deterministic OpenCV reconstruction stack. The original learned engine is
 * preserved but its weights are only downloaded when --weights/--force is used.
 * Safe to re-run.
 *
 * Usage:
 *   npm run setup:3d                         # deterministic engine
 *   npm run setup:3d -- --weights            # also install legacy ML weights
 *   npm run setup:3d -- --force              # reinstall and refresh weights
 */

import { spawnSync } from "node:child_process";
import { createWriteStream, existsSync, promises as fs } from "node:fs";
import path from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const VENV_DIR = path.join(ROOT, ".venv-3d");
const IS_WINDOWS = process.platform === "win32";
const VENV_PYTHON = path.join(
  VENV_DIR,
  IS_WINDOWS ? "Scripts/python.exe" : "bin/python",
);
const args = new Set(process.argv.slice(2));
const force = args.has("--force");
const skipWeights = args.has("--skip-weights");
const wantWeights = args.has("--weights") || (force && !skipWeights);

const REQUIREMENTS = path.join(
  ROOT,
  wantWeights ? "floorplan3d" : "architectural_cv",
  "requirements.txt",
);
const WEIGHTS_DIR = path.join(ROOT, "floorplan3d", "weights");
const WEIGHTS_PATH = path.join(WEIGHTS_DIR, "best.safetensors");
const WEIGHTS_URL =
  "https://huggingface.co/Yytsi/floorplan-to-3d-walls/resolve/main/best.safetensors";

function log(message) {
  console.log(`\n[3d] ${message}`);
}

function commandExists(command, commandArgs = ["--version"]) {
  const result = spawnSync(command, commandArgs, {
    cwd: ROOT,
    stdio: "ignore",
    shell: false,
  });
  return result.status === 0;
}

function findSystemPython() {
  const explicit = process.env.FLOORPLAN3D_PYTHON || process.env.PYTHON;
  if (explicit && existsSync(explicit)) {
    return { command: explicit, args: [] };
  }

  const candidates = [
    { command: "python", args: [] },
    { command: "python3", args: [] },
    { command: "py", args: ["-3"] },
  ];

  for (const candidate of candidates) {
    if (commandExists(candidate.command, [...candidate.args, "--version"])) {
      return candidate;
    }
  }

  return undefined;
}

function run(command, commandArgs, label) {
  log(label);
  const result = spawnSync(command, commandArgs, {
    cwd: ROOT,
    stdio: "inherit",
    shell: false,
  });
  if (result.error) {
    throw result.error;
  }
  if (result.status !== 0) {
    throw new Error(`${label} failed with exit code ${result.status}.`);
  }
}

function pythonVersion(python) {
  const result = spawnSync(python, ["-c", "import sys; print('.'.join(map(str, sys.version_info[:2])))"], {
    cwd: ROOT,
    encoding: "utf8",
  });
  return result.status === 0 ? result.stdout.trim() : undefined;
}

async function downloadWeights() {
  log("Downloading the CubiCasa5K wall/door/window model (about 93 MB)");

  await fs.mkdir(WEIGHTS_DIR, { recursive: true });
  const temporary = `${WEIGHTS_PATH}.download`;

  const response = await fetch(WEIGHTS_URL, {
    redirect: "follow",
    signal: AbortSignal.timeout(15 * 60 * 1000),
  });
  if (!response.ok || !response.body) {
    throw new Error(
      `Could not download the model weights (${response.status} ${response.statusText}).`,
    );
  }

  const total = Number(response.headers.get("content-length")) || 0;
  let received = 0;
  let lastPercent = -1;

  const stream = Readable.fromWeb(response.body);
  stream.on("data", (chunk) => {
    received += chunk.length;
    const percent = total
      ? Math.floor((received / total) * 100)
      : Math.floor(received / (1024 * 1024));
    if (percent !== lastPercent && percent % 5 === 0) {
      lastPercent = percent;
      const label = total
        ? `${percent}%`
        : `${Math.round(received / (1024 * 1024))} MB`;
      process.stdout.write(`\r[3d] weights: ${label}   `);
    }
  });

  await pipeline(stream, createWriteStream(temporary));

  const stats = await fs.stat(temporary);
  if (stats.size < 1024 * 1024) {
    await fs.unlink(temporary).catch(() => undefined);
    throw new Error("The downloaded weights look truncated. Try again.");
  }

  await fs.rename(temporary, WEIGHTS_PATH);
  process.stdout.write("\n");
  log(`Weights ready (${(stats.size / (1024 * 1024)).toFixed(1)} MB)`);
}

async function main() {
  log("Setting up the local open-source 3D engine");

  const systemPython = findSystemPython();
  if (!systemPython) {
    throw new Error(
      "Python 3.10+ was not found. Install Python from https://python.org and re-run `npm run setup:3d`.",
    );
  }

  const version = pythonVersion(systemPython.command);
  if (version) {
    log(`Using Python ${version} (${systemPython.command})`);
    const [major, minor] = version.split(".").map(Number);
    if (major < 3 || (major === 3 && minor < 10)) {
      throw new Error(
        `Python 3.10+ is required; found ${version}. Install a newer Python and re-run.`,
      );
    }
  }

  if (!existsSync(VENV_PYTHON)) {
    run(
      systemPython.command,
      [...systemPython.args, "-m", "venv", VENV_DIR],
      "Creating .venv-3d",
    );
  } else {
    log("Using the existing .venv-3d");
  }

  const requiredModules = wantWeights
    ? "torch, torchvision, cv2, trimesh, mapbox_earcut, shapely, safetensors, segmentation_models_pytorch, rapidocr_onnxruntime"
    : "cv2, numpy, PIL, shapely, rapidocr_onnxruntime";
  const dependenciesCheck = spawnSync(
    VENV_PYTHON,
    ["-c", `import ${requiredModules}`],
    { cwd: ROOT, stdio: "ignore" },
  );

  if (force || dependenciesCheck.status !== 0) {
    run(
      VENV_PYTHON,
      ["-m", "pip", "install", "--upgrade", "pip"],
      "Upgrading pip",
    );
    run(
      VENV_PYTHON,
      ["-m", "pip", "install", "-r", REQUIREMENTS],
      wantWeights
        ? "Installing CPU PyTorch and geometry libraries (this can take a few minutes)"
        : "Installing deterministic OpenCV and OCR libraries",
    );
  } else {
    log("Python dependencies are already installed");
  }

  if (!wantWeights) {
    log("Skipping legacy ML weights; the deterministic OpenCV engine needs none.");
  } else if (!force && existsSync(WEIGHTS_PATH)) {
    log("Legacy model weights are already present");
  } else {
    await downloadWeights();
  }

  log("Local 3D engine is ready. Start the app with `npm run dev`.");
  log(
    "Uploaded floor plans are reconstructed locally; no API key is needed for image-to-3D.",
  );
}

main().catch((error) => {
  console.error(`\n[3d] Setup failed: ${error.message}`);
  process.exitCode = 1;
});
