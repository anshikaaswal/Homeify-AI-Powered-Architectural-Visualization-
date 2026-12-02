#!/usr/bin/env node
/**
 * End-to-end API check for the deterministic architecture pipeline.
 * Requires a running built server (`npm run build && npm start`) with
 * ROMIFY_TEST_URL pointing at it if it is not on port 4173.
 */

import assert from "node:assert/strict";
import { readFile, writeFile, mkdtemp } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import ts from "typescript";

const BASE_URL = process.env.ROMIFY_TEST_URL || "http://127.0.0.1:4173";
const IMAGE_PATH =
  process.argv[2] ||
  path.join(process.cwd(), ".data", "local3d", "91fcac86-77dc-43d6-8cf7-882b0245cdac", "input.jpg");

function log(message) {
  console.log(`[e2e] ${message}`);
}

async function getJson(url, init) {
  const response = await fetch(url, init);
  const payload = await response.json().catch(() => null);
  assert.ok(response.ok, `${url} returned ${response.status}: ${JSON.stringify(payload)}`);
  return payload;
}

async function testLocalProjectStorage() {
  const directory = await mkdtemp(path.join(tmpdir(), "romify-save-"));
  const source = await readFile(path.join(process.cwd(), "lib", "project.action.ts"), "utf8");
  const output = path.join(directory, "project.action.mjs");
  const transpiled = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  }).outputText;
  await writeFile(output, transpiled, "utf8");

  const store = new Map();
  globalThis.window = {
    localStorage: {
      getItem: (key) => store.get(key) ?? null,
      setItem: (key, value) => store.set(key, value),
    },
  };
  globalThis.fetch = async () => ({ ok: true });

  const module = await import(pathToFileURL(output).href);
  const item = {
    id: "e2e-project",
    name: "API project",
    sourceImage: "data:image/jpeg;base64,AAAA",
    architectureUrl: "/api/models/e2e.json",
    timestamp: Date.now(),
  };
  const saved = await module.createProject({ item, visibility: "private" });
  assert.equal(saved?.id, item.id);
  assert.equal((await module.getProjectById({ id: item.id }))?.architectureUrl, "/api/models/e2e.json");
  assert.equal(await module.deleteProject({ id: item.id }), true);
  assert.equal(await module.getProjectById({ id: item.id }), null);
  log("local save/get/delete passed");
}

async function main() {
  const config = await getJson(`${BASE_URL}/api/generate`);
  assert.equal(config.configured, true, "local engine must be configured");
  assert.equal(config.engine, "deterministic");
  log(`engine=${config.engine} model=${config.model}`);

  const bytes = await readFile(IMAGE_PATH);
  const mime = /\.png$/i.test(IMAGE_PATH) ? "image/png" : "image/jpeg";
  const sourceImage = `data:${mime};base64,${bytes.toString("base64")}`;
  const job = await getJson(`${BASE_URL}/api/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt: "",
      sourceImage,
      projectId: "e2e-project",
      corrections: { rooms: [{ roomId: "room-1", name: "API Test Room", type: "living" }] },
    }),
  });
  assert.equal(job.provider, "floorplan3d");
  assert.ok(job.jobId);
  log(`job ${job.jobId} started`);

  let latest = job;
  const deadline = Date.now() + 180_000;
  while (latest.status !== "succeeded" && latest.status !== "failed" && Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 1000));
    latest = await getJson(`${BASE_URL}/api/generate/${encodeURIComponent(job.jobId)}`);
    if (latest.status === "processing") log(`${latest.progress}% ${latest.message}`);
  }
  assert.equal(latest.status, "succeeded", `job failed: ${latest.error}`);
  assert.ok(latest.architectureUrl, "structured model URL missing");
  log(`job succeeded: ${latest.architectureDetection?.rooms} rooms, ${latest.architectureDetection?.walls} walls`);

  const model = await getJson(`${BASE_URL}${latest.architectureUrl}`);
  assert.equal(model.schemaVersion, 1);
  assert.equal(model.units, "m");
  assert.ok(model.walls.length > 0);
  assert.ok(model.rooms.length > 0);
  assert.notEqual(model.validation.status, "invalid");
  assert.ok(
    model.rooms.some((room) => room.name === "API Test Room"),
    "2D room correction was not replayed",
  );
  assert.ok(model.debugArtifacts.length > 0, "debug artifacts missing");
  for (const artifact of model.debugArtifacts) {
    const response = await fetch(`${BASE_URL}${artifact.path}`);
    assert.equal(response.status, 200, `debug artifact ${artifact.path} missing`);
  }
  log(`model JSON and ${model.debugArtifacts.length} debug artifacts passed`);

  const exportFile = path.join(tmpdir(), `romify-architecture-${job.jobId}.json`);
  await writeFile(exportFile, JSON.stringify(model, null, 2), "utf8");
  assert.ok((await readFile(exportFile, "utf8")).includes('"schemaVersion": 1'));
  log("JSON export passed");

  const page = await fetch(`${BASE_URL}/visualizer/e2e-project`);
  assert.equal(page.status, 200);
  assert.ok((await page.text()).includes("Homeify"));
  log("visualizer route responded");

  await testLocalProjectStorage();
  console.log("[e2e] ALL CHECKS PASSED");
}

main().catch((error) => {
  console.error("[e2e] FAILED", error);
  process.exitCode = 1;
});
