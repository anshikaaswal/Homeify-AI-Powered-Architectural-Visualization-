import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";

let environmentLoaded = false;

/**
 * React Router's Vite plugin loads `.env` into process.env in development.
 * `react-router-serve` does not, so load it here for `npm start` as well.
 * Existing process environment variables always win.
 */
export function loadServerEnvironment() {
  if (environmentLoaded) return;
  environmentLoaded = true;

  const envPath = resolve(process.cwd(), ".env");
  if (!existsSync(envPath)) return;

  try {
    const contents = readFileSync(envPath, "utf8");

    for (const line of contents.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith("#")) continue;

      const match = trimmed.match(
        /^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$/,
      );
      if (!match) continue;

      const [, key, rawValue] = match;
      if (process.env[key] !== undefined) continue;

      let value = rawValue.trim();
      if (
        (value.startsWith('"') && value.endsWith('"')) ||
        (value.startsWith("'") && value.endsWith("'"))
      ) {
        value = value.slice(1, -1);
      }

      process.env[key] = value;
    }
  } catch (error) {
    console.warn("Could not read .env for the 3D generation server:", error);
  }
}

export function getServerEnv(name: string): string | undefined {
  loadServerEnvironment();
  const value = process.env[name]?.trim();
  return value ? value : undefined;
}

export function getServerEnvNumber(name: string, fallback: number): number {
  const raw = getServerEnv(name);
  if (!raw) return fallback;
  const parsed = Number(raw);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}
