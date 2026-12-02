import { getServerEnvNumber } from "./env.server";
import { GenerationError } from "./generation-error.server";

const requestBuckets = new Map<string, number[]>();
let lastCleanup = Date.now();

function cleanup(now: number, windowMs: number) {
  if (now - lastCleanup < 60_000) return;
  lastCleanup = now;
  for (const [key, timestamps] of requestBuckets) {
    const recent = timestamps.filter((timestamp) => now - timestamp < windowMs);
    if (recent.length === 0) requestBuckets.delete(key);
    else requestBuckets.set(key, recent);
  }
}

export function getClientIdentifier(request: Request) {
  const forwarded = request.headers.get("x-forwarded-for");
  if (forwarded) {
    const first = forwarded.split(",")[0]?.trim();
    if (first) return first;
  }

  return (
    request.headers.get("cf-connecting-ip") ||
    request.headers.get("x-real-ip") ||
    "local"
  );
}

export function assertGenerationRateLimit(identifier: string) {
  const limit = Math.max(
    1,
    Math.round(getServerEnvNumber("ROMIFY_GENERATION_LIMIT", 6)),
  );
  const windowMs = getServerEnvNumber(
    "ROMIFY_GENERATION_WINDOW_MS",
    10 * 60 * 1000,
  );
  const now = Date.now();

  cleanup(now, windowMs);

  const recent = (requestBuckets.get(identifier) || []).filter(
    (timestamp) => now - timestamp < windowMs,
  );

  if (recent.length >= limit) {
    throw new GenerationError(
      "rate_limited",
      "You have started too many 3D generations. Wait a few minutes before trying again.",
      429,
      true,
    );
  }

  recent.push(now);
  requestBuckets.set(identifier, recent);
}
