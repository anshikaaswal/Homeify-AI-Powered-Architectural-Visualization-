import type { Route } from "./+types/api.generate";
import {
  generationErrorResponse,
  GenerationError,
} from "../server/generation-error.server";
import {
  isGenerationConfigured,
  startGeneration,
} from "../server/generation.server";
import {
  assertGenerationRateLimit,
  getClientIdentifier,
} from "../server/rate-limit.server";

const JSON_HEADERS = { "Cache-Control": "no-store" };

export function loader(): Response {
  return Response.json(isGenerationConfigured(), { headers: JSON_HEADERS });
}

export async function action({ request }: Route.ActionArgs): Promise<Response> {
  if (request.method !== "POST") {
    return Response.json(
      {
        error: "Use POST to start a 3D generation.",
        code: "invalid_request",
      },
      { status: 405, headers: JSON_HEADERS },
    );
  }

  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return generationErrorResponse(
      new GenerationError(
        "invalid_request",
        "The generation request body was not valid JSON.",
        400,
      ),
    );
  }

  if (!body || typeof body !== "object") {
    return generationErrorResponse(
      new GenerationError(
        "invalid_request",
        "The generation request body was empty.",
        400,
      ),
    );
  }

  try {
    assertGenerationRateLimit(getClientIdentifier(request));
    const input = body as Record<string, unknown>;
    const job = await startGeneration({
      prompt: input.prompt,
      sourceImage: input.sourceImage,
      projectId: input.projectId,
      scaleOptions: input.scaleOptions,
      corrections: input.corrections,
    });

    return Response.json(job, {
      status: 202,
      headers: JSON_HEADERS,
    });
  } catch (error) {
    return generationErrorResponse(error);
  }
}
