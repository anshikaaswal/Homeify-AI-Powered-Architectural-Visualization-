import type { Route } from "./+types/api.generation.$jobId";
import { generationErrorResponse } from "../server/generation-error.server";
import { refreshGeneration } from "../server/generation.server";

export async function loader({ params }: Route.LoaderArgs): Promise<Response> {
  try {
    const job = await refreshGeneration(params.jobId);
    return Response.json(job, {
      headers: { "Cache-Control": "no-store" },
    });
  } catch (error) {
    return generationErrorResponse(error);
  }
}
