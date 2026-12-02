import type { Route } from "./+types/api.projects.$id";
import { deleteGeneratedArtifacts } from "../server/project-cleanup.server";

const JSON_HEADERS = { "Cache-Control": "no-store" };

export async function action({ params, request }: Route.ActionArgs): Promise<Response> {
  if (request.method !== "DELETE") {
    return Response.json(
      { error: "Use DELETE to remove a project." },
      { status: 405, headers: JSON_HEADERS },
    );
  }

  const deleted = await deleteGeneratedArtifacts(params.id);

  return Response.json(
    { ok: true, deleted },
    { headers: JSON_HEADERS },
  );
}
