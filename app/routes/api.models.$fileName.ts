import type { Route } from "./+types/api.models.$fileName";
import { readModelFile } from "../server/model-cache.server";

export async function loader({ params }: Route.LoaderArgs): Promise<Response> {
  const file = await readModelFile(params.fileName);

  if (!file) {
    return Response.json(
      { error: "The requested 3D model file was not found." },
      { status: 404, headers: { "Cache-Control": "no-store" } },
    );
  }

  return new Response(new Uint8Array(file.buffer), {
    status: 200,
    headers: {
      "Content-Type": file.contentType,
      "Content-Length": String(file.buffer.byteLength),
      "Last-Modified": file.lastModified,
      "Cache-Control": "public, max-age=86400, immutable",
    },
  });
}
