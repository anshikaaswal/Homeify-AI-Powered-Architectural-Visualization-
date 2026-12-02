export type GenerationErrorCode =
  | "not_configured"
  | "invalid_request"
  | "not_found"
  | "rate_limited"
  | "provider_auth"
  | "provider_credits"
  | "provider_rate_limit"
  | "provider_rejected"
  | "provider_unavailable"
  | "timeout"
  | "model_download"
  | "internal";

export class GenerationError extends Error {
  code: GenerationErrorCode;
  status: number;
  retryable: boolean;

  constructor(
    code: GenerationErrorCode,
    message: string,
    status = 500,
    retryable = false,
  ) {
    super(message);
    this.name = "GenerationError";
    this.code = code;
    this.status = status;
    this.retryable = retryable;
  }
}

export function toGenerationError(error: unknown): GenerationError {
  if (error instanceof GenerationError) return error;

  if (error instanceof Error && error.name === "TimeoutError") {
    return new GenerationError(
      "timeout",
      "The 3D generation took too long. Please try again.",
      504,
      true,
    );
  }

  if (error instanceof TypeError && /fetch/i.test(error.message)) {
    return new GenerationError(
      "provider_unavailable",
      "The 3D generation service could not be reached. Check your internet connection and try again.",
      502,
      true,
    );
  }

  return new GenerationError(
    "internal",
    "An unexpected error occurred while generating the 3D model.",
    500,
    true,
  );
}

export function generationErrorResponse(error: unknown): Response {
  const generationError = toGenerationError(error);

  if (generationError.code === "internal") {
    console.error("3D generation request failed:", error);
  }

  return Response.json(
    {
      error: generationError.message,
      code: generationError.code,
      retryable: generationError.retryable,
    },
    {
      status: generationError.status,
      headers: { "Cache-Control": "no-store" },
    },
  );
}
