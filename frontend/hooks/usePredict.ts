"use client";

import { useMutation } from "@tanstack/react-query";
import { analytics } from "@/lib/analytics";
import { errorCode } from "@/services/api/client";
import { predictV1, predictV1Base64, predictV1Url } from "@/services/endpoints/prediction-v1.service";
import type { PredictV1Response } from "@/types/v1";

export type PredictSource = "upload" | "base64" | "url";

/**
 * Predict a single image via any of the supported v1 inputs.
 * Returns the response and the source used, so callers can tag history.
 */
export function usePredict() {
  return useMutation({
    mutationFn: async ({
      source,
      payload,
      topK,
      signal,
    }: {
      source: PredictSource;
      payload: File | string;
      topK: number;
      signal?: AbortSignal;
    }): Promise<{ response: PredictV1Response; source: PredictSource }> => {
      let response: PredictV1Response;
      if (source === "url") {
        response = await predictV1Url(payload as string, topK, signal);
      } else if (source === "base64") {
        response = await predictV1Base64(payload as string, topK, signal);
      } else {
        response = await predictV1(payload as File, topK, signal);
      }
      return { response, source };
    },
    onSuccess: ({ response, source }) => {
      analytics.track("prediction_completed", {
        recognized: response.recognized,
        breed: response.prediction,
        confidence: response.confidence,
        source,
        latency_ms: response.latency_ms,
        model: response.model_version,
      });
    },
    onError: (error) => {
      analytics.track("prediction_failed", { code: errorCode(error) });
    },
  });
}
