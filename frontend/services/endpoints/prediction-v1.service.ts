import { apiClient } from "@/services/api/client";
import { ensureDataUrl } from "@/lib/image";
import type {
  Base64PredictRequest,
  BatchFormat,
  BatchV1Response,
  ExplainMethod,
  ExplainV1Response,
  PredictV1Response,
  UrlPredictRequest,
} from "@/types/v1";

/** POST /api/v1/predict — multipart image upload. */
export async function predictV1(
  file: File,
  topK = 3,
  signal?: AbortSignal,
  onUploadProgress?: (percent: number) => void,
): Promise<PredictV1Response> {
  const form = new FormData();
  form.append("file", file);
  form.append("top_k", String(topK));
  const { data } = await apiClient.post<PredictV1Response>("/api/v1/predict", form, {
    headers: { "Content-Type": "multipart/form-data" },
    signal,
    onUploadProgress: (e) => {
      if (onUploadProgress && e.total) {
        onUploadProgress(Math.round((e.loaded / e.total) * 100));
      }
    },
  });
  return data;
}

/** POST /api/v1/predict/base64 — JSON body with an image data URL. */
export async function predictV1Base64(
  dataUrl: string,
  topK = 3,
  signal?: AbortSignal,
): Promise<PredictV1Response> {
  const payload: Base64PredictRequest = { image_base64: dataUrl.split(",")[1] ?? dataUrl };
  const { data } = await apiClient.post<PredictV1Response>(
    "/api/v1/predict/base64",
    payload,
    { params: { top_k: topK }, signal },
  );
  return data;
}

/** POST /api/v1/predict/url — fetch a remote image server-side. */
export async function predictV1Url(
  url: string,
  topK = 3,
  signal?: AbortSignal,
): Promise<PredictV1Response> {
  const payload: UrlPredictRequest = { url };
  const { data } = await apiClient.post<PredictV1Response>(
    "/api/v1/predict/url",
    payload,
    { params: { top_k: topK }, signal },
  );
  return data;
}

export interface ExplainV1Params {
  method?: ExplainMethod;
  opacity?: number;
  colormap?: "jet" | "inferno" | "viridis" | "magma";
  targetClass?: number;
}

/** POST /api/v1/predict/explain — image + Grad-CAM family parameters. */
export async function explainV1(
  file: File,
  params: ExplainV1Params = {},
  signal?: AbortSignal,
): Promise<ExplainV1Response> {
  const form = new FormData();
  form.append("file", file);
  if (params.method) form.append("method", params.method);
  if (params.opacity !== undefined) form.append("opacity", String(params.opacity));
  if (params.colormap) form.append("colormap", params.colormap);
  if (params.targetClass !== undefined) form.append("target_class", String(params.targetClass));
  const { data } = await apiClient.post<ExplainV1Response>("/api/v1/predict/explain", form, {
    headers: { "Content-Type": "multipart/form-data" },
    signal,
  });
  return data;
}

/** POST /api/v1/predict/batch — multiple files as multipart or a ZIP. */
export async function predictV1Batch(
  files: File[],
  format: BatchFormat = "json",
  topK = 3,
  signal?: AbortSignal,
): Promise<BatchV1Response | Blob> {
  const form = new FormData();
  for (const file of files) form.append("files", file);
  const { data } = await apiClient.post(`/api/v1/predict/batch`, form, {
    headers: { "Content-Type": "multipart/form-data" },
    params: { format, top_k: topK },
    signal,
    responseType: format === "json" ? "json" : "blob",
  });
  if (format === "json") return data as BatchV1Response;
  return data as Blob;
}

/** Normalise base64 images returned by the explain endpoint. */
export function normalizeExplainImages(res: ExplainV1Response): {
  original: string;
  heatmap: string;
  overlay: string;
  card: string;
} {
  return {
    original: ensureDataUrl(res.original, "image/png"),
    heatmap: ensureDataUrl(res.heatmap, "image/png"),
    overlay: ensureDataUrl(res.overlay, "image/png"),
    card: ensureDataUrl(res.card, "image/png"),
  };
}
