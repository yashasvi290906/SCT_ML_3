import { apiClient } from "@/services/api/client";
import type {
  BreedListV1Response,
  ConfigV1Response,
  LiveV1Response,
  ModelInfoV1Response,
  ReadyV1Response,
  VersionV1Response,
} from "@/types/v1";
import type { BreedDetail } from "@/types";

/** GET /api/v1/breeds — all supported breeds. */
export async function listBreedsV1(): Promise<BreedListV1Response> {
  const { data } = await apiClient.get<BreedListV1Response>("/api/v1/breeds");
  return data;
}

/** GET /api/v1/breeds/{name} — full breed profile. */
export async function getBreedV1(name: string): Promise<BreedDetail> {
  const { data } = await apiClient.get<BreedDetail>(`/api/v1/breeds/${encodeURIComponent(name)}`);
  return data;
}

/** GET /api/v1/model-info — model metadata + live state. */
export async function getModelInfoV1(): Promise<ModelInfoV1Response> {
  const { data } = await apiClient.get<ModelInfoV1Response>("/api/v1/model-info");
  return data;
}

/** GET /api/v1/version — app + API version. */
export async function getVersionV1(): Promise<VersionV1Response> {
  const { data } = await apiClient.get<VersionV1Response>("/api/v1/version");
  return data;
}

/** GET /api/v1/config — runtime configuration snapshot. */
export async function getConfigV1(): Promise<ConfigV1Response> {
  const { data } = await apiClient.get<ConfigV1Response>("/api/v1/config");
  return data;
}

/** GET /api/v1/live — liveness probe. */
export async function getLiveV1(): Promise<LiveV1Response> {
  const { data } = await apiClient.get<LiveV1Response>("/api/v1/live");
  return data;
}

/** GET /api/v1/ready — readiness probe (503 until the model is loaded). */
export async function getReadyV1(): Promise<ReadyV1Response> {
  const { data } = await apiClient.get<ReadyV1Response>("/api/v1/ready");
  return data;
}

/** GET /api/v1/metrics — Prometheus text exposition (for the status page). */
export async function getMetricsV1(): Promise<string> {
  const { data } = await apiClient.get<string>("/api/v1/metrics", { responseType: "text" });
  return data;
}
