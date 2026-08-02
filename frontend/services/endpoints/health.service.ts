import { apiClient } from "@/services/api/client";

export interface RootResponse {
  message: string;
  version: string;
  environment: string;
}

export interface HealthResponse {
  status: string;
}

export async function getRoot(): Promise<RootResponse> {
  const { data } = await apiClient.get<RootResponse>("/");
  return data;
}

export async function getHealth(): Promise<HealthResponse> {
  const { data } = await apiClient.get<HealthResponse>("/health");
  return data;
}
