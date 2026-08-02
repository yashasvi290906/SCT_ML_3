import { apiClient } from "@/services/api/client";
import type { BreedDetail, BreedListResponse } from "@/types";

export async function listBreeds(): Promise<BreedListResponse> {
  const { data } = await apiClient.get<BreedListResponse>("/breeds");
  return data;
}

export async function getBreedByName(name: string): Promise<BreedDetail> {
  const { data } = await apiClient.get<BreedDetail>(`/breed/${encodeURIComponent(name)}`);
  return data;
}

export async function searchBreeds(
  query: string = "",
  limit: number = 20,
): Promise<BreedDetail[]> {
  const { data } = await apiClient.post<BreedDetail[]>("/breeds/search", null, {
    params: { query, limit },
  });
  return data;
}
