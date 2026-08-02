import { apiClient } from "@/services/api/client";
import type { BreedComparisonResponse } from "@/types";

export async function compareBreeds(
  breeds: string[],
): Promise<BreedComparisonResponse> {
  const { data } = await apiClient.post<BreedComparisonResponse>("/compare", {
    breeds,
  });
  return data;
}
