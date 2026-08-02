import { apiClient } from "@/services/api/client";
import type { PredictResponse } from "@/types";

export async function predictBreed(image: File): Promise<PredictResponse> {
  const form = new FormData();
  form.append("file", image);
  const { data } = await apiClient.post<PredictResponse>("/predict", form, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return data;
}
