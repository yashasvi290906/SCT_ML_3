import { apiClient } from "@/services/api/client";

export interface DatasetVersionInfo {
  version_number: string;
  timestamp: string | null;
  added_breeds: string[];
  added_images: number;
  total_breeds: number;
  total_images: number;
  message?: string;
  history: {
    version: string;
    timestamp: string | null;
    added_images: number;
    added_breeds: string[];
  }[];
}

export async function getDatasetVersion(): Promise<DatasetVersionInfo> {
  const { data } = await apiClient.get<DatasetVersionInfo>("/dataset/version");
  return data;
}
