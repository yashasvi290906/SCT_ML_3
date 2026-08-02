import { apiClient } from "@/services/api/client";
import type { ContributionApiResponse, ContributionFormData } from "@/types";

const ENDPOINT = "/contribute";

export async function submitContribution(
  data: ContributionFormData,
  onProgress?: (pct: number) => void,
): Promise<ContributionApiResponse> {
  const formData = new FormData();
  formData.append("contribution_type", data.contributionType);
  formData.append("breed_name", data.breedName);
  formData.append("species", data.species);
  if (data.origin) formData.append("origin", data.origin);
  if (data.description) formData.append("description", data.description);
  if (data.notes) formData.append("notes", data.notes);
  if (data.force) formData.append("force", "true");

  data.images.forEach((file) => formData.append("images", file));

  const { data: response } = await apiClient.post<ContributionApiResponse>(
    ENDPOINT,
    formData,
    {
      headers: { "Content-Type": "multipart/form-data" },
      onUploadProgress: (e) => {
        if (e.total && onProgress) {
          onProgress(Math.round((e.loaded / e.total) * 100));
        }
      },
    },
  );
  return response;
}
