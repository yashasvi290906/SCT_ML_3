import { apiClient } from "@/services/api/client";

export interface AdminContributionSummary {
  _id: string;
  contribution_type: string;
  breed_name: string;
  species: string;
  status: string;
  image_count: number;
  created_at: string | null;
}

export interface AdminContributionDetail {
  _id: string;
  contribution_type: string;
  breed_name: string;
  species: string;
  origin: string;
  description: string;
  notes: string;
  image_urls: string[];
  status: string;
  force: boolean;
  contributor_ip: string;
  reviewed_by: string | null;
  reviewed_at: string | null;
  created_at: string | null;
}

export interface AdminActionResponse {
  success: boolean;
  message: string;
}

export interface RetrainingDatasetStats {
  n_samples?: number;
  n_features?: number;
  n_breeds?: number;
  n_skipped?: number;
  breeds?: string[];
  elapsed_seconds?: number;
  error?: string;
}

export interface RetrainingModelSnapshot {
  version: string;
  accuracy: number | null;
  val_accuracy: number | null;
  dataset_version: string;
  kernel: string;
  classes: string[];
  created_at: string;
}

export interface RetrainingNewModel {
  version: string;
  kernel: string;
  accuracy: number | null;
  val_accuracy: number | null;
  metrics: Record<string, number>;
  cv_mean: number | null;
  cv_std: number | null;
  n_train: number;
  n_val: number;
  n_test: number;
  n_features: number;
  n_classes: number;
  classes: string[];
  training_time: number;
  model_path: string;
  model_size_bytes: number;
}

export interface RetrainingComparison {
  accuracy_delta: number;
  prev_version: string;
  new_version: string;
  prev_accuracy: number;
  new_accuracy: number;
  prev_val_accuracy: number | null;
  new_val_accuracy: number | null;
  prev_classes: number;
  new_classes: number;
}

export interface RetrainingReport {
  dataset: RetrainingDatasetStats;
  previous_model: RetrainingModelSnapshot | null;
  new_model: RetrainingNewModel | null;
  comparison: RetrainingComparison | null;
  training_time_seconds: number;
  model_version: string;
  model_id: string;
}

export interface RetrainingResponse {
  success: boolean;
  message: string;
  report: RetrainingReport | null;
}

export interface ModelVersionSummary {
  _id: string;
  version: string;
  description: string;
  kernel: string;
  accuracy: number | null;
  val_accuracy: number | null;
  dataset_version: string;
  model_size_bytes: number | null;
  classes: string[];
  is_active: boolean;
  created_at: string | null;
}

export interface ModelVersionListResponse {
  count: number;
  items: ModelVersionSummary[];
}

export interface DeployResponse {
  success: boolean;
  message: string;
  version: string;
}

const CONTRIB_ENDPOINT = "/admin/contributions";

export async function listContributions(
  status = "pending",
  page = 1,
  pageSize = 20,
): Promise<{ count: number; items: AdminContributionSummary[] }> {
  const { data } = await apiClient.get(CONTRIB_ENDPOINT, {
    params: { status, page, page_size: pageSize },
  });
  return data;
}

export async function getContribution(
  id: string,
): Promise<AdminContributionDetail> {
  const { data } = await apiClient.get(`${CONTRIB_ENDPOINT}/${id}`);
  return data;
}

export async function approveContribution(
  id: string,
  reviewer: string,
): Promise<AdminActionResponse> {
  const { data } = await apiClient.post(`${CONTRIB_ENDPOINT}/${id}/approve`, {
    reviewer,
    reason: "",
  });
  return data;
}

export async function rejectContribution(
  id: string,
  reviewer: string,
  reason: string,
): Promise<AdminActionResponse> {
  const { data } = await apiClient.post(`${CONTRIB_ENDPOINT}/${id}/reject`, {
    reviewer,
    reason,
  });
  return data;
}

export async function requestMoreInfo(
  id: string,
  reviewer: string,
  reason: string,
): Promise<AdminActionResponse> {
  const { data } = await apiClient.post(
    `${CONTRIB_ENDPOINT}/${id}/request-info`,
    { reviewer, reason },
  );
  return data;
}

// ── Retraining endpoints ─────────────────────────────────────────

export async function runRetrain(
  mode: "dry_run" | "full",
  notes = "",
): Promise<RetrainingResponse> {
  const { data } = await apiClient.post("/admin/retrain", { mode, notes });
  return data;
}

export async function listModels(): Promise<ModelVersionListResponse> {
  const { data } = await apiClient.get("/admin/models");
  return data;
}

export async function deployModel(
  modelId: string,
  reviewer: string,
): Promise<DeployResponse> {
  const { data } = await apiClient.post(`/admin/models/${modelId}/deploy`, {
    reviewer,
  });
  return data;
}
