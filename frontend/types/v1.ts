import type { BreedDetail, BreedSummary } from "@/types";

/* ── Errors ─────────────────────────────────────────────────────── */

export interface ApiErrorBodyV1 {
  success: false;
  error: {
    code: string;
    message: string;
  };
}

/* ── Prediction (v1) ────────────────────────────────────────────── */

export interface TopPredictionV1 {
  breed: string;
  confidence: number;
  rank: number;
}

export interface PredictV1Response {
  success: boolean;
  prediction: string;
  confidence: number;
  top3: TopPredictionV1[];
  latency_ms: number;
  timestamp: string;
  model: string;
  model_version: string;
  backend: string;
  device: string;
  request_id: string;
  recognized: boolean;
  message: string;
  breed_information: BreedDetail | null;
  image_size: [number, number] | null;
}

export interface UrlPredictRequest {
  url: string;
}

export interface Base64PredictRequest {
  image_base64: string;
}

/* ── Explainability (v1) ────────────────────────────────────────── */

export type ExplainMethod = "gradcam" | "gradcam++" | "hirescam";
export type ExplainColormap = "jet" | "inferno" | "viridis" | "magma";

export interface ExplainV1Response {
  success: boolean;
  prediction: string;
  confidence: number;
  top3: TopPredictionV1[];
  method: ExplainMethod;
  target_layer: string;
  original: string;
  heatmap: string;
  overlay: string;
  card: string;
  activation_stats: Record<string, unknown>;
  explanation: Record<string, unknown>;
  timings: { inference?: number; heatmap?: number; overlay?: number };
  peak_memory_mb: number | null;
  request_id: string;
  model: string;
  model_version: string;
  timestamp: string;
  breed_information: BreedDetail | null;
}

export interface ExplainRequestParams {
  method: ExplainMethod;
  opacity: number;
  colormap: ExplainColormap;
  target_class?: number;
}

/* ── Batch (v1) ─────────────────────────────────────────────────── */

export interface BatchItem {
  filename: string;
  prediction: string;
  confidence: number;
  top3: TopPredictionV1[];
  recognized: boolean;
  latency_ms: number;
  error?: string | null;
}

export interface BatchV1Response {
  success: boolean;
  total: number;
  recognized: number;
  unrecognized: number;
  errors: number;
  items: BatchItem[];
  batch_latency_ms: number;
  model: string;
  model_version: string;
  timestamp: string;
  request_id: string;
}

export type BatchFormat = "json" | "csv" | "zip";

/* ── Metadata (v1) ──────────────────────────────────────────────── */

export interface BreedListV1Response {
  count: number;
  breeds: BreedSummary[];
}

export interface ModelStateV1 {
  loaded: boolean;
  name: string;
  version: string;
  backend: string;
  device: string;
  num_breeds: number;
  checkpoint: string;
}

export interface ModelInfoV1Response {
  version: string;
  dataset: string;
  supported_breeds: string[];
  num_breeds: number;
  training_accuracy: number | null;
  validation_accuracy: number | null;
  feature_extraction: string;
  model_size_bytes: number | null;
  backend: string | null;
  device: string | null;
  loaded: boolean;
  state: ModelStateV1 | null;
}

export interface VersionV1Response {
  name: string;
  version: string;
  description: string;
  environment: string;
  api_version: string;
}

export interface CheckResultV1 {
  check: string;
  status: "pass" | "warn" | "fail";
  detail: string;
}

export interface ReadyV1Response {
  status: "ready" | "not_ready";
  model_loaded: boolean;
  database_connected: boolean;
  checks: CheckResultV1[];
}

export interface LiveV1Response {
  status: string;
  timestamp: string;
}

export interface ModelConfigV1 {
  name: string;
  version: string;
  backend: string;
  device: string;
  num_breeds: number;
  loaded: boolean;
}

export interface ConfigV1Response {
  app_name: string;
  app_version: string;
  environment: string;
  api_v1_prefix: string;
  max_upload_size_mb: number;
  max_batch_files: number;
  max_batch_size_mb: number;
  confidence_threshold: number;
  default_top_k: number;
  rate_limit_enabled: boolean;
  rate_limit_per_minute: number;
  model: ModelConfigV1 | null;
}
