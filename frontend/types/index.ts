export interface BreedDetail {
  name: string;
  species: string;
  origin: string;
  country: string;
  lifespan: string;
  weight: string;
  height: string;
  coat_type: string;
  temperament: string;
  energy_level: string;
  trainability: string;
  exercise_needs: string;
  grooming_needs: string;
  health_issues: string;
  diet: string;
  climate_suitability: string;
  apartment_friendly: boolean;
  good_with_children: boolean;
  good_with_other_pets: boolean;
  interesting_facts: string;
  similar_breeds: string[];
}

export interface BreedSummary {
  name: string;
  species: string;
  origin: string;
}

export interface BreedListResponse {
  count: number;
  breeds: BreedSummary[];
}

export interface TopPrediction {
  breed: string;
  confidence: number;
}

export interface PredictionData {
  breed?: string | null;
  confidence?: number | null;
  top_predictions: TopPrediction[];
  processing_time_ms: number;
}

export interface PredictResponse {
  success: boolean;
  recognized: boolean;
  message: string;
  prediction?: PredictionData | null;
  breed_information?: BreedDetail | null;
  can_contribute: boolean;
  error?: string | null;
}

export interface BreedComparisonItem {
  breed: string;
  details: BreedDetail;
}

export interface BreedComparisonResponse {
  breeds: BreedComparisonItem[];
  shared_traits: string[];
}

export interface ContributionFormData {
  contributionType: "existing_breed" | "new_breed";
  breedName: string;
  species: "cat" | "dog";
  origin?: string;
  description?: string;
  notes?: string;
  force?: boolean;
  images: File[];
}

export interface DuplicateCandidate {
  breed_name: string;
  species: string;
  name_score: number;
  species_score: number;
  image_score: number;
  total_score: number;
}

export interface ContributionApiResponse {
  success: boolean;
  message: string;
  contribution_id?: string | null;
  possible_duplicates?: DuplicateCandidate[];
}

export interface ModelInfo {
  version: string;
  training_date: string;
  dataset: string;
  supported_breeds: string[];
  num_breeds: number;
  training_accuracy: number;
  validation_accuracy: number;
  kernel: string;
  feature_extraction: {
    method: string;
    orientations: number;
    pixels_per_cell: number[];
    cells_per_block: number[];
  };
  model_size_bytes: number;
}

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
