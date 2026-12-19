// Type definitions for Lesion Lens frontend

export type RiskTier = 'benign_appearing' | 'dermatologist_review' | 'inconclusive';

export interface Top3Prediction {
  code: string;
  name: string;
  confidence: number;
}

export interface RiskInfo {
  tier: RiskTier;
  label: string;
  review_probability: number;
  rationale: string;
}

export interface UncertaintyInfo {
  tta_agreement: number;
  entropy_norm: number;
  ood_flag: boolean;
}

export interface ExplanationInfo {
  method: 'gradcam' | 'gradcam++';
  target_class: string;
  layer: string;
  heatmap_overlay_png_b64: string;
  width: number;
  height: number;
}

export interface TimingInfo {
  preprocess: number;
  inference: number;
  explain: number;
  total: number;
}

export interface PredictResponse {
  request_id: string;
  model_version: string;
  top3: Top3Prediction[];
  risk: RiskInfo;
  uncertainty: UncertaintyInfo;
  explanation: ExplanationInfo;
  timing_ms: TimingInfo;
  disclaimer: string;
}

export interface HealthResponse {
  status: 'ok' | 'degraded' | 'down';
  model_loaded: boolean;
  model_version: string;
  device: string;
  uptime_seconds: number;
}

export interface ModelInfoResponse {
  classes: string[];
  class_names: Record<string, string>;
  version: string;
  temperature: number;
  thresholds: Record<string, number>;
  pretrained_tag: string;
  image_size: number;
}

export type AppState = 'idle' | 'ready' | 'scanning' | 'results' | 'error';

export interface AppError {
  code: string;
  message: string;
  request_id: string;
}

// API configuration
export const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';
export const MAX_UPLOAD_MB = Number(import.meta.env.VITE_MAX_UPLOAD_MB) || 10;
export const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;