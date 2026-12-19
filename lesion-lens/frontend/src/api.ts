// API client for Lesion Lens

import type { PredictResponse, HealthResponse, ModelInfoResponse, AppError } from './types';

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';
const MAX_UPLOAD_BYTES = (Number(import.meta.env.VITE_MAX_UPLOAD_MB) || 10) * 1024 * 1024;

class ApiError extends Error {
  constructor(
    public code: string,
    public message: string,
    public requestId: string,
    public status: number
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

async function handleResponse<T>(response: Response): Promise<T> {
  const data = await response.json().catch(() => ({}));
  
  if (!response.ok) {
    const error = data.error || data;
    throw new ApiError(
      error.code || 'internal_error',
      error.message || `HTTP ${response.status}`,
      error.request_id || 'unknown',
      response.status
    );
  }
  
  return data as T;
}

export async function checkHealth(): Promise<HealthResponse> {
  const response = await fetch(`${API_URL}/health`, {
    method: 'GET',
    headers: { 'Accept': 'application/json' },
  });
  return handleResponse<HealthResponse>(response);
}

export async function getModelInfo(): Promise<ModelInfoResponse> {
  const response = await fetch(`${API_URL}/model-info`, {
    method: 'GET',
    headers: { 'Accept': 'application/json' },
  });
  return handleResponse<ModelInfoResponse>(response);
}

export interface PredictOptions {
  explain?: boolean;
  topk?: number;
}

export async function predict(
  file: File,
  options: PredictOptions = {}
): Promise<PredictResponse> {
  // Client-side validation
  if (file.size > MAX_UPLOAD_BYTES) {
    throw new ApiError(
      'file_too_large',
      `File size exceeds ${MAX_UPLOAD_BYTES / 1024 / 1024} MB limit`,
      '',
      413
    );
  }

  const validTypes = ['image/jpeg', 'image/png', 'image/webp'];
  if (!validTypes.includes(file.type)) {
    throw new ApiError(
      'unsupported_media_type',
      'Unsupported file type. Please upload JPEG, PNG, or WebP.',
      '',
      415
    );
  }

  const formData = new FormData();
  formData.append('file', file);

  const params = new URLSearchParams();
  if (options.explain !== undefined) params.set('explain', String(options.explain));
  if (options.topk !== undefined) params.set('topk', String(options.topk));

  const requestId = crypto.randomUUID().slice(0, 8);
  
  const response = await fetch(`${API_URL}/predict?${params}`, {
    method: 'POST',
    headers: {
      'Accept': 'application/json',
      'X-Request-ID': requestId,
    },
    body: formData,
  });

  return handleResponse<PredictResponse>(response);
}

// Contract test for development
export async function getContractResponse(): Promise<PredictResponse> {
  const response = await fetch(`${API_URL}/_contract`, {
    method: 'POST',
    headers: { 'Accept': 'application/json' },
  });
  return handleResponse<PredictResponse>(response);
}