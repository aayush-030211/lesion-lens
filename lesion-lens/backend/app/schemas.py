"""
Pydantic schemas for Lesion Lens API.

Defines request/response models with validation.
"""

from typing import List, Optional, Literal, Dict, Any
from pydantic import BaseModel, Field, ConfigDict


# ──────────────────────────────────────────────────────────────────────────────
# Response models
# ──────────────────────────────────────────────────────────────────────────────

class Top3Prediction(BaseModel):
    code: str = Field(..., description="Class code (akiec, bcc, bkl, df, mel, nv, vasc)")
    name: str = Field(..., description="Clinical name")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Calibrated probability")


class RiskTier(BaseModel):
    tier: Literal["benign_appearing", "dermatologist_review", "inconclusive"]
    label: str
    review_probability: float = Field(..., ge=0.0, le=1.0)
    rationale: str


class UncertaintyInfo(BaseModel):
    tta_agreement: float = Field(..., ge=0.0, le=1.0, description="Agreement across TTA views")
    entropy_norm: float = Field(..., ge=0.0, le=1.0, description="Normalized entropy")
    ood_flag: bool = Field(..., description="Out-of-distribution flag")


class ExplanationInfo(BaseModel):
    method: Literal["gradcam", "gradcam++"]
    target_class: str
    layer: str
    heatmap_overlay_png_b64: str
    width: int
    height: int


class TimingInfo(BaseModel):
    preprocess: float
    inference: float
    explain: float
    total: float


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str


class PredictResponse(BaseModel):
    request_id: str
    model_version: str
    top3: List[Top3Prediction]
    risk: RiskTier
    uncertainty: UncertaintyInfo
    explanation: ExplanationInfo
    timing_ms: TimingInfo
    disclaimer: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "down"]
    model_loaded: bool
    model_version: str
    device: str
    uptime_seconds: float


class ModelInfoResponse(BaseModel):
    classes: List[str]
    class_names: Dict[str, str]
    version: str
    temperature: float
    thresholds: Dict[str, float]
    pretrained_tag: str
    image_size: int


# ──────────────────────────────────────────────────────────────────────────────
# Request validation (query parameters)
# ──────────────────────────────────────────────────────────────────────────────

class PredictQueryParams(BaseModel):
    explain: bool = True
    topk: int = Field(default=3, ge=1, le=7)


# ──────────────────────────────────────────────────────────────────────────────
# OpenAPI examples
# ──────────────────────────────────────────────────────────────────────────────

PREDICT_RESPONSE_EXAMPLE = {
    "request_id": "b3c1f0d2",
    "model_version": "effb0-ham10000-20240115-seed42-a1b2c3d",
    "top3": [
        {"code": "nv", "name": "Melanocytic nevi", "confidence": 0.81},
        {"code": "bkl", "name": "Benign keratosis-like lesions", "confidence": 0.10},
        {"code": "mel", "name": "Melanoma", "confidence": 0.04},
    ],
    "risk": {
        "tier": "benign_appearing",
        "label": "Benign-appearing pattern",
        "review_probability": 0.07,
        "rationale": "Combined probability of the review group is below the tuned threshold."
    },
    "uncertainty": {"tta_agreement": 1.0, "entropy_norm": 0.31, "ood_flag": False},
    "explanation": {
        "method": "gradcam",
        "target_class": "nv",
        "layer": "bn2",
        "heatmap_overlay_png_b64": "<RGBA PNG, same aspect as the original>",
        "width": 450,
        "height": 338
    },
    "timing_ms": {"preprocess": 12, "inference": 45, "explain": 78, "total": 135},
    "disclaimer": "Educational and research prototype. Not a medical device or diagnosis."
}

ERROR_RESPONSE_EXAMPLE = {
    "error": {
        "code": "file_too_large",
        "message": "File size exceeds 10 MB limit",
        "request_id": "b3c1f0d2"
    }
}