"""
Main API module for Lesion Lens.

Implements /predict, /health, /model-info endpoints with full validation.
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import JSONResponse

from app.config import settings
from app.constants import CLASSES, CLASS_NAMES, DISCLAIMER, DEFAULT_CAM_LAYER, ErrorCode
from app.model import load_checkpoint, get_device, validate_checkpoint_for_inference, get_target_layer
from app.preprocess import preprocess_for_inference, tta_views, tta_logits_mean, compute_case_seed
from app.gradcam import generate_gradcam, cam_to_png_base64
from app.risk import classify_risk, compute_entropy, get_top3
from app.schemas import (
    PredictResponse, HealthResponse, ModelInfoResponse,
    PredictQueryParams, ErrorDetail, Top3Prediction, RiskTier, UncertaintyInfo, ExplanationInfo, TimingInfo
)
from app.security import limiter, ConcurrencyLimiter

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Global state
# ──────────────────────────────────────────────────────────────────────────────

_model: Optional[torch.nn.Module] = None
_checkpoint: Optional[dict] = None
_device: Optional[torch.device] = None
_start_time = time.time()
_model_load_error: Optional[str] = None


async def load_model() -> None:
    """Load model from checkpoint path."""
    global _model, _checkpoint, _device, _model_load_error
    
    try:
        checkpoint_path = Path(settings.model_path_resolved)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        _model, _checkpoint = load_checkpoint(checkpoint_path)
        validate_checkpoint_for_inference(_checkpoint)
        
        _device = get_device(str(settings.device))
        _model = _model.to(_device)
        _model.eval()
        
        logger.info(f"Model loaded from {checkpoint_path} on {_device}")
        _model_load_error = None
        
    except Exception as e:
        _model_load_error = str(e)
        logger.error(f"Model loading failed: {e}")
        raise


def get_model() -> torch.nn.Module:
    """Get loaded model, raise if not available."""
    if _model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=ErrorDetail(
                code=ErrorCode.MODEL_UNAVAILABLE,
                message="Model not loaded" + (f": {_model_load_error}" if _model_load_error else ""),
                request_id="",
            ).model_dump(),
        )
    return _model


def get_checkpoint() -> dict:
    """Get checkpoint data, raise if not available."""
    if _checkpoint is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=ErrorDetail(
                code=ErrorCode.MODEL_UNAVAILABLE,
                message="Model not loaded",
                request_id="",
            ).model_dump(),
        )
    return _checkpoint


def get_device() -> torch.device:
    """Get device, raise if not available."""
    if _device is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=ErrorDetail(
                code=ErrorCode.MODEL_UNAVAILABLE,
                message="Model not loaded",
                request_id="",
            ).model_dump(),
        )
    return _device


# ──────────────────────────────────────────────────────────────────────────────
# Model version string
# ──────────────────────────────────────────────────────────────────────────────

def model_version_string() -> str:
    """Generate model version string from checkpoint."""
    ckpt = get_checkpoint()
    git_hash = ckpt.get("git_hash", "unknown")[:7]
    seed = ckpt.get("seed", 0)
    date = ckpt.get("created_at", "")[:10].replace("-", "")
    pretrained = ckpt.get("pretrained_tag", "unknown")
    return f"effb0-ham10000-{date}-seed{seed}-{git_hash}"


# ──────────────────────────────────────────────────────────────────────────────
# API Endpoints
# ──────────────────────────────────────────────────────────────────────────────

app = create_app()  # from security.py

# Concurrency limiter for inference
concurrency_limiter = ConcurrencyLimiter(settings.max_concurrency)


@app.get("/health", response_model=HealthResponse)
@limiter.limit("60/minute")
async def health(request: Request) -> HealthResponse:
    """Health check endpoint."""
    model_loaded = _model is not None
    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_version=model_version_string() if model_loaded else "not loaded",
        device=str(get_device()) if model_loaded else "unknown",
        uptime_seconds=time.time() - _start_time,
    )


@app.get("/model-info", response_model=ModelInfoResponse)
@limiter.limit("30/minute")
async def model_info(request: Request) -> ModelInfoResponse:
    """Model information endpoint."""
    ckpt = get_checkpoint()
    return ModelInfoResponse(
        classes=CLASSES,
        class_names=CLASS_NAMES,
        version=model_version_string(),
        temperature=ckpt.get("temperature", 1.0),
        thresholds=ckpt.get("thresholds", {}),
        pretrained_tag=ckpt.get("pretrained_tag", "unknown"),
        image_size=ckpt.get("image_size", 224),
    )


@app.post("/predict", response_model=PredictResponse)
@limiter.limit(settings.rate_limit)
async def predict(
    request: Request,
    file: UploadFile = File(..., description="Dermoscopic image (JPEG, PNG, WebP)"),
    explain: bool = Query(True, description="Generate Grad-CAM explanation"),
    topk: int = Query(3, ge=1, le=7, description="Number of top predictions to return"),
) -> PredictResponse:
    """
    Predict skin lesion class from dermoscopic image.
    
    Returns top-k predictions, risk tier, uncertainty metrics, and optional Grad-CAM overlay.
    """
    request_id = request.state.request_id
    start_total = time.perf_counter()
    
    # Read file
    file_bytes = await file.read()
    
    # Validate upload
    from app.security import validate_upload
    await validate_upload(file_bytes, file.content_type)
    
    # Preprocess
    start_preprocess = time.perf_counter()
    input_tensor, metadata = preprocess_for_inference(file_bytes)
    preprocess_ms = (time.perf_counter() - start_preprocess) * 1000
    
    # Move to device
    input_tensor = input_tensor.to(get_device())
    
    # Inference with TTA
    start_inference = time.perf_counter()
    model = get_model()
    
    async with concurrency_limiter:
        with torch.inference_mode():
            views = tta_views(input_tensor)  # [1, 8, 3, 224, 224]
            views = views.view(-1, *views.shape[2:])  # [8, 3, 224, 224]
            view_logits = model(views)  # [8, num_classes]
            view_logits = view_logits.view(1, 8, -1)  # [1, 8, num_classes]
            logits = tta_logits_mean(view_logits)  # [1, num_classes]
            
            # Apply temperature scaling
            temperature = get_checkpoint().get("temperature", 1.0)
            logits = logits / temperature
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()
    
    inference_ms = (time.perf_counter() - start_inference) * 1000
    
    # Compute uncertainty metrics
    entropy = compute_entropy(probs)
    entropy_norm = entropy / np.log(len(CLASSES))  # Normalize to [0, 1]
    
    # TTA agreement: mean pairwise cosine similarity of per-view predictions
    with torch.inference_mode():
        view_probs = F.softmax(view_logits[0], dim=1).cpu().numpy()  # [8, num_classes]
    tta_agreement = float(np.mean([
        np.dot(view_probs[i], view_probs[j]) / (np.linalg.norm(view_probs[i]) * np.linalg.norm(view_probs[j]))
        for i in range(8) for j in range(i+1, 8)
    ]))
    
    # OOD flag
    thresholds = get_checkpoint().get("thresholds", {})
    ood_ceiling = thresholds.get("ood_ceiling", 2.0)
    ood_flag = entropy > ood_ceiling
    
    # Risk classification
    risk_result = classify_risk(probs, entropy, thresholds)
    
    # Top-k predictions
    top3 = get_top3(probs)[:topk]
    
    # Grad-CAM explanation
    start_explain = time.perf_counter()
    if explain:
        cam_layer = get_checkpoint().get("config", {}).get("cam_layer", DEFAULT_CAM_LAYER)
        cam_result = generate_gradcam(
            model, file_bytes,
            target_class=CLASSES.index(top3[0]["code"]),
            layer_name=cam_layer,
            overlay_max_side=settings.overlay_max_side,
        )
        heatmap_b64 = cam_to_png_base64(cam_result.overlay_rgba)
        explanation = ExplanationInfo(
            method="gradcam",
            target_class=top3[0]["code"],
            layer=cam_layer,
            heatmap_overlay_png_b64=heatmap_b64,
            width=cam_result.overlay_rgba.shape[1],
            height=cam_result.overlay_rgba.shape[0],
        )
    else:
        explanation = ExplanationInfo(
            method="gradcam",
            target_class=top3[0]["code"],
            layer=DEFAULT_CAM_LAYER,
            heatmap_overlay_png_b64="",
            width=0,
            height=0,
        )
    explain_ms = (time.perf_counter() - start_explain) * 1000
    
    total_ms = (time.perf_counter() - start_total) * 1000
    
    return PredictResponse(
        request_id=request_id,
        model_version=model_version_string(),
        top3=top3,
        risk=RiskTier(
            tier=risk_result.tier.value,
            label=risk_result.label,
            review_probability=risk_result.review_probability,
            rationale=risk_result.rationale,
        ),
        uncertainty=UncertaintyInfo(
            tta_agreement=tta_agreement,
            entropy_norm=float(entropy_norm),
            ood_flag=ood_flag,
        ),
        explanation=explanation,
        timing_ms=TimingInfo(
            preprocess=round(preprocess_ms, 1),
            inference=round(inference_ms, 1),
            explain=round(explain_ms, 1),
            total=round(total_ms, 1),
        ),
        disclaimer=DISCLAIMER,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Contract test endpoint (for frontend fixtures)
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/_contract")
async def contract_test(request: Request) -> JSONResponse:
    """
    Generate a contract test response using a synthetic image.
    Used by frontend to create fixtures.
    """
    # Create a simple synthetic image
    import numpy as np
    from PIL import Image
    import io
    
    # Generate a noise image that looks somewhat like dermoscopy
    np.random.seed(42)
    img_array = np.random.randint(50, 200, (300, 400, 3), dtype=np.uint8)
    # Add some structure
    for i in range(5):
        center = (np.random.randint(50, 350), np.random.randint(50, 250))
        radius = np.random.randint(20, 60)
        color = np.random.randint(0, 100, 3)
        cv2.circle(img_array, center, radius, color.tolist(), -1)
    
    img = Image.fromarray(img_array)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG")
    file_bytes = buffer.getvalue()
    
    # Run prediction
    input_tensor, _ = preprocess_for_inference(file_bytes)
    input_tensor = input_tensor.to(get_device())
    
    model = get_model()
    with torch.inference_mode():
        views = tta_views(input_tensor)
        views = views.view(-1, *views.shape[2:])
        view_logits = model(views)
        view_logits = view_logits.view(1, 8, -1)
        logits = tta_logits_mean(view_logits)
        temperature = get_checkpoint().get("temperature", 1.0)
        logits = logits / temperature
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()
    
    # Build response
    entropy = compute_entropy(probs)
    thresholds = get_checkpoint().get("thresholds", {})
    risk_result = classify_risk(probs, entropy, thresholds)
    top3 = get_top3(probs)
    
    # Generate CAM
    cam_result = generate_gradcam(model, file_bytes, target_class=CLASSES.index(top3[0]["code"]))
    heatmap_b64 = cam_to_png_base64(cam_result.overlay_rgba)
    
    response = PredictResponse(
        request_id="contract-test",
        model_version=model_version_string(),
        top3=top3,
        risk=RiskTier(
            tier=risk_result.tier.value,
            label=risk_result.label,
            review_probability=risk_result.review_probability,
            rationale=risk_result.rationale,
        ),
        uncertainty=UncertaintyInfo(
            tta_agreement=1.0,
            entropy_norm=float(entropy / np.log(len(CLASSES))),
            ood_flag=False,
        ),
        explanation=ExplanationInfo(
            method="gradcam",
            target_class=top3[0]["code"],
            layer=DEFAULT_CAM_LAYER,
            heatmap_overlay_png_b64=heatmap_b64,
            width=cam_result.overlay_rgba.shape[1],
            height=cam_result.overlay_rgba.shape[0],
        ),
        timing_ms=TimingInfo(preprocess=0, inference=0, explain=0, total=0),
        disclaimer=DISCLAIMER,
    )
    
    return JSONResponse(content=response.model_dump())


# ──────────────────────────────────────────────────────────────────────────────
# CLI command for contract generation
# ──────────────────────────────────────────────────────────────────────────────

def main():
    import argparse
    import json
    
    parser = argparse.ArgumentParser(description="API utilities")
    parser.add_argument("command", choices=["contract"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    if args.command == "contract":
        # Load model
        global _model, _checkpoint, _device
        _model, _checkpoint = load_checkpoint(args.checkpoint)
        validate_checkpoint_for_inference(_checkpoint)
        _device = get_device()
        _model = _model.to(_device)
        _model.eval()
        
        # Generate contract response (same as endpoint above)
        import numpy as np
        from PIL import Image
        import io
        import cv2
        
        np.random.seed(42)
        img_array = np.random.randint(50, 200, (300, 400, 3), dtype=np.uint8)
        for i in range(5):
            center = (np.random.randint(50, 350), np.random.randint(50, 250))
            radius = np.random.randint(20, 60)
            color = np.random.randint(0, 100, 3)
            cv2.circle(img_array, center, radius, color.tolist(), -1)
        
        img = Image.fromarray(img_array)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG")
        file_bytes = buffer.getvalue()
        
        input_tensor, _ = preprocess_for_inference(file_bytes)
        input_tensor = input_tensor.to(_device)
        
        with torch.inference_mode():
            views = tta_views(input_tensor)
            views = views.view(-1, *views.shape[2:])
            view_logits = _model(views)
            view_logits = view_logits.view(1, 8, -1)
            logits = tta_logits_mean(view_logits)
            temperature = _checkpoint.get("temperature", 1.0)
            logits = logits / temperature
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()
        
        entropy = compute_entropy(probs)
        thresholds = _checkpoint.get("thresholds", {})
        risk_result = classify_risk(probs, entropy, thresholds)
        top3 = get_top3(probs)
        
        cam_result = generate_gradcam(_model, file_bytes, target_class=CLASSES.index(top3[0]["code"]))
        heatmap_b64 = cam_to_png_base64(cam_result.overlay_rgba)
        
        response = PredictResponse(
            request_id="contract-test",
            model_version=model_version_string(),
            top3=top3,
            risk=RiskTier(
                tier=risk_result.tier.value,
                label=risk_result.label,
                review_probability=risk_result.review_probability,
                rationale=risk_result.rationale,
            ),
            uncertainty=UncertaintyInfo(
                tta_agreement=1.0,
                entropy_norm=float(entropy / np.log(len(CLASSES))),
                ood_flag=False,
            ),
            explanation=ExplanationInfo(
                method="gradcam",
                target_class=top3[0]["code"],
                layer=DEFAULT_CAM_LAYER,
                heatmap_overlay_png_b64=heatmap_b64,
                width=cam_result.overlay_rgba.shape[1],
                height=cam_result.overlay_rgba.shape[0],
            ),
            timing_ms=TimingInfo(preprocess=0, inference=0, explain=0, total=0),
            disclaimer=DISCLAIMER,
        )
        
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(response.model_dump(), f, indent=2)
        logger.info(f"Contract response written to {args.out}")


if __name__ == "__main__":
    main()