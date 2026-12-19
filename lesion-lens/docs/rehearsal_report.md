# Dress Rehearsal Report

Walk-through of all scenarios on paper with stubbed data.  
Each scenario specifies: expected API JSON/error, UI state transitions, failure mode, and spec changes.

---

## Scenario 1: Typical Benign-Appearing Dermoscopic Image

**Input**: Clear dermoscopic photo of a melanocytic nevus (nv), ~300KB JPEG.

**Expected API Response**:
```json
{
  "request_id": "a1b2c3d4",
  "model_version": "effb0-ham10000-20240115-seed42-a1b2c3d",
  "top3": [
    {"code": "nv", "name": "Melanocytic nevi", "confidence": 0.82},
    {"code": "bkl", "name": "Benign keratosis-like lesions", "confidence": 0.10},
    {"code": "mel", "name": "Melanoma", "confidence": 0.03}
  ],
  "risk": {
    "tier": "benign_appearing",
    "label": "Benign-appearing pattern",
    "review_probability": 0.06,
    "rationale": "Combined probability of the review group is below the tuned threshold."
  },
  "uncertainty": {"tta_agreement": 0.98, "entropy_norm": 0.28, "ood_flag": false},
  "explanation": {
    "method": "gradcam",
    "target_class": "nv",
    "layer": "bn2",
    "heatmap_overlay_png_b64": "<base64>",
    "width": 400, "height": 300
  },
  "timing_ms": {"preprocess": 8, "inference": 42, "explain": 71, "total": 121},
  "disclaimer": "..."
}
```

**UI Transitions**: `idle` → `ready` (file selected) → `scanning` (analyze clicked) → `results` (response received)

**Failure Modes**:
- Model not loaded → 503, UI shows error state with retry
- Grad-CAM fails → explanation.heatmap_overlay_png_b64 = "", UI shows original only

**Spec Changes**: None

---

## Scenario 2: Melanoma-Like Image (Review Group Dominates)

**Input**: Dermoscopic image with asymmetric, multi-color pattern suggestive of melanoma.

**Expected API Response**:
```json
{
  "top3": [
    {"code": "mel", "name": "Melanoma", "confidence": 0.68},
    {"code": "bcc", "name": "Basal cell carcinoma", "confidence": 0.18},
    {"code": "akiec", "name": "Actinic keratoses...", "confidence": 0.07}
  ],
  "risk": {
    "tier": "dermatologist_review",
    "label": "Requires dermatologist review",
    "review_probability": 0.93,
    "rationale": "Combined probability of the review group (93%) exceeds threshold (e.g., 0.45)."
  },
  "uncertainty": {"tta_agreement": 0.94, "entropy_norm": 0.52, "ood_flag": false}
}
```

**UI Transitions**: Same as Scenario 1, but ResultsPanel shows amber risk badge.

**Failure Modes**:
- Threshold not calibrated → review_probability may not reach threshold
- **Spec Update**: Threshold tuning must guarantee review-group sensitivity ≥ 0.95 on val

---

## Scenario 3: Non-Skin / Blurry / Phone Photo (OOD)

**Input**: Photo of a cat, or blurry phone photo of skin, or screenshot.

**Expected API Response**:
```json
{
  "top3": [
    {"code": "nv", "name": "Melanocytic nevi", "confidence": 0.31},
    {"code": "bkl", "name": "Benign keratosis-like lesions", "confidence": 0.28},
    {"code": "mel", "name": "Melanoma", "confidence": 0.19}
  ],
  "risk": {
    "tier": "inconclusive",
    "label": "Inconclusive — retake recommended",
    "review_probability": 0.22,
    "rationale": "Out-of-distribution input detected (high entropy)."
  },
  "uncertainty": {"tta_agreement": 0.61, "entropy_norm": 0.89, "ood_flag": true}
}
```

**UI Transitions**: Same flow, ResultsPanel shows gray "Inconclusive" badge with retake guidance.

**Failure Modes**:
- OOD ceiling not tight enough → in-distribution false OOD > 5%
- **Spec Update**: Tune ood_ceiling on val with synthetic + natural OOD set

---

## Scenario 4: Oversized File / Wrong Type / HEIC

**Input**: 15 MB PNG, or HEIC file, or PDF.

**Expected API Response** (413/415/422):
```json
{
  "error": {
    "code": "file_too_large",  // or "unsupported_media_type" / "invalid_image"
    "message": "File size exceeds 10 MB limit",
    "request_id": "x9y8z7w6"
  }
}
```

**UI Transitions**: `ready` → `error` (immediate client-side validation for size/type, server validates magic bytes)

**Failure Modes**:
- Client-side validation bypassed → server catches with magic bytes
- HEIC not detected by magic bytes → **Spec Update**: Add HEIC magic bytes check, return helpful message

---

## Scenario 5: Corrupted / Truncated Image / Decompression Bomb

**Input**: Truncated JPEG, PNG with huge dimensions (decompression bomb), polyglot file.

**Expected API Response** (422):
```json
{
  "error": {
    "code": "invalid_image",
    "message": "Image too large: 10000x10000 = 100000000 pixels (max 33554432)",
    "request_id": "a1b2c3d4"
  }
}
```

**UI Transitions**: `ready` → `error`

**Failure Modes**:
- Pillow decompression bomb not caught → **Spec Update**: Set `Image.MAX_IMAGE_PIXELS` cap before loading
- Polyglot executes code → **Spec Update**: Validate magic bytes strictly, reject non-matching

---

## Scenario 6: API Offline / Timeout / 429 / Model Loading (503)

**Input**: Any valid image, but backend unavailable.

**Expected API Response** (503):
```json
{
  "error": {
    "code": "model_unavailable",
    "message": "Model not loaded: checkpoint not found",
    "request_id": "req123"
  }
}
```

**UI Transitions**: `scanning` → `error` (with retry button)

**Failure Modes**:
- No request timeout → UI hangs indefinitely
- **Spec Update**: Add fetch timeout (30s), show timeout error
- Rate limit (429) not handled → **Spec Update**: Show "Please wait" with retry-after

---

## Scenario 7: Reduced Motion / No WebGL / Low-End Device

**Input**: User has `prefers-reduced-motion`, or WebGL disabled, or old GPU.

**Expected Behavior**:
- All animations pause (single static frame)
- ThreeUI components fall back to Canvas 2D versions
- No blank screens, no console errors

**UI Transitions**: Same as normal, but with `reduced-motion` class on `<html>`

**Failure Modes**:
- ThreeUI component throws on init → **Spec Update**: Wrap every ThreeUI slot in ErrorBoundary + lazy + fallback
- Canvas 2D fallback not implemented → **Spec Update**: Implement CanvasParticleField, CanvasDiagnosticsVisual

---

## Scenario 8: Double Submit / Navigate Away / Abort / EXIF-Rotated

**Input**: User clicks Analyze twice quickly, or closes tab during request, or uploads phone JPEG with EXIF rotation.

**Expected Behavior**:
- Double submit: second click ignored (button disabled during loading)
- Navigate away: request aborts, no error shown
- Abort mid-request: fetch.abort() called on cleanup
- EXIF-rotated: `ImageOps.exif_transpose` applied before processing

**UI Transitions**: Loading state prevents double submit; cleanup handles abort.

**Failure Modes**:
- EXIF not stripped → **Spec Update**: Confirm `load_image_rgb` applies exif_transpose AND strips EXIF
- Request not aborted → **Spec Update**: Use AbortController in api.predict

---

## Spec Updates Applied

1. **Threshold tuning guarantee**: Added requirement that `review_threshold` targets review-group sensitivity ≥ 0.95 on val, with flag if unreachable.

2. **OOD calibration**: `ood_ceiling` tuned on val with both synthetic (noise) and natural (non-skin photos) OOD sets; in-distribution false OOD rate ≤ 5%.

3. **HEIC detection**: Added magic bytes check for HEIC, return helpful error message.

4. **Decompression bomb**: Set `Image.MAX_IMAGE_PIXELS = 33_554_432` before PIL load.

5. **ThreeUI fallbacks**: Every slot wrapped in ErrorBoundary + Suspense + Canvas 2D fallback.

6. **Request timeout**: 30-second fetch timeout with AbortController.

7. **Rate limit UX**: Show retry-after from 429 response.

8. **EXIF handling**: Verified `load_image_rgb` applies exif_transpose then converts to RGB (strips metadata).

9. **Upload validation**: Client-side (size, type) + server-side (magic bytes, pixel count).

10. **Deterministic art seed**: Case seed from first 4 bytes of SHA-256(file), displayed as `CASE·XXXX`.