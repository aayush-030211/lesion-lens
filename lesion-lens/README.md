# Lesion Lens

> Educational dermoscopy classifier with Grad-CAM explanations. **Not a medical device.**

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3+-red.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.112+-green.svg)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18.3+-blue.svg)](https://react.dev)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## ⚠️ Disclaimer

**This is an educational and research prototype. It is not a medical device, not a diagnosis, and cannot rule disease in or out. See a qualified clinician about any lesion that changes, bleeds, itches, or worries you.**

## Overview

Lesion Lens is an end-to-end system for educational skin lesion classification from dermoscopic images:

- **Backend**: Python, PyTorch, FastAPI — EfficientNet-B0 trained on HAM10000 with lesion-level splits
- **Frontend**: React, Vite, TypeScript, Tailwind CSS, ThreeUI — Dark clinical-futuristic UI with generative art
- **Explainability**: Grad-CAM heatmaps with sanity checks (parameter randomization, label randomization, deletion/insertion curves)
- **Safety**: Conservative risk tiers, OOD detection, in-memory processing, no data retention

## Features

| Feature | Description |
|---------|-------------|
| **7-class classification** | akiec, bcc, bkl, df, mel, nv, vasc |
| **Lesion-level splits** | Zero `lesion_id` overlap (StratifiedGroupKFold) |
| **Macro-F1 optimization** | Checkpoint selected by validation macro-F1, not accuracy |
| **Test-time augmentation** | 8 deterministic dihedral views, logits averaged |
| **Temperature scaling** | Calibrated probabilities for reliable thresholds |
| **Risk tiers** | Benign-appearing / Dermatologist review / Inconclusive |
| **Grad-CAM** | Heatmap overlay with opacity slider |
| **Generative art** | Seeded from file hash — same image = same art |
| **Privacy-first** | Uploads processed in memory, never persisted or logged |

## Quick Start

### Prerequisites
- Python 3.11+
- Node.js 20+
- `make` (or run commands manually)

### Installation

```bash
# Clone
git clone https://github.com/yourusername/lesion-lens.git
cd lesion-lens

# One-command setup (creates venv, installs deps)
make setup
```

### Smoke Test (no real data needed)

```bash
# Generates synthetic data, trains 2 epochs, runs eval, CAM, API contract
make smoke
```

### With Real HAM10000 Data

1. Download HAM10000 from [Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)
2. Place `HAM10000_metadata.csv` and image folders in `backend/data/ham10000/`
3. Prepare splits:
   ```bash
   make data-prepare
   ```
4. Train:
   ```bash
   make train
   ```
5. Evaluate (one-time, reads test split once):
   ```bash
   make eval
   ```

### Development

```bash
# Terminal 1: API server
make serve

# Terminal 2: Frontend dev server
make web
```

Open http://localhost:5173

## Project Structure

```
lesion-lens/
├── agent_spec.md           # Blueprint & contracts
├── Makefile                # Commands: setup, smoke, train, eval, serve, web
├── .env.example            # Environment variables
├── contracts/              # JSON Schemas (predict, splits, metrics, checkpoint)
├── docs/                   # Decision log, rehearsal report, risk register, art philosophy
├── scripts/
│   ├── make_synthetic_fixture.py
│   └── copy-threeui-assets.mjs
├── backend/
│   ├── app/
│   │   ├── api.py          # FastAPI: /predict, /health, /model-info
│   │   ├── model.py        # EfficientNet-B0, checkpoint I/O
│   │   ├── train.py        # Two-phase training, AMP, early stopping
│   │   ├── calibration.py  # Temperature scaling, threshold tuning
│   │   ├── evaluate.py     # One-time test eval, bootstrap CI, slices
│   │   ├── gradcam.py      # Grad-CAM/++ with sanity checks
│   │   ├── dataset.py      # HAM10000 loading, lesion-level splits
│   │   ├── preprocess.py   # Shared preprocessing (single source of truth)
│   │   ├── risk.py         # Risk tier classification
│   │   ├── schemas.py      # Pydantic request/response models
│   │   ├── security.py     # Upload validation, rate limiting, headers
│   │   └── constants.py    # Fixed constants (classes, ImageNet stats, etc.)
│   ├── requirements.txt
│   ├── requirements-dev.txt
│   ├── pyproject.toml      # ruff, mypy, pytest config
│   └── Dockerfile
└── frontend/
    ├── src/
    │   ├── components/     # ThreeBackground, DiagnosticsHero, DropzoneCard, ...
    │   ├── hooks/          # useReducedMotion, useCaseSeed, useWebGL
    │   ├── lib/            # PRNG, simplex noise, curl noise, ThreeUI wrappers
    │   ├── api.ts          # Typed API client
    │   ├── types.ts        # TypeScript interfaces
    │   └── App.tsx         # State machine: idle → ready → scanning → results → error
    ├── package.json
    ├── vite.config.ts
    └── tsconfig.json
```

## Non-Negotiables

1. **Educational only** — Never imply diagnosis or clinical validity
2. **Lesion-level splits** — Zero `lesion_id` overlap across train/val/test
3. **Shared preprocessing** — Single module for train/eval/inference
4. **Macro-F1 checkpointing** — Best model by validation macro-F1
5. **Conservative risk** — Err toward "Requires Dermatologist Review"
6. **In-memory uploads** — Never persisted, never logged
7. **Deterministic inference** — Same image + same model = same JSON
8. **Measured metrics only** — No invented numbers in UI or README
9. **Visible disclaimer** — In every UI state and API response

## Dataset (HAM10000)

- 10,015 dermoscopic images, 7,470 unique lesions
- Classes: nv 6,705 · mel 1,113 · bkl 1,099 · bcc 514 · akiec 327 · vasc 142 · df 115
- License: CC BY-NC 4.0 (attribution, non-commercial)
- Citation: Tschandl, Rosendahl & Kittler, Scientific Data 2018 (doi:10.1038/sdata.2018.161)

**Limitations**: Two source sites, limited skin-tone diversity, no patient IDs, phone photos out-of-distribution. See `eval_report.md` for full analysis.

## API

### `POST /predict`
Multipart form with `file` (JPEG/PNG/WebP ≤ 10MB). Query params: `explain=true`, `topk=3`.

Returns `PredictResponse` with top-3 predictions, risk tier, uncertainty, Grad-CAM overlay (base64 PNG), timing.

### `GET /health`
Liveness, model status, version, device.

### `GET /model-info`
Classes, thresholds, temperature, pretrained tag.

## Configuration

Copy `.env.example` to `.env` and adjust:

```bash
APP_NAME=Lesion Lens
ALLOWED_ORIGINS=http://localhost:5173
MAX_UPLOAD_MB=10
MODEL_PATH=backend/checkpoints/best.pt
DEVICE=auto
MAX_CONCURRENCY=2
RATE_LIMIT=20/minute
CAM_LAYER=bn2
OVERLAY_MAX_SIDE=1024
VITE_API_URL=http://localhost:8000
```

## Docker

```bash
# Build
docker build -t lesion-lens -f backend/Dockerfile .

# Run (mount checkpoint)
docker run -p 8000:8000 \
  -v $(pwd)/backend/checkpoints:/app/checkpoints \
  lesion-lens
```

## Testing

```bash
# Backend tests
make test

# Frontend tests
cd frontend && npm run test

# Lint
make lint

# Security audit
make audit
```

## Documentation

- `agent_spec.md` — Complete blueprint
- `docs/rehearsal_report.md` — Dress rehearsal scenarios
- `docs/decision_log.md` — Design decisions
- `docs/risk_register.md` — Identified risks & mitigations
- `docs/art_philosophy.md` — Generative art design rationale
- `contracts/` — JSON Schemas for API, splits, metrics, checkpoints

## License

MIT License — see [LICENSE](LICENSE)

**Note**: HAM10000 data is CC BY-NC 4.0. Model weights trained on this data inherit non-commercial restriction. See `MODEL_CARD.md` for details.

## Citation

If you use this work, please cite:

```
Tschandl, P., Rosendahl, C., & Kittler, H. (2018). 
The HAM10000 dataset. Scientific Data, 5, 180161. doi:10.1038/sdata.2018.161
```