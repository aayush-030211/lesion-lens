<p align="center">
  <img src="https://readme-typing-svg.herokuapp.com?font=JetBrains+Mono&weight=600&size=32&duration=3000&pause=1000&color=67E8F9&center=true&vCenter=true&width=600&lines=Lesion+Lens;Educational+Dermoscopy+Classifier;Grad-CAM+%7C+ThreeUI+%7C+EfficientNet-B0;Not+a+Medical+Device" alt="Lesion Lens" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Status-Active-67E8F9?style=for-the-badge&logo=github&logoColor=white" />
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.3+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-0.112+-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/React-18.3+-61DAFB?style=for-the-badge&logo=react&logoColor=05070A" />
  <img src="https://img.shields.io/badge/TypeScript-5.6+-3178C6?style=for-the-badge&logo=typescript&logoColor=white" />
  <img src="https://img.shields.io/badge/Tailwind-3.4+-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white" />
  <img src="https://img.shields.io/badge/ThreeUI-1.0+-67E8F9?style=for-the-badge&logo=three.js&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Data-CC_BY_NC_4.0-orange?style=for-the-badge" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Architecture-Monorepo-8B98A5?style=flat-square" />
  <img src="https://img.shields.io/badge/Split-Lesion_Level_StratifiedGroupKFold-2DD4BF?style=flat-square" />
  <img src="https://img.shields.io/badge/Metric-Macro_F1_F1-FBBF24?style=flat-square" />
  <img src="https://img.shields.io/badge/Inference-Deterministic-FB7185?style=flat-square" />
  <img src="https://img.shields.io/badge/Uploads-In_Memory_Only-67E8F9?style=flat-square" />
  <img src="https://img.shields.io/badge/Art-Seeded_Generative-2DD4BF?style=flat-square" />
</p>

---

## 🎯 What is Lesion Lens?

> **An educational, research-grade dermoscopy classifier that explains itself.**  
> Upload a dermoscopic image → get top-3 predictions with confidence, a conservative risk tier, and a Grad-CAM heatmap overlay showing *where the model looked*.

**Built for learning, not diagnosing.** Every surface screams: *educational prototype, not a medical device.*

---

## ✨ Features That Hit Different

| Feature | What It Does | Why It Matters |
|---------|-------------|----------------|
| **7-Class Classification** | akiec, bcc, bkl, df, mel, nv, vasc | Covers the full HAM10000 taxonomy |
| **Lesion-Level Splits** | StratifiedGroupKFold on `lesion_id` | Zero data leakage — same lesion never in train & test |
| **Macro-F1 Optimization** | Checkpoint selected by val macro-F1 | Rare classes (df, vasc) don't get crushed by nv (67%) |
| **Test-Time Augmentation** | 8 deterministic dihedral views | Calibrated probabilities, robust predictions |
| **Temperature Scaling** | LBFGS on validation serving logits | Reliable confidence scores for risk thresholds |
| **Conservative Risk Tiers** | OOD → Inconclusive, Review Group → Dermatologist Review | Safety-first: err toward human expert review |
| **Grad-CAM + Sanity Checks** | Heatmap overlay + 5 validation tests | Parameter randomization, label randomization, deletion/insertion, border audit, hook leak |
| **Seeded Generative Art** | Same image = same particle constellation | Visual fingerprint from file hash, never touches predictions |
| **In-Memory Uploads** | Never persisted, never logged | Privacy by design — GDPR-friendly |
| **Deterministic Inference** | Same image + same model = same JSON | Reproducible, testable, auditable |

---

## 🏗 Architecture Overview

```mermaid
flowchart TD
    subgraph FE[Frontend :5173]
        UI[React + Vite + TS + Tailwind]
        BG[ThreeBackground<br/>Canvas 2D Particles]
        DH[DiagnosticsHero<br/>Real /health Telemetry]
        DZ[DropzoneCard<br/>Drag/Drop/Paste/Keyboard]
        AB[AnalyzeButton<br/>Shader/Fallback]
        SL[ScanLoader<br/>Sweep Animation]
        RP[ResultsPanel<br/>Side-by-side + Opacity Slider]
        RB[RiskBadge<br/>Tier + Rationale]
        CG[ConfidenceGauges<br/>Meter Elements]
        DB[DisclaimerBanner<br/>Fixed z-50]
    end

    subgraph BE[Backend :8000]
        API[FastAPI + Uvicorn]
        PP[Preprocess<br/>Single Source of Truth]
        MD[EfficientNet-B0<br/>timm]
        GC[Grad-CAM Engine<br/>Hook-based]
        RS[Risk Classifier<br/>Threshold Logic]
        EV[Evaluator<br/>Bootstrap CI + Slices]
    end

    UI -->|/api/predict| API
    UI -->|/api/health| API
    UI -->|/api/model-info| API
    API --> PP
    PP --> MD
    MD --> GC
    GC --> RS
    RS --> API
    EV -.->|One-time Test Split| MD
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Node.js 20+
- `make` (or run commands manually)

### One-Command Launch
```bash
git clone https://github.com/aayush-030211/lesion-lens.git
cd lesion-lens

# Windows
start.bat

# Linux/macOS/WSL/Git Bash
chmod +x start.sh && ./start.sh
```

**Master URL: `http://localhost:5173`** — serves UI + proxies `/api/*` to backend

### What the launcher does:
1. 🔍 Checks for checkpoint → runs `make smoke` (2-epoch synthetic) if none
2. 🚀 Starts API on `:8000` in background
3. ⏳ Waits for `/health` to respond
4. 🌐 Starts frontend on `:5173` (blocks — this is your master process)
5. ✅ Opens `http://localhost:5173` with full API integration

---

## 📦 Manual Commands

```bash
# Complete setup
make setup

# Smoke test (synthetic data, 2 epochs, full pipeline)
make smoke

# Development servers (separate terminals)
make serve    # API on :8000
make web      # Frontend on :5173

# With real HAM10000 data
make data-prepare   # Prepare lesion-level splits
make train          # Full training (40 epochs, early stopping)
make eval           # One-time test evaluation (lock-protected)

# Quality gates
make test       # Backend pytest + frontend vitest
make lint       # ruff + mypy + eslint + tsc
make audit      # pip-audit + npm audit

# Docker
docker build -t lesion-lens -f backend/Dockerfile .
docker run -p 8000:8000 -v $(pwd)/backend/checkpoints:/app/checkpoints lesion-lens
```

---

## 🧪 The Pipeline (What `make smoke` Actually Does)

```mermaid
flowchart LR
    A[Synthetic Fixture<br/>200 images, 7 classes] --> B[Lesion-Level Split<br/>StratifiedGroupKFold]
    B --> C[Train 2 Epochs<br/>Phase A: Head Only]
    C --> D[Phase B: Fine-tune<br/>AMP + Cosine Schedule]
    D --> E[Best Val Macro-F1<br/>Checkpoint Saved]
    E --> F[Temperature Scaling<br/>LBFGS on Val]
    F --> G[Threshold Tuning<br/>Review/LowConf/OOD]
    G --> H[Grad-CAM Generation<br/>bn2 Layer]
    H --> I[API Contract Test<br/>Fixture for Frontend]
    I --> J[Frontend Fixtures<br/>Contract Response]
```

---

## 🎨 UI State Machine

```
┌─────────┐     file select      ┌────────┐     click Analyze     ┌──────────┐
│  IDLE   │ ──────────────────▶  │ READY  │ ───────────────────▶  │ SCANNING │
│         │                      │        │                       │          │
│ DiagnosticsHero   │                      │ Dropzone + Button    │ Sweep +  │
│ ThreeBackground   │                      │ Case ID Badge        │ Progress │
└─────────┘                      └────────┘                       └────┬─────┘
                                                                      │
                                                                      ▼
┌─────────┐     error/timeout    ┌────────┐     Retry/Retake     ┌──────────┐
│  ERROR  │ ◀─────────────────── │RESULTS │ ◀─────────────────── │          │
│         │                      │        │                       │          │
│ Friendly msg    │                      │ Side-by-side CAM     │ Top-3 +  │
│ Retry / New     │                      │ Opacity Slider       │ Gauges   │
└─────────┘                      └────────┘                       └──────────┘
```

---

## 🔬 Model Card Highlights

| Aspect | Detail |
|--------|--------|
| **Architecture** | EfficientNet-B0 (timm), pretrained ImageNet, `drop_rate=0.3`, `drop_path_rate=0.1` |
| **Input** | 224×224 RGB, direct resize (antialias), ImageNet normalization |
| **Classes** | akiec, bcc, bkl, df, mel, nv, vasc (fixed order in every checkpoint) |
| **Review Group** | mel + bcc + akiec |
| **Loss** | Class-weighted CE (effective number β=0.999), label smoothing 0.05 |
| **Optimization** | AdamW, param groups (backbone 2e-4, head 1e-3), warmup + cosine |
| **Selection** | Validation macro-F1, patience 8 |
| **Calibration** | Temperature scaling on TTA-averaged val logits |
| **Risk Thresholds** | Review sensitivity ≥0.95, in-dist false-OOD ≤5% |
| **Explainability** | Grad-CAM on `bn2` (7×7) or `blocks.5` (14×14) |
| **Sanity Checks** | Param randomization, label randomization, deletion/insertion, border ring, hook leak |

---

## ⚠️ Limitations (Read Before Using)

| Limitation | Impact | Disclosure |
|------------|--------|------------|
| **No patient-level split** | Residual leakage possible (same patient across sites) | In eval report, MODEL_CARD, UI About |
| **Limited skin-tone diversity** | Poor generalization to under-represented tones | Stated in UI, MODEL_CARD, README |
| **Phone photos OOD** | Model trained on dermoscopy only | OOD detection → inconclusive tier |
| **Rare classes (df, vasc) n≈16-20 test** | Metrics indicative only, wide CIs | No point estimates for n<30; bootstrap CI |
| **CC BY-NC 4.0 data** | Weights non-commercial only | Documented; no commercial release |
| **Two sites only** | Geographic/device bias | Disclosed; not for deployment |
| **Educational prototype** | No clinical validation | Explicit disclaimer everywhere |

---

## 📊 Evaluation Protocol (Rigorous)

- **Test split read ONCE** — enforced by lock file (`.test_read_lock`)
- **Cluster bootstrap** (2000 resamples) over `lesion_id` for CIs
- **No point estimates** for slices with n<30
- **Independent scikit-learn recomputation** for verification
- **Metrics reported**: per-class P/R/F1/Specificity, OvR ROC-AUC/PR-AUC, macro/weighted F1, balanced accuracy, confusion matrix, melanoma sensitivity at 90%/95% specificity, ECE, Brier score, reliability diagram, risk tier distribution, slice analysis (dx_type, localization, sex, age), baselines (majority class, linear probe)

---

## 🛡 Security & Privacy

| Measure | Implementation |
|---------|----------------|
| **Decompression bomb protection** | `MAX_IMAGE_PIXELS = 33,554,432` (32 MP) |
| **Magic bytes validation** | JPEG/PNG/WebP only — rejects HEIC, PDF, polyglots |
| **Upload size limit** | 10 MB (configurable) |
| **Rate limiting** | Slowapi: 20 req/min (configurable) |
| **Concurrency control** | Semaphore: 2 concurrent inferences |
| **Secure headers** | CSP, X-Content-Type-Options, Referrer-Policy, Permissions-Policy |
| **CORS** | Allowlist from env, `allow_credentials=False` |
| **Request IDs** | UUID on every request/response |
| **Structured logging** | Never contains image bytes or filenames |
| **Model tampering detection** | SHA-256 of checkpoint verified on load |

---

## 🎨 Generative Art: "Listening Constellations"

The ambient background isn't random — it's a **deterministic generative instrument** seeded from the file hash.

```mermaid
flowchart LR
    A[Uploaded Image] --> B[SHA-256 Hash]
    B --> C[First 4 Bytes → uint32 Seed]
    C --> D[Mulberry32 PRNG]
    D --> E[Simplex Noise Field]
    D --> F[Curl Noise Flow]
    D --> G[Particle Spawn]
    D --> H[Sweep Phase]
    D --> I[Hue Drift ±30°]
    E & F & G & H & I --> J[Canvas 2D Render]
    J --> K[1500 Particles Desktop<br/>600 Mobile]
    K --> L[Adaptive Frame Budget<br/>>16ms → -20% Particles]
    L --> M[Reduced Motion → Static Frame]
```

**Same image = same art. Always.** The case ID (`CASE·7F3A`) displayed in the UI comes from the same seed. The art and the science are causally independent — correlated only by the file hash.

---

## 📁 Project Structure

```
lesion-lens/
├── agent_spec.md              # Complete blueprint (from your uploaded file)
├── Makefile                   # All commands: setup, smoke, train, eval, serve, web, test, lint, audit
├── start.sh / start.bat       # One-command launcher
├── README.md                  # This file
├── MODEL_CARD.md              # Full model card with limitations
├── LICENSE                    # MIT (code) + CC BY-NC 4.0 (data)
├── contracts/                 # JSON Schemas: predict, splits, metrics, checkpoint
├── docs/
│   ├── decision_log.md        # Every design decision with rationale
│   ├── rehearsal_report.md    # 8 scenarios walked through on paper
│   ├── risk_register.md       # 30+ risks with likelihood/impact/mitigation
│   ├── art_philosophy.md      # Generative art design rationale
│   └── threeui_inventory.md   # ThreeUI export verification plan
├── scripts/
│   ├── make_synthetic_fixture.py  # 200 synthetic images + metadata
│   └── copy-threeui-assets.mjs    # ThreeUI runtime assets → public/
├── backend/
│   ├── app/
│   │   ├── api.py             # FastAPI: /predict, /health, /model-info, /_contract
│   │   ├── model.py           # EfficientNet-B0, checkpoint I/O, device selection
│   │   ├── train.py           # Two-phase training, AMP, early stopping
│   │   ├── calibration.py     # Temperature scaling, threshold tuning
│   │   ├── evaluate.py        # One-time test eval, bootstrap CI, slices
│   │   ├── gradcam.py         # Grad-CAM/++ with 5 sanity checks
│   │   ├── dataset.py         # HAM10000 loading, lesion-level splits
│   │   ├── preprocess.py      # SINGLE SOURCE OF TRUTH for preprocessing
│   │   ├── risk.py            # Conservative risk tier classification
│   │   ├── schemas.py         # Pydantic request/response models
│   │   ├── security.py        # Upload validation, rate limiting, headers
│   │   └── constants.py       # Fixed constants (classes, ImageNet stats)
│   ├── Dockerfile             # CPU-only, non-root, health check
│   ├── requirements.txt
│   ├── requirements-dev.txt
│   ├── pyproject.toml         # ruff, mypy, pytest config
│   └── tests/
│       ├── test_preprocess_parity.py   # Train/eval/inference tensor parity
│       └── test_split_leakage.py       # Lesion-level split verification
└── frontend/
    ├── src/
    │   ├── components/        # ThreeBackground, DiagnosticsHero, DropzoneCard, ScanLoader, ResultsPanel, RiskBadge, ConfidenceGauges, DisclaimerBanner, ThreeUiBoundary
    │   ├── hooks/             # useReducedMotion, useCaseSeed, useWebGL
    │   ├── lib/               # Mulberry32, SimplexNoise, CurlNoise, ThreeUI wrappers with fallbacks
    │   ├── api.ts             # Typed API client with error handling
    │   ├── types.ts           # TypeScript interfaces
    │   ├── constants.ts       # Frontend constants mirroring backend
    │   ├── App.tsx            # State machine: idle → ready → scanning → results → error
    │   ├── main.tsx
    │   └── index.css          # Tailwind v4 + design tokens + animations
    ├── package.json
    ├── vite.config.ts
    ├── tsconfig.json
    └── index.html
```

---

## 🔬 HAM10000 Dataset

| Property | Value |
|----------|-------|
| **Images** | 10,015 dermoscopic |
| **Unique Lesions** | 7,470 |
| **Classes** | nv 6,705 · mel 1,113 · bkl 1,099 · bcc 514 · akiec 327 · vasc 142 · df 115 |
| **Diagnosis Confirmation** | ~53% histopathology, rest follow-up/consensus/confocal |
| **Source Sites** | Vienna (Medical University) + Queensland, Australia |
| **License** | CC BY-NC 4.0 (attribution, non-commercial) |
| **Citation** | Tschandl, Rosendahl & Kittler, Scientific Data 2018 (doi:10.1038/sdata.2018.161) |

---

## 📜 License

**Code**: MIT License — see [LICENSE](LICENSE)

**Data / Weights**: HAM10000 is CC BY-NC 4.0. Model weights trained on this data inherit the non-commercial restriction. This MIT license applies to the code only, not to the dataset or any model weights derived from it.

---

## 🙏 Acknowledgments

- **HAM10000**: Tschandl, Rosendahl, Kittler — the foundation
- **timm**: Ross Wightman — EfficientNet-B0 implementation
- **ThreeUI**: DesignCode — stunning WebGL components
- **Grad-CAM**: Selvaraju et al. — visual explanations
- **Temperature Scaling**: Guo et al. — calibrated confidence
- **StratifiedGroupKFold**: scikit-learn — leakage-free splits

---

## 📞 Contact & Contributing

- **Issues**: [GitHub Issues](https://github.com/aayush-030211/lesion-lens/issues)
- **Discussions**: [GitHub Discussions](https://github.com/aayush-030211/lesion-lens/discussions)

> **Remember**: This is an educational prototype. Not a medical device. Not a diagnosis. See a qualified clinician about any lesion that changes, bleeds, itches, or worries you.

---

<p align="center">
  <img src="https://readme-typing-svg.herokuapp.com?font=JetBrains+Mono&weight=400&size=18&duration=2000&pause=1000&color=8B98A5&center=true&vCenter=true&width=500&lines=Built+with+rigor;Educational+only;Deterministic+by+design;Privacy+first" alt="Footer" />
</p>

<p align="center">
  <sub>Lesion Lens — Educational Dermoscopy Classifier with Grad-CAM Explanations</sub>
</p>
