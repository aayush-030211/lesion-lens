# Risk Register

Identified risks, likelihood, impact, and mitigations for Lesion Lens.

---

## Technical Risks

| ID | Risk | Likelihood | Impact | Mitigation | Owner | Status |
|----|------|------------|--------|------------|-------|--------|
| T1 | HAM10000 data not available / license blocks release | Medium | High | Synthetic fixture for smoke tests; CC BY-NC 4.0 documented; no weights release without legal review | Data | Planned |
| T2 | ThreeUI API breaks on upgrade | High | Medium | Pin exact version; commit lockfile; write inventory before coding; fallback components for every slot | Frontend | Planned |
| T3 | Grad-CAM hook leaks memory | Low | High | Hook leak test (1000 calls); remove hooks in `__exit__`; use `register_full_backward_hook` correctly | XAI | Planned |
| T4 | Model parameter randomization test fails | Low | High | Sanity check in CI; if fails, debug hook registration | XAI | Planned |
| T5 | Temperature scaling diverges (LBFGS) | Low | Medium | Bound temperature [0.1, 10]; fallback to 1.0; log warnings | Eval | Planned |
| T6 | Threshold tuning unreachable (review sensitivity < 0.95) | Medium | High | Report best achievable; flag in checkpoint; UI shows "threshold not met" | Eval | Planned |
| T7 | TTA inference too slow on CPU | Medium | Medium | Batch TTA views; AMP; optional ensemble flag; latency budget 200ms p95 | API | Planned |
| T8 | Checkpoint validation fails on version mismatch | Low | High | Schema version in checkpoint; migration path documented | Model | Planned |

---

## Data / ML Risks

| ID | Risk | Likelihood | Impact | Mitigation | Owner | Status |
|----|------|------------|--------|------------|-------|--------|
| D1 | Residual patient leakage (same patient across sites) | Certain | Medium | Disclose in MODEL_CARD, eval report, UI About drawer | Data | Documented |
| D2 | Skin-tone diversity limited → poor generalization | Certain | High | State limits plainly in UI, MODEL_CARD, README; no accuracy claims beyond eval | Data | Documented |
| D3 | Phone photos / non-dermoscopic OOD | Certain | High | OOD detection (entropy); inconclusive tier; retake guidance | XAI/API | Implemented |
| D4 | Rare classes (df, vasc) < 30 test samples | Certain | Medium | No point estimates for n<30; bootstrap CI; report as indicative only | Eval | Implemented |
| D5 | AlbumentationsX AGPL licence | Medium | High | Use torchvision.transforms.v2 only; document decision | Data | Decided |

---

## Security / Privacy Risks

| ID | Risk | Likelihood | Impact | Mitigation | Owner | Status |
|----|------|------------|--------|------------|-------|--------|
| S1 | Decompression bomb (huge image dimensions) | Low | High | `MAX_IMAGE_PIXELS` cap; Pillow `Image.MAX_IMAGE_PIXELS`; validate before decode | Security | Implemented |
| S2 | Polyglot / malformed file upload | Low | High | Magic bytes validation; strict format check; reject animated | Security | Implemented |
| S3 | Image data logged accidentally | Low | Critical | Structured logging excludes image bytes/filenames; audit log output | Security | Implemented |
| S4 | CORS misconfiguration | Low | High | Allowlist from env; `allow_credentials=False`; never `*` in prod | Security | Implemented |
| S5 | Model file tampering | Low | High | Store SHA-256 of checkpoint; verify on load | Security | Planned |
| S6 | Request flood (DoS) | Medium | Medium | Slowapi rate limiting; concurrency semaphore; upload size cap | Security | Implemented |

---

## Operational Risks

| ID | Risk | Likelihood | Impact | Mitigation | Owner | Status |
|----|------|------------|--------|------------|-------|--------|
| O1 | Test split read twice (data peeking) | Low | Critical | Lock file (`.test_read_lock`); `--force` required to override | Eval | Implemented |
| O2 | Non-reproducible training (randomness leak) | Medium | High | Full seeding (Python, NumPy, Torch, CUDA, DataLoader); deterministic algorithms flag | Model | Implemented |
| O3 | Dependency vulnerability (supply chain) | Medium | High | `pip-audit`, `npm audit` in CI; pin exact versions; lockfiles committed | DevOps | Planned |
| O4 | Frontend build fails on CI (ThreeUI assets) | Medium | Medium | Copy assets in postinstall; verify in inventory | Frontend | Planned |
| O5 | GPU OOM during training | Medium | Medium | Gradient accumulation; smaller batch size; `channels_last`; AMP | Model | Planned |

---

## Regulatory / Ethical Risks

| ID | Risk | Likelihood | Impact | Mitigation | Owner | Status |
|----|------|------------|--------|------------|-------|--------|
| R1 | User interprets "Benign-appearing" as medical clearance | Medium | Critical | Disclaimer in every UI state, API response, README; copy says "pattern resembles" never "you have" | Product | Implemented |
| R2 | Commercial use of CC BY-NC 4.0 weights | Low | Critical | MODEL_CARD states non-commercial only; no commercial license granted | Legal | Documented |
| R3 | Deployment as clinical decision support | Low | Critical | Explicit "Not a medical device" everywhere; no FDA/CE marking | Legal | Documented |

---

## Review Schedule

- **Weekly**: Technical risks (T1-T8, D1-D5, S1-S6)
- **Per-release**: Operational risks (O1-O5), Security audit
- **Quarterly**: Regulatory risks (R1-R3), License compliance