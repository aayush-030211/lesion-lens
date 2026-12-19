# Model Card: Lesion Lens (EfficientNet-B0 on HAM10000)

## Model Details

- **Name**: Lesion Lens
- **Version**: 0.1.0 (not yet trained)
- **Architecture**: EfficientNet-B0 (timm)
- **Framework**: PyTorch 2.3+, timm 1.0+
- **Input**: 224×224 RGB dermoscopic images
- **Output**: 7-class probabilities + risk tier + Grad-CAM
- **License**: MIT (code) / CC BY-NC 4.0 (data-dependent weights)

## Intended Use

**Educational and research prototype only.**  
Not a medical device. Not for clinical use. Not for diagnosis.

### Primary Use Case
Upload a dermoscopic image → receive top-3 predicted classes with confidence, conservative risk tier, and Grad-CAM heatmap overlay for educational exploration of model attention.

### Out of Scope
- Clinical diagnosis or screening
- Non-dermoscopic images (phone photos, clinical photos)
- Images from populations not represented in HAM10000
- Any decision-making without qualified clinician review

## Data

### Training Data: HAM10000
- **Source**: [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)
- **Images**: 10,015 dermoscopic images
- **Lesions**: 7,470 unique `lesion_id`s
- **Classes**: 7 (akiec, bcc, bkl, df, mel, nv, vasc)
- **Class distribution**: nv 67%, mel 11%, bkl 11%, bcc 5%, akiec 3%, vasc 1.4%, df 1.1%
- **Diagnosis confirmation**: ~53% histopathology, rest follow-up/consensus/confocal
- **Sites**: Vienna (Medical University) + Queensland, Australia (skin cancer practice)
- **License**: CC BY-NC 4.0 (attribution, non-commercial)

### Preprocessing
- `ImageOps.exif_transpose` → RGB conversion
- Resize 224×224 (direct, antialias, no center crop)
- ImageNet normalization (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
- Training augmentation: HV flips, RandomAffine(±180°, ±5% translate, 0.9–1.1 scale), mild ColorJitter, RandomErasing(p=0.2)
- **Shared module**: `app/preprocess.py` used by train/eval/inference

### Splits
- **Method**: Two-stage StratifiedGroupKFold on `lesion_id`
  - Stage 1: 7 folds → 1 test (≈14.3%)
  - Stage 2: 6 folds on remainder → 1 val (≈14.3%), rest train (≈71.4%)
- **Seed search**: 50 seeds scored by max relative class share deviation; best frozen
- **Verification**: Zero `lesion_id`/`image_id` overlap; all classes in all splits; df/vasc ≥15 in val/test
- **Near-duplicate scan**: dHash Hamming distance ≤4 across splits reported

## Training

### Model
- `timm.create_model("efficientnet_b0", pretrained=True, num_classes=7, drop_rate=0.3, drop_path_rate=0.1)`
- Pretrained tag recorded in checkpoint

### Optimization
- **Phase A** (3 epochs): Head only, backbone frozen, BatchNorm eval, lr=1e-3
- **Phase B** (up to 40 epochs): Full fine-tune, AdamW param groups (backbone 2e-4, head 1e-3), weight decay 1e-2 (no bias/norm)
- **Schedule**: 2-epoch linear warmup → cosine to 1e-6
- **Loss**: Class-weighted CE (effective number β=0.999 or inverse sqrt, from train only)
- **Regularization**: Label smoothing 0.05, gradient clipping 1.0, AMP (fp16/bf16), channels_last

### Selection
- **Metric**: Validation macro-F1 (never raw accuracy)
- **Early stopping**: Patience 8 on val macro-F1
- **Checkpoint**: Best val macro-F1 saved as `best.pt`
- **Reproducibility**: Full seeding (Python, NumPy, Torch, CUDA, DataLoader); git hash, pip freeze, data hash logged

### Calibration & Thresholds (on validation, frozen in checkpoint)
- **Temperature scaling**: LBFGS on val serving logits (TTA-averaged)
- **Review threshold**: P(mel+bcc+akiec) targeting review-group sensitivity ≥0.95
- **Low confidence floor**: Max probability floor from incorrect predictions
- **OOD ceiling**: Entropy ceiling with in-distribution false-OOD ≤5% (vs synthetic+natural OOD)

## Evaluation

### Protocol
- Test split read **once** after all thresholds frozen (enforced by lock file)
- Cluster bootstrap (2000 resamples) over `lesion_id` for CIs
- No point estimates for slices with n<30
- Independent scikit-learn recomputation for verification

### Metrics Reported
- Per-class: Precision, Recall, Specificity, F1, OvR ROC-AUC, PR-AUC
- Aggregate: Macro-F1, Weighted-F1, Balanced Accuracy, Macro ROC-AUC
- Confusion matrix (raw + row-normalized)
- Melanoma sensitivity at 90% and 95% specificity
- Calibration: ECE (15 bins), Brier score, reliability diagram
- Risk tier distribution
- Slice analysis: dx_type, localization, sex, age bins
- Baselines: Majority class, linear probe on frozen features

### Current Status
**Not yet trained.** Metrics will be populated after `make eval` on real HAM10000 data.

## Explainability

### Grad-CAM
- **Engine**: Forward hook on target layer + gradient hook
- **Default layer**: `bn2` (1280×7×7 at 224px input)
- **Alternative**: `blocks.5` (14×14) — compared by deletion/insertion + visual sharpness
- **Output**: Normalized [0,1], bilinear upsample to original (max side 1024), COLORMAP_JET, RGBA PNG
- **UI**: Side-by-side with opacity slider

### Sanity Checks (all must pass)
1. **Parameter randomization**: Trained vs randomized weights → decorrelated CAMs
2. **Label randomization**: True class vs random class → different CAMs
3. **Deletion/Insertion curves**: Faithfulness measured by AUC
4. **Border ring audit**: <30% CAM mass in outer 10% ring
5. **Hook leak test**: 1000 calls, <50MB memory growth

## Risk Classification

| Tier | Condition | Label |
|------|-----------|-------|
| `inconclusive` | Entropy > OOD ceiling | "Inconclusive — retake recommended" |
| `dermatologist_review` | P(review group) ≥ threshold | "Requires dermatologist review" |
| `inconclusive` | Max probability < floor | "Inconclusive — retake recommended" |
| `benign_appearing` | Otherwise | "Benign-appearing pattern" |

Review group = {mel, bcc, akiec}

## Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| **No patient-level split** | Residual leakage possible (same patient across sites) | Disclosed in eval report, MODEL_CARD, UI |
| **Limited skin-tone diversity** | Poor generalization to under-represented tones | Stated in UI, MODEL_CARD, README |
| **Phone photos OOD** | Model trained on dermoscopy only | OOD detection → inconclusive tier |
| **Rare classes (df, vasc) n≈16-20 test** | Metrics indicative only, wide CIs | No point estimates for n<30; bootstrap CI |
| **CC BY-NC 4.0 data** | Weights non-commercial only | Documented; no commercial release |
| **Two sites only** | Geographic/device bias | Disclosed; not for deployment |
| **Educational prototype** | No clinical validation | Explicit disclaimer everywhere |

## Ethical Considerations

- **No diagnosis language**: "model suggests", "pattern resembles" — never "you have"
- **Benign-appearing ≠ reassurance**: Copy emphasizes follow-up for changing lesions
- **No data retention**: Uploads processed in memory, never logged or stored
- **No tracking/analytics**: Zero third-party requests
- **Accessibility**: WCAG AA, keyboard navigation, reduced motion, ARIA live regions

## Performance

| Metric | Target |
|--------|--------|
| Inference latency (GPU) | <50ms p95 |
| Inference latency (CPU) | <200ms p95 |
| API throughput | >20 req/min (rate limited) |
| Memory (GPU) | <2GB |
| Memory (CPU) | <1GB |

## Deployment

- **API**: FastAPI + Uvicorn, CPU-only torch wheels, non-root user, health check
- **Frontend**: Static build (Vite), served separately or via nginx
- **Checkpoint**: Mounted as volume (not baked into image)
- **Environment**: `.env` for CORS, rate limits, device, paths

## Model Versioning

Format: `effb0-ham10000-YYYYMMDD-seed{SEED}-{GIT_HASH}`

Example: `effb0-ham10000-20240115-seed42-a1b2c3d`

## Citation

If you use this model or code, please cite:

```bibtex
@article{tschandl2018ham10000,
  title={The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions},
  author={Tschandl, Philipp and Rosendahl, Cliff and Kittler, Harald},
  journal={Scientific Data},
  volume={5},
  pages={180161},
  year={2018},
  doi={10.1038/sdata.2018.161}
}

@software{lesion_lens,
  title={Lesion Lens: Educational Dermoscopy Classifier with Grad-CAM},
  author={Lesion Lens Contributors},
  year={2024},
  url={https://github.com/yourusername/lesion-lens}
}
```

## Contact

For questions about this model card or the system, open an issue on GitHub.