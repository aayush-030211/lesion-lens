# Decision Log

All contract changes and design decisions with rationale and impact.

---

## 2024-01-15: Initial Blueprint Decisions

| Decision | Rationale | Impact |
|----------|-----------|--------|
| Lesion-level split (StratifiedGroupKFold) | Prevent data leakage from same lesion appearing in multiple splits | Zero lesion_id overlap required |
| Macro-F1 for checkpoint selection | Balanced metric for imbalanced classes (nv 67%) | Better rare-class performance |
| TTA with 8 dihedral views | Improves calibration and robustness | Deterministic, no randomness at inference |
| Temperature scaling on val | Calibrated probabilities for risk thresholds | Reliable risk tier classification |
| Conservative risk tiers | Err toward "Requires Dermatologist Review" | Safety-first for educational prototype |
| In-memory upload processing | Privacy: never persist or log user images | GDPR-friendly, no data retention |
| Deterministic inference | Same image + same model = same JSON | Reproducibility, testability |
| ThreeUI with fallbacks | ThreeUI is young, API may change | Graceful degradation, no blank pages |
| Generative art seeded from file hash | Same image = same art, never touches predictions | Visual identity without affecting results |
| CC BY-NC 4.0 data license | HAM10000 non-commercial only | Document in MODEL_CARD, no commercial weights |

---

## Template for Future Entries

| Date | Decision | Rationale | Impact | Author |
|------|----------|-----------|--------|--------|
| YYYY-MM-DD | Decision description | Why this choice | What changes | Name |