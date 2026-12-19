# Contributing to Lesion Lens

> **First off — thank you.** This is an educational prototype, and every contribution makes it better for learners everywhere.

---

## 🎯 Ways to Contribute

| Type | Examples |
|------|----------|
| **🐛 Bug Reports** | Inference crashes, UI glitches, data pipeline issues |
| **✨ Features** | New explainability methods, UI improvements, export formats |
| **📚 Docs** | README improvements, code comments, tutorial notebooks |
| **🧪 Tests** | Edge cases, parity checks, integration scenarios |
| **🔒 Security** | Dependency updates, validation hardening, audit findings |
| **🎨 Art/UX** | Generative art variations, accessibility, reduced motion |

---

## 🛠 Development Setup

```bash
# Fork & clone
git clone https://github.com/YOUR_USERNAME/lesion-lens.git
cd lesion-lens

# Full setup
make setup

# Verify everything works
make smoke      # Should complete in ~2-3 minutes
make test       # All tests pass
make lint       # No lint errors
```

---

## 🔀 Branch Strategy

```
main                    # Stable, tagged releases
├── develop             # Integration branch (optional)
├── feature/xxx         # New features
├── fix/xxx             # Bug fixes
├── docs/xxx            # Documentation updates
└── refactor/xxx        # Code improvements
```

**Naming**: `feature/gradcam-pp`, `fix/upload-heic`, `docs/api-examples`

---

## ✅ Pull Request Checklist

Before submitting, ensure:

- [ ] **Tests pass**: `make test`
- [ ] **Lint clean**: `make lint`
- [ ] **Type check**: `cd frontend && npm run typecheck`
- [ ] **No new warnings**: `make audit` shows no critical issues
- [ ] **Smoke works**: `make smoke` completes successfully
- [ ] **Docs updated**: README, docstrings, or `docs/` if behavior changed
- [ ] **Single commit per logical change** (squash if needed)
- [ ] **Conventional commit message**: `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`

---

## 🧪 Testing Guidelines

### Backend (pytest)
```bash
# Run all
make test

# Specific test file
.venv/Scripts/activate && pytest backend/tests/test_preprocess_parity.py -v

# With coverage
.venv/Scripts/activate && pytest backend/tests --cov=backend/app --cov-report=term-missing
```

### Frontend (vitest)
```bash
# Run all
cd frontend && npm run test

# Watch mode
cd frontend && npm run test -- --watch

# Coverage
cd frontend && npm run test -- --coverage
```

### Add tests for:
- New API endpoints → `backend/tests/test_api_*.py`
- Preprocessing changes → `backend/tests/test_preprocess_parity.py`
- Split logic → `backend/tests/test_split_leakage.py`
- UI components → `frontend/src/__tests__/ComponentName.test.tsx`
- Hooks → `frontend/src/__tests__/useHookName.test.ts`

---

## 📝 Code Style

### Python (ruff + mypy)
```python
# Type hints required on public functions
def compute_metrics(logits: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    ...

# Docstrings on public modules/classes/functions
"""Compute comprehensive metrics dictionary.

Args:
    logits: [N, C] raw model outputs
    labels: [N] ground truth indices

Returns:
    Dict with macro_f1, per_class_recall, etc.
"""
```

### TypeScript (strict mode)
```typescript
// No `any` — use proper types
interface PredictResponse {
  request_id: string;
  top3: Top3Prediction[];
  // ...
}

// Explicit return types on exported functions
export async function predict(file: File, options?: PredictOptions): Promise<PredictResponse> {
  // ...
}
```

### Formatting
- Python: `ruff format` (line-length 100, double quotes)
- TypeScript: `prettier` (via eslint) — run `npm run lint` to check

---

## 🔒 Security Contributions

| Area | What to Check |
|------|---------------|
| **Dependencies** | `pip-audit`, `npm audit` — no critical vulns |
| **Upload Validation** | Magic bytes, size limits, pixel caps |
| **Headers** | CSP, referrer policy, permissions policy |
| **Rate Limiting** | Slowapi config, concurrency semaphores |
| **Logging** | No image bytes, no PII, structured JSON |

---

## 📚 Documentation Standards

- **README**: User-facing, quick start, architecture diagrams
- **MODEL_CARD.md**: Technical details, limitations, ethics
- **docs/decision_log.md**: Every design decision with rationale
- **docs/risk_register.md**: Risks with likelihood/impact/mitigation
- **Docstrings**: All public APIs (Google style for Python, JSDoc for TS)
- **Type hints**: Required on all public functions

---

## 🚀 Release Process

1. **Version bump**: Update version in `pyproject.toml` and `package.json`
2. **Changelog**: Add entries to `CHANGELOG.md` (if exists) or release notes
3. **Tag**: `git tag v0.2.0 && git push origin v0.2.0`
4. **GitHub Release**: Auto-generated from tag + release notes
5. **Docker**: `docker build -t lesion-lens:v0.2.0 -f backend/Dockerfile .`

---

## 🤝 Code of Conduct

- Be respectful and inclusive
- Focus on the code, not the person
- Assume good intent
- Help others learn — this is an educational project

---

## 📞 Questions?

- **Issues**: [GitHub Issues](https://github.com/aayush-030211/lesion-lens/issues)
- **Discussions**: [GitHub Discussions](https://github.com/aayush-030211/lesion-lens/discussions)
- **Security**: Email directly (see `SECURITY.md` if exists)

---

> **Remember**: This is an educational prototype. Not a medical device. Contributions should maintain that boundary.