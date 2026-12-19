# Security Policy

## 🔒 Supported Versions

| Version | Supported |
|---------|-----------|
| 0.1.x   | ✅ Active development |
| < 0.1   | ❌ Not supported |

---

## 🐛 Reporting a Vulnerability

**Do NOT open a public issue** for security vulnerabilities.

Instead, email: **security@yourdomain.com** (or use GitHub's private vulnerability reporting)

Include:
- Description of the vulnerability
- Steps to reproduce
- Potential impact
- Suggested fix (if any)

We'll acknowledge within 48 hours and provide a timeline for fix.

---

## 🛡 Security Measures in This Project

### Upload Validation
- Magic bytes verification (JPEG/PNG/WebP only)
- File size limit: 10 MB (configurable)
- Pixel cap: 33,554,432 (32 MP) — prevents decompression bombs
- EXIF orientation handled, metadata stripped

### API Security
- Rate limiting: 20 req/min (configurable via `RATE_LIMIT`)
- Concurrency control: 2 simultaneous inferences (semaphore)
- Request IDs on every request/response
- Secure headers: CSP, X-Content-Type-Options, Referrer-Policy, Permissions-Policy
- CORS: Allowlist from env, `allow_credentials=False`

### Model Integrity
- SHA-256 of checkpoint verified on load
- Checkpoint schema version validation
- Class order and normalization constants validated

### Data Privacy
- **Zero persistence**: Uploads processed in memory, never written to disk
- **Zero logging**: Structured logs exclude image bytes and filenames
- **Zero tracking**: No analytics, no third-party requests

### Dependencies
- Pinned exact versions in `requirements.txt` / `package.json`
- Lockfiles committed (`requirements-dev.txt`, `package-lock.json`)
- CI runs `pip-audit` and `npm audit` on every PR

---

## 🔐 Responsible Disclosure Timeline

| Phase | Target |
|-------|--------|
| Acknowledgment | 48 hours |
| Initial Assessment | 7 days |
| Fix Development | 30 days (critical: 14 days) |
| Release + Advisory | 7 days after fix |

---

## 📋 Security Checklist for Contributors

- [ ] No hardcoded secrets/API keys
- [ ] No `eval()` or dynamic code execution
- [ ] Input validation on all user-facing endpoints
- [ ] Dependencies updated to latest secure versions
- [ ] `make audit` passes before PR
- [ ] New endpoints have rate limiting
- [ ] Logging excludes sensitive data

---

## 🏷 Known Limitations (Non-Vulnerabilities)

| Area | Limitation | Mitigation |
|------|------------|------------|
| **Model weights** | CC BY-NC 4.0 — non-commercial only | Documented in MODEL_CARD, LICENSE |
| **Clinical use** | Not a medical device | Explicit disclaimer everywhere |
| **Phone photos** | Out-of-distribution | OOD detection → inconclusive tier |
| **Skin tone bias** | Limited diversity in HAM10000 | Stated in MODEL_CARD, README |

---

## 📞 Contact

For security concerns: **security@yourdomain.com**

For general questions: [GitHub Issues](https://github.com/aayush-030211/lesion-lens/issues)