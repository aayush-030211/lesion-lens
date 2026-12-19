APP_NAME = lesion-lens

.PHONY: setup smoke data train eval serve web contract test lint audit clean

# ──────────────────────────────────────────────────────────────────────────────
# One-command bootstrap
# ──────────────────────────────────────────────────────────────────────────────
setup:
	python -m venv .venv
	.venv/Scripts/activate && pip install --upgrade pip
	.venv/Scripts/activate && pip install -r backend/requirements.txt
	.venv/Scripts/activate && pip install -r backend/requirements-dev.txt
	cd frontend && npm ci

# ──────────────────────────────────────────────────────────────────────────────
# Smoke pipeline: synthetic fixture → split → 2-epoch train → eval → CAM → API contract
# ──────────────────────────────────────────────────────────────────────────────
smoke:
	.venv/Scripts/activate && python scripts/make_synthetic_fixture.py --out backend/data/synthetic --images 200 --classes 7
	.venv/Scripts/activate && python -m app.dataset prepare --metadata backend/data/synthetic/metadata.csv --images backend/data/synthetic/images --out backend/data/synthetic/splits.json --seed 42
	.venv/Scripts/activate && python -m app.train --data backend/data/synthetic --epochs 2 --batch-size 16 --seed 42 --smoke --out backend/checkpoints/smoke.pt
	.venv/Scripts/activate && python -m app.evaluate --checkpoint backend/checkpoints/smoke.pt --data backend/data/synthetic --split test --out backend/runs/smoke_eval
	.venv/Scripts/activate && python -m app.gradcam --checkpoint backend/checkpoints/smoke.pt --image backend/data/synthetic/images/lesion_000/img_0.jpg --out backend/runs/smoke_cam.png
	.venv/Scripts/activate && python -m app.api contract --checkpoint backend/checkpoints/smoke.pt --out frontend/src/fixtures/contract_response.json

# ──────────────────────────────────────────────────────────────────────────────
# Data preparation from real HAM10000 (user must provide data)
# ──────────────────────────────────────────────────────────────────────────────
data:
	@echo "Place HAM10000_metadata.csv and image folders in backend/data/ham10000/"
	@echo "Then run: make data-prepare"
data-prepare:
	.venv/Scripts/activate && python -m app.dataset prepare --metadata backend/data/ham10000/HAM10000_metadata.csv --images backend/data/ham10000/images --out backend/data/ham10000/splits.json

# ──────────────────────────────────────────────────────────────────────────────
# Full training
# ──────────────────────────────────────────────────────────────────────────────
train:
	.venv/Scripts/activate && python -m app.train --data backend/data/ham10000 --epochs 40 --batch-size 32 --seed 42 --out backend/checkpoints/best.pt

# ──────────────────────────────────────────────────────────────────────────────
# One-time test-set evaluation (refuses to run twice without --force)
# ──────────────────────────────────────────────────────────────────────────────
eval:
	.venv/Scripts/activate && python -m app.evaluate --checkpoint backend/checkpoints/best.pt --data backend/data/ham10000 --split test --out backend/runs/eval

# ──────────────────────────────────────────────────────────────────────────────
# Serve API
# ──────────────────────────────────────────────────────────────────────────────
serve:
	.venv/Scripts/activate && uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload

# ──────────────────────────────────────────────────────────────────────────────
# Frontend dev server
# ──────────────────────────────────────────────────────────────────────────────
web:
	cd frontend && npm run dev

# ──────────────────────────────────────────────────────────────────────────────
# Dump real API contract response for frontend fixtures
# ──────────────────────────────────────────────────────────────────────────────
contract:
	.venv/Scripts/activate && python -m app.api contract --checkpoint backend/checkpoints/best.pt --out frontend/src/fixtures/contract_response.json

# ──────────────────────────────────────────────────────────────────────────────
# Test, lint, audit
# ──────────────────────────────────────────────────────────────────────────────
test:
	.venv/Scripts/activate && pytest backend/tests -v
	cd frontend && npm run test

lint:
	.venv/Scripts/activate && ruff check backend/app backend/tests
	.venv/Scripts/activate && mypy backend/app
	cd frontend && npm run lint

audit:
	.venv/Scripts/activate && pip-audit
	cd frontend && npm audit

# ──────────────────────────────────────────────────────────────────────────────
# Clean
# ──────────────────────────────────────────────────────────────────────────────
clean:
	rm -rf backend/runs backend/checkpoints backend/data/synthetic
	rm -rf frontend/dist frontend/.vite
	rm -rf .venv