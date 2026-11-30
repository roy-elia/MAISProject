---
owner: roy-elia
status: active
last_updated: 2026-11-30
source_of_truth: local
tags: []
---
# Testing Checklist

Run through this list before presenting, committing, or deploying.

## Backend
- [ ] `uvicorn backend.api.main:app --reload` starts without tracebacks.
- [ ] Startup log says **"Loaded regression model from …"**.
- [ ] `curl http://localhost:8000/health` returns `{"status":"healthy","model_loaded":true}`.
- [ ] `curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{"text":"sample"}'` returns JSON with `predicted_year`, `year_index` and `raw_prediction`.

## Frontend
- [ ] `cd frontend && npm run dev` compiles with zero TypeScript/Tailwind warnings.
- [ ] `NEXT_PUBLIC_API_URL` points to the running backend.
- [ ] Demo textarea produces a predicted year and a typical error range when hitting Predict.

## Content sanity
- [ ] Classifier accuracy numbers agree across the page and are described as test results, not the live demo.
- [ ] Methodology cards mention RoBERTa, the classifier and regression setups, and FastAPI serving.
- [ ] Footer displays “MAIS Machine Learning Bootcamp Fall 2025” and the McGill logo.
- [ ] Contact link points to the team contact link (replace this with the current contact placeholder if it changes).

## Assets
- [ ] `frontend/public/mcgill-logo.png` exists.
- [ ] Favicon (`frontend/public/favicon.png`) loads in the browser tab.

## Optional stretch checks
- [ ] Refresh charts after training with `backend/scripts/generate_visualizations.py` (see `docs/generate-visualizations.md`).
- [ ] The demo shows a single predicted year between 2006 and 2024.
- [ ] Test dark mode via the navbar toggle.

Print or bookmark this list so the whole team can verify quickly before a presentation.
