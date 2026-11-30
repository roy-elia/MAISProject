---
owner: roy-elia
status: active
last_updated: 2026-11-30
source_of_truth: local
tags: [architecture]
---
# MAISProject architecture

How the code fits together, written from a static reading of `main` on 2026-11-30. Nothing was built or run. Weights and datasets were listed but not downloaded. Update this file in place when a component, data flow or invariant changes.

## Components
| Part | Path | Role |
|---|---|---|
| API | `backend/api/main.py` | FastAPI service |
| Inference and models | `backend/core/` | `predict.py`, model and data loaders, plots |
| Training | `backend/training/` | Regressor, classifier, half-precision export; old scripts in `legacy/` |
| Weights | `backend/models/` | Tracked with Git LFS |
| Web app | `frontend/` | Next.js; page in `app/page.tsx`, demo in `components/demo.tsx` |
| Data | `data/` | Monthly Reddit comment CSV files, read without headers |

## Prediction request
1. The demo polls `/api/health` until the backend is awake.
2. It posts the text to `/api/predict` and retries while the backend is waking.
3. The Next.js route (`frontend/app/api/predict/route.ts`) forwards it to FastAPI with a time limit and reports 502, 503 and network failures as waking.
4. `POST /predict` runs the predictor. The API loads only the regression model and ignores `task_type`. `POST /predict/batch` also exists: it takes a list of any length and has no authentication, so one large request can tie up the free instance.
5. The predictor truncates to 256 tokens, runs one inference at a time, clips the regression output to the year range and rounds it to a year.

## Models
- Served by default: `backend/models/reddit_year_model_regressor_fp16/`, sized to fit a 512 MB instance.
- Also tracked: the full-precision regressor with checkpoints, and `reddit_year_model/`, which has tokenizer and trainer files but no model weights.
- `.gitattributes` sends `*.json` to LFS, but some tokenizer and config JSON files are stored as plain files.

## Training
`train_regressor.py` makes year-balanced splits with held-out months, builds a TF-IDF baseline, fine-tunes `roberta-base` and writes the full model, a half-precision copy and metrics. The script reports whether the model beats the baseline's mean absolute error but saves the model either way; nothing enforces the gate. Promoting a trained model is a manual copy (`docs/copy-model-files.md`). `train_classifier.py` trains a 2013-vs-2024 classifier that the API does not load. `scripts/train_all.sh` runs that classifier and then the regressor.

## Configuration (names only)
`MODEL_PATH_REGRESSION`, `MODEL_DTYPE`, `TORCH_NUM_THREADS` (backend); `NEXT_PUBLIC_API_URL` (frontend routes). CORS currently allows all origins.

## Deployment and checks
- Frontend on Vercel (deploys on merge). Backend on Render (deployed by hand); the root `requirements.txt` pins CPU-only PyTorch. Host settings are not tracked in this repository.
- `.github/workflows/api-free-plan-check.yml` smoke-tests the API under free-plan limits; `keep-backend-warm.yml` pings the backend.
- Local: `start_all.sh`. It binds the backend to `0.0.0.0` and opens a public ngrok tunnel to the frontend.
- There are no automated tests; use `docs/testing-checklist.md`.

## Known drift
The API serves the regressor only, but these still describe a regression fallback behind a classifier: the site sections `frontend/components/results.tsx`, `conclusion.tsx`, `methodology.tsx`, and `project-overview.tsx`. Parts of `docs/copy-model-files.md` and some helper scripts use older paths.
