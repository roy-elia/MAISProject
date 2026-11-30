---
owner: roy-elia
status: active
last_updated: 2026-11-30
source_of_truth: local
tags: []
---
# Demo Guide

This playbook walks through everything needed to run the live Reddit language drift demo.

## 1. Prep the environment
1. `python -m venv .venv && source .venv/bin/activate`
2. `pip install -r requirements.txt`
3. `cd frontend && npm install && cd ..`
4. Confirm `.env` (or shell) contains `NEXT_PUBLIC_API_URL=http://localhost:8000`

## 2. Ensure model weights exist
- The API serves the regression model only, from `backend/models/reddit_year_model_regressor_fp16/` by default.
- Set `MODEL_PATH_REGRESSION` to serve a copy from another folder.

## 3. Start services
### Backend
```bash
uvicorn backend.api.main:app --reload --host 0.0.0.0 --port 8000
```
On startup the log should say it loaded the regression model, and from which folder.

### Frontend
```bash
cd frontend
NEXT_PUBLIC_API_URL="http://localhost:8000" npm run dev
```
Visit http://localhost:3000.

## 4. Demo flow
1. **Hero → Overview**: introduce the question, dating a comment from its language.
2. **Dataset / Methodology**: highlight the sampling strategy, RoBERTa fine-tuning and FastAPI serving. Say that the live demo runs the regression model; the classifier results come from testing.
3. **Interactive Demo**:
   - Wait for the server status to show ready.
   - Pick an example comment, or type one, and show the predicted year between 2006 and 2024.
   - Point to the typical error range under the result. Short and recent comments are harder to date.
4. **Conclusion**: outline next steps.

## 5. Reset between attendees
- Clear the textarea in the demo section.
- If you changed the theme (light/dark), reset to the preferred default.
- Keep the backend terminal visible so you can show logs if asked.

## 6. Troubleshooting quick hits
| Issue | Fix |
| --- | --- |
| `/predict` returns 500 | Check backend logs; usually means model weights are missing or the path is incorrect. |
| Frontend says the model server is still starting | Ensure FastAPI is running on port 8000 and `NEXT_PUBLIC_API_URL` is set. |

You're ready to demo! Keep `docs/testing-checklist.md` nearby to verify everything before showtime.
