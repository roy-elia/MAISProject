# Chronolex

*Modeling linguistic change over time on Reddit.*
# Modeling Linguistic Change Over Time on Reddit

Fine-tuned RoBERTa models that estimate **when a Reddit comment was written from its text alone**, with a Next.js frontend and a FastAPI backend. Team project for the McGill MAIS Machine Learning Bootcamp (Fall 2025).

**[▶ Try the live demo](https://mais-frontend-psi.vercel.app/)** (the first answer can take a while: the free server sleeps when idle) · [Portfolio demo](https://roy-elia.github.io/?demo=mais) · [Demo walkthrough](#live-demo) · More projects: [roy-elia.github.io](https://roy-elia.github.io)

<p>
  <img src="docs/screenshots/home.jpg" alt="Chronolex home page: Guess the year a Reddit comment was written, with 85% two-era accuracy, 18 years and 2 models" width="49%">
  <img src="docs/screenshots/overview.jpg" alt="Chronolex overview: 2006 to 2024, 2.3M+ comments sampled, RoBERTa-base with a 2-bin classifier and a regression head" width="49%">
</p>

## At a glance

| | |
|---|---|
| **What it is** | A web app with fine-tuned language models that guess when a Reddit comment was written, from its wording alone |
| **Why it is interesting** | It measures how language changes over time: 85.3% accuracy telling 2008-2010 comments from 2020-2022 ones, and a year estimate off by 3.1 years on average, against 4.7 for always guessing 2015 |
| **Built with** | Python, PyTorch, Hugging Face Transformers (RoBERTa), FastAPI, Next.js 16, Tailwind; hosted on Vercel and Render |
| **Team** | Four-person team project, McGill MAIS Machine Learning Bootcamp, Fall 2025 |
| **See it** | [Live demo](https://mais-frontend-psi.vercel.app/) (the first answer can take a while: the free server sleeps when idle) · [Portfolio demo](https://roy-elia.github.io/?demo=mais) · [Full results](#results) |

## Live demo

**[Open the live site](https://mais-frontend-psi.vercel.app/)** and click **Try the Demo** (or **Demo** in the menu). It sends your text to the year model running on the backend.

1. **Give it a comment.** Click one of the example comments, such as "Just upgraded to Windows Vista, loving the new Aero look", or type your own and click **Predict Year**.
2. **Wait for the server, the first time.** The model runs on free hosting and sleeps when idle, so the first prediction after a quiet spell can take a minute or two. A status line says when it is waking up; later predictions take a few seconds.
3. **Read the result.** You get a predicted year, the model's raw estimate and a band showing its typical error (±3.1 years) on a 2006-2024 scale. Treat it as a rough guess: short comments are harder to date, and the model is weakest on the most recent years.

The same model also runs inside the [portfolio demo](https://roy-elia.github.io/?demo=mais), which falls back to a small form if the site will not load there.

## Live Deployment

- Frontend (Vercel): https://mais-frontend-psi.vercel.app/
- Backend API (Render): https://maisproject.onrender.com

The frontend sends a comment to the backend, which runs a fine-tuned RoBERTa model and returns a predicted year. The backend runs on a free Render instance and can take a while to answer the first request after idling (cold start).

Deploying: Vercel redeploys the frontend on merge. The Render API does not pick up merges automatically; use **Manual Deploy → Deploy latest commit** in Render.

## Results

| Model | Task | Result |
|---|---|---|
| RoBERTa-base classifier | Binary: 2008-2010 vs 2020-2022 | 85.3% accuracy, 87.3% precision, 85.5% F1 |
| RoBERTa-base regressor (used in the live demo) | Predict the exact year (2006-2024) | Test MAE 3.1 years, RMSE 4.0 (9,500 comments from held-out months); always guessing 2015 gets MAE 4.7, RMSE 5.5. 43% of predictions land within 2 years, against 26% for the constant guess |

The 85.3% figure applies only to the two-era classifier. It is not year-level accuracy. The year regressor beats the constant baseline clearly (3.1 vs 4.7 years), but predictions for a single comment are still rough. Final classifier settings: 3 epochs, learning rate 2e-5.

Earlier experiments with more bins did worse: about 60% for 3 bins and about 53% for 4 bins (see `docs/` for notes).

![Confusion matrix, 2008-2010 vs 2020-2022](frontend/public/confusion-matrix.png)

The committed confusion matrix covers 1,000 comments (419 and 425 correct, 81 and 75 wrong), which works out to 84.4%. The 85.3% above is the figure reported by the original training run.


## Architecture

| Layer | Stack | Notes |
|------|------|------|
| Frontend | Next.js 16, Tailwind, shadcn/ui | `frontend/` holds the site (hero, methodology, demo, visualizations) |
| Backend | FastAPI, Uvicorn | `backend/api/main.py` exposes `/predict`; the deployed service loads the regression model |
| Models | Hugging Face Transformers, PyTorch | `reddit_year_model` (2-bin classifier) and `reddit_year_model_regressor` (exact year) |
| Training | Python + PyTorch | Scripts in `backend/training/` |
| Assets | Static PNG / SVG | `frontend/public/` |

## Repository Layout

```
chronolex/
|
|-- backend/                       Backend API and ML models
|   |-- api/                       FastAPI server
|   |-- core/                      Core prediction and model logic
|   |-- training/                  Training scripts
|   |-- models/                    Model artifacts (trained weights)
|   |-- scripts/                   Utility scripts (visualizations, analysis)
|   |-- config/                    Configuration files
|
|-- frontend/                      Next.js 16 site
|   |-- app/                       Pages and layout
|   |-- components/                React components
|   |-- public/                    Logos, favicon, visualization PNGs
|
|-- data/                          Dataset files
|-- docs/                          Documentation and guides
|-- scripts/                       Startup and utility scripts
|-- README.md                      Project overview
```



## Data

`data/sampled_comments/` holds the sampled Reddit comment CSVs used for training: 229 monthly files (2005-12 to 2024-12), about 929 MB in total (0.93 GB). They are sampled from the public Reddit dump that the torrent file in `data/` points to (see `data/README.md`). Reddit content remains subject to Reddit's terms.

## Quick Start

### 1. Install Dependencies

**Backend**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

**Frontend**
```bash
cd frontend
npm install
cd ..
```

See `backend/README.md` and `frontend/README.md` for detailed setup instructions.



### 2. Get Model Weights

Weights are stored with **Git LFS**. Install Git LFS, then fetch them from the repo root:

```bash
git lfs install
git lfs pull
```

This downloads the regressor in `backend/models/reddit_year_model_regressor/` (and its fp16 export used by the deployed backend). Without it you only get small pointer files and the API cannot load a model. The classifier's `model.safetensors` is not in the repository, so to use the 2-bin classifier, train it with `backend/training/train_classifier.py` (or `scripts/train_all.sh`) and place the output in `backend/models/reddit_year_model/`. See `docs/copy-model-files.md`.

### 3. Start Services

Once dependencies and model weights are in place, start the backend and frontend services.

#### Option A: Use the Startup Script
```bash
./start_all.sh
```

This will automatically start both the backend API and the frontend web application.

#### Option B: Start Manually

**Backend**
```bash
uvicorn backend.api.main:app --reload --host 0.0.0.0 --port 8000
```

**Frontend**
```bash
cd frontend
npm run dev
```

Open the application in your browser at:  
http://localhost:3000



## Project Structure

- **backend/README.md** — Backend setup, training, and API documentation  
- **frontend/README.md** — Frontend setup and development guide  
- **docs/** — Additional documentation:
  - `demo-guide.md` — Step-by-step demo walkthrough  
  - `testing-checklist.md` — Pre-presentation checklist  
  - `copy-model-files.md` — How to add trained model weights  
  - `generate-visualizations.md` — Visualization generation guide  



## Team

Built as a team project by four members of the McGill MAIS Machine Learning Bootcamp, Fall 2025:
Marco Lipari, Andrew Tomajian, James Wnek, Roy Elia.

### My role

I built:

- The NLTK text-preprocessing pipeline, with cross-validated tuning
- The FastAPI backend that serves the year model (`backend/api/`)
- The Next.js frontend (`frontend/`)
- The live deployment: the site on Vercel and the API on Render

## Limitations

- The live backend runs on a free Render instance: expect cold-start delays.
- Git LFS weights are only present if you run `git lfs pull`; the classifier weights are not included.
- Reddit data is used under Reddit's own terms. The raw dataset is referenced via the torrent in `data/`; check those terms before reuse.
- There are no automated tests. Manual checks are in `docs/testing-checklist.md`.
- The year regressor's average error is still about 3 years (MAE 3.1 against 4.7 for a constant guess), and the headline accuracy is for a two-era task.

## License

Not yet chosen; contact the team before reuse.

## Contact

GitHub: https://github.com/roy-elia
