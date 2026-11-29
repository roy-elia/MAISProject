# MAISProject handoff

Last updated: 2026-11-29. Pull requests 12 to 15 are merged.

## Goal and status

Retrain the year regressor. The full run passed the gate. Its weights replace
the served ones (pull request 15, merged 2026-11-29).

## Why

The old regressor was trained on 2,280 comments (the first 10 rows of each
monthly CSV, `max_samples_per_month=10`) for 3 epochs. Validation MAE 4.27 years,
R² 0.15. In 418 live predictions on 2026-11-27 none exceeded 10.34, so no year
after 2016 was shown. The live API reproduced the checkpoint's validation scores,
so serving and label scaling are not the cause.

## What changed

- `backend/core/regression_data.py` (new): undoes dump formatting that revealed
  the year (carriage returns, HTML escapes); drops deleted, removed, empty and
  self-declared bot comments; random sample; one copy of a repeated comment per year; month 3 held
  out for validation, month 9 for test.
- `backend/training/train_regressor.py`: 40,000 train rows per year, per-batch
  padding, output bias starts at the label mean, evaluates every 2,000 steps and
  at the last step, saves the model before evaluating, `--resume`, TF-IDF
  baseline gate, writes under `output/` by default.
- `backend/training/export_fp16.py` (new): the served half-precision copy.
- `scripts/train_all.sh`, `backend/README.md`: new commands.
- The classifiers and `backend/core/dataset.py` are unchanged.

## Verification

- Real data, no training: 760,000 train / 9,500 val / 9,500 test, all 19 years
  full, about 1 minute. No same-year comment is shared between splits.
- Mean 42 tokens per comment, 2% truncated at 256; batches pad to about 45.
- Tests (tiny random models, `Trainer.train` replaced) are kept outside the repo;
  the repo has no test folder.
- Real training steps with a tiny random model on a CPU: a run stopped mid-way
  and resumed ended with the same weights as an uninterrupted one, and its fp16
  copy loaded in `backend/core/predict.py`.
- TF-IDF baseline on the full 760,000 rows: test MAE 3.61, peak 3.7 GB, about
  6 minutes on a laptop. This is the figure the full run has to beat.
- Not verified: training `roberta-base`, GPU memory, run time, a real multi-GPU run.

## Trial run (2026-11-28, Colab T4, 100,700 rows, 2 epochs, 13 min training)

- Validation MAE 3.20. Test MAE 3.24 against 3.79 for the TF-IDF baseline fitted
  on the same rows: gate passed. Highest test score 16.35 (about 2022).
- The script first reported test MAE 5.54 and failed the gate. With
  `group_by_length`, `Trainer.predict` regroups rows by length and does not put
  them back, so scores were matched to the wrong comments (examples too).
  Fixed with `predict_in_order`; the saved trial model was re-scored in order.
  Tests had missed it because the stand-in models gave nearly identical scores.
- The trial model exists only in that Colab session.

## Full run (2026-11-29, Colab T4, commit cdf225c)

- 760,000 train rows, 2 epochs (not 3, to fit the session limit), about 2 h.
- Test MAE 3.08 against 3.61 for TF-IDF and 4.74 for a constant guess: gate
  passed. RMSE 4.02, R² 0.46, within 2 years 43%.
- Weakest on 2023 (MAE 4.21) and 2024 (4.78). Highest test score 17.11, which
  rounds to 2023.
- Saved in the owner's Google Drive, `mais-retrain/full/`: `metrics.json`,
  `final/` (499 MB), `fp16/` (249 MB).

## Live (2026-11-29)

- The API serves the new model (commit `a078d8a`), checked at 13:53 EST.
- 95 test comments: all answered, within 0.008 years of the same weights run
  locally, average error 3.09. Median response 2.2 s, slowest 14.2 s.
- The website's `/api/predict` route returned the same three example answers.

## Deploying

- Merging does **not** update the API. In Render, open `MAISProject` and use
  **Manual Deploy → Deploy latest commit** (about 10 minutes on 2026-11-29).
  Auto-Deploy reads "On Commit" but started nothing for pull requests 10 to 15's
  merges; the cause is not known.
- Vercel deploys the frontend on merge.

## Next step

None. Pull request 16 updates the website and docs to the new model's figures.
The open points below are the owner's decisions.

## Open points

- The chart images in `frontend/public/` do not come from this model (or the old
  one). The live page does not show them. Redrawing or removing them is the
  owner's decision.
- `reddit_year_model_regressor/checkpoint-456` and `checkpoint-684` belong to the
  old model (about 1 GB in Git LFS). Removing them is the owner's decision.
- The CSVs hold only each month's first 20,000 comments (minutes of data in
  recent years). Resampling the raw dumps (2.23 TB compressed) is a separate
  decision.
