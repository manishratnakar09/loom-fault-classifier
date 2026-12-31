# Deployment Guide — GitHub & Vercel

This guide walks through publishing **Loom Fault Classifier** to GitHub and deploying the FastAPI backend + static industrial dashboard to Vercel.

## Why FastAPI (Not Streamlit) on Vercel?

Vercel's Python runtime natively supports **ASGI/WSGI frameworks** including FastAPI, Flask, and Django via serverless functions. Streamlit requires a persistent stateful WebSocket server and does **not** run natively as a Vercel serverless function.

By placing a FastAPI instance named `app` inside `app.py` at the repository root and listing `fastapi` in `requirements.txt`, Vercel automatically selects the **FastAPI framework preset** and serves both:
- API routes (`/api/health`, `/api/model-info`, `/api/predict`, `/api/predict-batch`, `/api/docs`)
- Frontend static assets mounted from `public/` at `/`

## 1. Upload Project to GitHub

```bash
cd loom-fault-classifier
git init
git add .
git commit -m "Initial commit: Loom Fault Classifier ML system"
git branch -M main
git remote add origin https://github.com/<your-username>/loom-fault-classifier.git
git push -u origin main
```

Verify that `models/loom_fault_model.joblib`, `data/feature_dataset.csv`, `reports/metrics.json`, `vercel.json`, and `requirements.txt` are committed to GitHub.

## 2. Configure Vercel (`vercel.json`)

This project ships with a verified `vercel.json`:

```json
{
  "$schema": "https://openapi.vercel.sh/vercel.json",
  "functions": {
    "app.py": {
      "maxDuration": 30,
      "excludeFiles": "{tests/**,data/vibration_dataset.csv,reports/confusion_matrix.png,*.pptx,*.md}"
    }
  }
}
```

- `excludeFiles` keeps the serverless bundle lean by excluding tests, docs, presentation files, and the raw 61k-row synthetic CSV (the runtime only needs `models/loom_fault_model.joblib`, `reports/metrics.json`, `src/`, `api/`, and `public/`).
- No hardcoded secrets or API keys are required.

## 3. Deploy via Vercel Dashboard (Automatic GitHub Integration)

1. Sign in to [vercel.com](https://vercel.com) with your GitHub account.
2. Click **Add New → Project**.
3. Import your `loom-fault-classifier` repository.
4. Keep **Root Directory** as `./`. Vercel auto-detects the **FastAPI** framework preset.
5. (Optional) Add environment variables under **Settings → Environment Variables** if you later add external logging or databases.
6. Click **Deploy**.

Every push to `main` triggers an automatic production deployment; pull requests and feature branches automatically generate Preview URLs.

## 4. Test Deployed Endpoints

Replace `<your-app>.vercel.app` with your live Vercel URL:

```bash
# Health check
curl https://<your-app>.vercel.app/api/health

# Evaluation metadata
curl https://<your-app>.vercel.app/api/model-info

# Prediction test
curl -X POST https://<your-app>.vercel.app/api/predict \
  -H "Content-Type: application/json" \
  -d '{"samples": [0.1,0.5,0.8,0.4,-0.2,-0.7,-0.9,-0.4,0.1,0.6,0.9,0.5,-0.1,-0.6,-0.8,-0.3,0.2,0.7,0.8,0.4], "sampling_rate_hz": 1000}'
```

Expected: HTTP `200` with JSON containing `predicted_class`, `confidence`, `class_probabilities`, `features`, `num_samples`, `recommendation`, and `notice`.

## 5. Troubleshooting

| Issue | Likely Cause | Fix |
| :--- | :--- | :--- |
| `503 Model artifact not found` | `models/loom_fault_model.joblib` was not committed or was excluded | Verify the `.joblib` file is tracked in Git and not matched by `excludeFiles`. |
| Bundle size limit error | Heavy dev packages or unneeded assets included | Ensure `pytest`/`httpx` stay out of `requirements.txt` and keep `excludeFiles` in `vercel.json`. |
| `404` on `/api/predict` | `app.py` missing top-level `app` variable | Confirm `app = FastAPI(...)` is defined at module scope in `app.py`. |
| Static assets not loading | Wrong `public/` path | Confirm `public/index.html`, `style.css`, and `script.js` are in project root `public/`. |
| Cold start takes ~2–4s | First load of NumPy/SciPy/Scikit-learn | Expected on serverless cold start; subsequent warm requests respond rapidly. |
| SciPy/Scikit-learn import mismatch | Joblib pickle version mismatch | Retrain `models/loom_fault_model.joblib` locally with the same Python/Scikit-learn major version installed on Vercel. |
