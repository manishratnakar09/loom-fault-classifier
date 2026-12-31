# Loom Fault Classifier from Vibration Data

An AI-assisted predictive maintenance system that analyzes industrial loom vibration signals, extracts time- and frequency-domain features, classifies machine conditions using a Random Forest Classifier, and surfaces inspection recommendations through a FastAPI backend and responsive industrial web dashboard.

> **Important Notice (Synthetic Demonstration Data):** The bundled dataset (`data/vibration_dataset.csv`) and trained model (`models/loom_fault_model.joblib`) use **synthetic demonstration data**. Metrics shown in `reports/evaluation.txt` validate the software pipeline and **must not** be interpreted as real-world industrial loom diagnostic accuracy. All predictions are **AI-assisted indications**, not confirmed mechanical diagnoses.

## Key Features

- **4-Class Condition Classification**: `Normal`, `Bearing Fault`, `Imbalance`, and `Misalignment`.
- **Signal Preprocessing**: Missing-value interpolation, duplicate detection/removal, NaN/Inf and flatline rejection, DC detrending, optional Butterworth bandpass denoising, normalization, and window segmentation.
- **15 Extracted Features**:
  - *Time-domain (9)*: Mean, Standard Deviation, RMS, Peak Amplitude, Peak-to-Peak, Kurtosis, Skewness, Crest Factor, Zero Crossing Rate.
  - *Frequency-domain FFT (6)*: Dominant Frequency, Spectral Centroid, Spectral Energy, Spectral Entropy, Low-Band Energy Ratio (10–85 Hz), High-Band Energy Ratio (200–500 Hz).
- **Leakage-Free ML Pipeline**: `StratifiedGroupKFold` splitting grouped by recording `session_id`, `StandardScaler` + `RandomForestClassifier` inside a Scikit-learn `Pipeline`, hyperparameter tuning via `GridSearchCV`, and Joblib serialization.
- **FastAPI Backend**: Input validation via Pydantic, interactive OpenAPI docs at `/api/docs`, single-window prediction, CSV batch classification, health check, and evaluation metadata endpoints.
- **Responsive Industrial Dashboard**: Built with HTML5, CSS3, JavaScript, and Chart.js featuring waveform, FFT spectrum, probability distribution, RMS metric bar chart, preset demo signals, CSV upload, prediction history, and maintenance checklists.

## Project Structure

```text
loom-fault-classifier/
├── api/
│   ├── __init__.py
│   ├── health.py          # GET /api/health, GET /api/model-info
│   └── predict.py         # POST /api/predict, POST /api/predict-batch
├── src/
│   ├── __init__.py
│   ├── generate_dataset.py # Synthetic vibration dataset generator
│   ├── preprocessing.py   # Validation, cleaning, filtering, segmentation
│   ├── features.py        # Time-domain + FFT feature extraction
│   ├── train.py           # Leakage-free GridSearchCV Random Forest trainer
│   ├── evaluate.py        # Metrics JSON, evaluation.txt, confusion matrix PNG
│   └── predict.py         # Inference service & maintenance recommendations
├── data/
│   ├── vibration_dataset.csv  # 61,440 synthetic rows (240 segments x 256)
│   └── feature_dataset.csv    # 240 extracted feature vectors
├── models/
│   └── loom_fault_model.joblib
├── public/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── tests/
│   ├── __init__.py
│   ├── test_features.py
│   ├── test_model.py
│   └── test_api.py
├── reports/
│   ├── evaluation.txt
│   ├── metrics.json
│   └── confusion_matrix.png
├── app.py                 # FastAPI entrypoint (local + Vercel Python preset)
├── requirements.txt
├── vercel.json
├── .gitignore
├── README.md
├── LICENSE
└── DEPLOYMENT.md
```

## Quick Start (Local)

```bash
# 1. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Install runtime dependencies
pip install -r requirements.txt

# 3. (Optional) Regenerate synthetic dataset & retrain model
python -m src.generate_dataset
python -m src.train

# 4. Run the FastAPI server + dashboard
uvicorn app:app --reload --port 8000
```

Open `http://127.0.0.1:8000` for the dashboard and `http://127.0.0.1:8000/api/docs` for interactive Swagger API docs.

## Dataset Documentation

CSV schema required for training and batch upload:

| Column | Type | Description |
| :--- | :--- | :--- |
| `segment_id` | string | Window identifier (`CODE_SXX_WYY`, where `CODE_SXX` groups recording sessions) |
| `sample_index` | integer | Ordered sample position within the segment |
| `sampling_rate_hz` | float | Sensor sampling rate in Hz (synthetic dataset uses `1000.0`) |
| `vibration` | float | Measured vibration amplitude value |
| `machine_state` | string | Label (`Normal`, `Bearing Fault`, `Imbalance`, `Misalignment`) — optional for batch inference |

## Machine Learning Architecture & Evaluation

- **Model**: `Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(class_weight="balanced", random_state=42))])`
- **Leakage Prevention**: `StratifiedGroupKFold(n_splits=4)` grouped by `session_id` guarantees that adjacent windows from the same session never cross between training (36 sessions / 180 windows) and test (12 sessions / 60 windows) splits.
- **Tuning**: `GridSearchCV` over `n_estimators`, `max_depth`, and `min_samples_split` using `f1_macro`.
- **Synthetic Validation Result**: Accuracy `1.0000`, Macro F1 `1.0000`, CV Macro F1 `1.0000` (see `reports/evaluation.txt` and `reports/metrics.json`). **Note:** Real loom vibration data will have overlapping noise, variable yarn tension, and multi-fault coupling, so field performance must always be benchmarked on real labeled accelerometer recordings.

## API Documentation

### `GET /api/health`
Checks API availability and confirms that `models/loom_fault_model.joblib` is loaded.

### `GET /api/model-info`
Returns model metadata and evaluation metrics from `reports/metrics.json`.

### `POST /api/predict`
Request body:
```json
{
  "samples": [0.12, -0.34, 0.56, "... (16 to 100,000 finite floats) ..."],
  "sampling_rate_hz": 1000.0,
  "include_fft": true,
  "apply_denoise": false
}
```
Response includes: `predicted_class`, `confidence`, `class_probabilities`, `features`, `num_samples`, `preprocessing`, `spectrum`, `recommendation`, and `notice`.

### `POST /api/predict-batch`
Accepts `{ "csv_text": "...", "max_segments": 25 }`, runs schema validation and preprocessing, and returns per-segment predictions and cleaning stats.

## Automated Testing

```bash
pip install pytest httpx
python -m pytest -v
```

Covers preprocessing, feature extraction, invalid/flatline/short signals, missing model file handling, model output shape/probabilities, and all FastAPI endpoints. All **16 tests** pass cleanly.

## GitHub Upload & Vercel Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for step-by-step GitHub repository setup, Vercel FastAPI runtime configuration, live endpoint verification, and troubleshooting.

## Future Improvements

- Collect and validate against labeled industrial loom accelerometer datasets (e.g., tri-axial MEMS sensors at 2–10 kHz).
- Add envelope spectrum / Hilbert transform features for early-stage bearing inner/outer race fault frequencies.
- Support streaming MQTT/WebSocket ingestion and persistent time-series storage (PostgreSQL / InfluxDB).
- Implement drift monitoring and automated retraining workflows.
