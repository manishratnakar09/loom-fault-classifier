"""Training pipeline for the Loom Fault Classifier (Random Forest).

Uses session-grouped stratified splitting (``StratifiedGroupKFold``) to ensure
that windows from the same loom recording session never appear in both train and
test sets, preventing data leakage.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluate import evaluate_model, save_evaluation_reports
from src.features import ALL_FEATURES, extract_features_from_dataframe
from src.preprocessing import validate_and_clean_dataframe

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

MODEL_PATH = MODELS_DIR / "loom_fault_model.joblib"
RAW_DATA_PATH = DATA_DIR / "vibration_dataset.csv"
FEATURE_DATA_PATH = DATA_DIR / "feature_dataset.csv"
RANDOM_STATE = 42


def load_or_build_feature_dataset() -> pd.DataFrame:
    """Load precomputed feature CSV or extract features from raw vibration CSV."""
    if FEATURE_DATA_PATH.exists():
        return pd.read_csv(FEATURE_DATA_PATH)

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Neither {FEATURE_DATA_PATH} nor {RAW_DATA_PATH} exists. "
            "Run `python -m src.generate_dataset` first."
        )

    raw_df = pd.read_csv(RAW_DATA_PATH)
    cleaned_df, _ = validate_and_clean_dataframe(raw_df, require_labels=True)
    feat_df = extract_features_from_dataframe(cleaned_df, include_fft=True)
    feat_df.to_csv(FEATURE_DATA_PATH, index=False)
    return feat_df


def split_by_session(
    df: pd.DataFrame,
    n_splits: int = 4,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Perform a leakage-free stratified group train/test split by session_id."""
    if "session_id" not in df.columns:
        raise ValueError("Feature dataset must include a 'session_id' column.")

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    y = df["machine_state"].to_numpy()
    groups = df["session_id"].to_numpy()

    train_idx, test_idx = next(sgkf.split(df, y, groups))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    return train_df, test_df


def train_model(
    df: pd.DataFrame | None = None,
    model_path: Path = MODEL_PATH,
    save_reports: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train, tune, evaluate, and serialize the Random Forest fault classifier."""
    if df is None:
        df = load_or_build_feature_dataset()

    feature_cols = [c for c in ALL_FEATURES if c in df.columns]
    if not feature_cols:
        raise ValueError("No valid feature columns found in dataset.")

    train_df, test_df = split_by_session(df, n_splits=4)

    X_train = train_df[feature_cols].to_numpy(dtype=np.float64)
    y_train = train_df["machine_state"].to_numpy()
    g_train = train_df["session_id"].to_numpy()

    X_test = test_df[feature_cols].to_numpy(dtype=np.float64)
    y_test = test_df["machine_state"].to_numpy()

    # Double-check zero session overlap between train and test
    overlap = set(train_df["session_id"]).intersection(set(test_df["session_id"]))
    if overlap:
        raise RuntimeError(f"Data leakage detected! Overlapping sessions: {overlap}")

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )

    param_grid = {
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [None, 8, 14],
        "clf__min_samples_split": [2, 4],
    }

    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train, groups=g_train)
    best_model: Pipeline = search.best_estimator_

    classes = sorted(df["machine_state"].unique().tolist())
    metrics = evaluate_model(
        model=best_model,
        X_test=X_test,
        y_test=y_test,
        classes=classes,
        cv_score=float(search.best_score_),
        best_params=search.best_params_,
        train_sessions=int(train_df["session_id"].nunique()),
        test_sessions=int(test_df["session_id"].nunique()),
        train_windows=int(len(train_df)),
        test_windows=int(len(test_df)),
    )

    artifact = {
        "model": best_model,
        "feature_names": feature_cols,
        "classes": list(best_model.classes_),
        "include_fft": any(
            f in feature_cols for f in ("dominant_frequency_hz", "spectral_centroid_hz")
        ),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": "synthetic_demonstration_data",
        "metrics_summary": {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "cv_f1_macro": metrics["cv_f1_macro"],
        },
        "best_params": search.best_params_,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path, compress=3)

    if save_reports:
        save_evaluation_reports(metrics, reports_dir=REPORTS_DIR)

    return artifact, metrics


if __name__ == "__main__":
    artifact, metrics = train_model()
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Best params: {json.dumps(artifact['best_params'])}")
    print(
        f"Test Accuracy: {metrics['accuracy']:.4f} | "
        f"Macro F1: {metrics['macro_f1']:.4f} | "
        f"CV Macro F1: {metrics['cv_f1_macro']:.4f}"
    )
    print(
        "NOTE: Metrics are computed on synthetic demonstration data, "
        "not real industrial loom sensor recordings."
    )
