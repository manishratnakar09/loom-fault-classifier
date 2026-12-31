"""Model evaluation utilities and report generation for Loom Fault Classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    classes: List[str],
    cv_score: float | None = None,
    best_params: Dict[str, Any] | None = None,
    train_sessions: int | None = None,
    test_sessions: int | None = None,
    train_windows: int | None = None,
    test_windows: int | None = None,
) -> Dict[str, Any]:
    """Compute classification metrics and confusion matrix on held-out data."""
    y_pred = model.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=classes)
    report_dict = classification_report(
        y_test, y_pred, labels=classes, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_test, y_pred, labels=classes, digits=4, zero_division=0
    )

    metrics: Dict[str, Any] = {
        "data_source": "synthetic_demonstration_data",
        "disclaimer": (
            "These metrics reflect performance on synthetic demonstration data "
            "generated for software validation and do not represent real-world "
            "industrial loom diagnostic accuracy."
        ),
        "classes": classes,
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "macro_f1": round(f1_macro, 4),
        "weighted_f1": round(f1_weighted, 4),
        "cv_f1_macro": round(cv_score, 4) if cv_score is not None else None,
        "best_params": best_params or {},
        "split_info": {
            "method": "StratifiedGroupKFold (grouped by session_id)",
            "train_sessions": train_sessions,
            "test_sessions": test_sessions,
            "train_windows": train_windows,
            "test_windows": test_windows,
        },
        "confusion_matrix": cm.tolist(),
        "per_class": {
            cls: {
                "precision": round(float(report_dict[cls]["precision"]), 4),
                "recall": round(float(report_dict[cls]["recall"]), 4),
                "f1_score": round(float(report_dict[cls]["f1-score"]), 4),
                "support": int(report_dict[cls]["support"]),
            }
            for cls in classes
            if cls in report_dict
        },
        "classification_report_text": report_text,
    }
    return metrics


def save_confusion_matrix_plot(
    cm: List[List[int]],
    classes: List[str],
    output_path: Path,
) -> None:
    """Save a crisp Matplotlib confusion matrix PNG."""
    matrix = np.asarray(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=150)
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="Actual Condition",
        xlabel="Predicted Condition",
        title="Confusion Matrix (Synthetic Held-Out Sessions)",
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")

    thresh = matrix.max() / 2.0 if matrix.size else 0.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                format(matrix[i, j], "d"),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > thresh else "#0f172a",
                fontweight="bold",
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def save_evaluation_reports(
    metrics: Dict[str, Any],
    reports_dir: Path,
) -> None:
    """Persist ``metrics.json``, ``evaluation.txt``, and confusion matrix PNG."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    json_payload = {
        k: v for k, v in metrics.items() if k != "classification_report_text"
    }
    (reports_dir / "metrics.json").write_text(
        json.dumps(json_payload, indent=2), encoding="utf-8"
    )

    split = metrics.get("split_info", {})
    lines = [
        "============================================================",
        "  LOOM FAULT CLASSIFIER — MODEL EVALUATION REPORT",
        "============================================================",
        "",
        "IMPORTANT NOTICE:",
        metrics["disclaimer"],
        "",
        "Split Strategy:",
        f"  Method         : {split.get('method')}",
        f"  Train Sessions : {split.get('train_sessions')}",
        f"  Test Sessions  : {split.get('test_sessions')}",
        f"  Train Windows  : {split.get('train_windows')}",
        f"  Test Windows   : {split.get('test_windows')}",
        "",
        "Best Hyperparameters:",
        f"  {json.dumps(metrics.get('best_params', {}))}",
        "",
        "Overall Metrics:",
        f"  Accuracy        : {metrics['accuracy']:.4f}",
        f"  Precision (mac) : {metrics['precision_macro']:.4f}",
        f"  Recall (mac)    : {metrics['recall_macro']:.4f}",
        f"  F1-Score (mac)  : {metrics['macro_f1']:.4f}",
        f"  F1-Score (wtd)  : {metrics['weighted_f1']:.4f}",
        f"  CV F1 (macro)   : {metrics.get('cv_f1_macro')}",
        "",
        "Per-Class Classification Report:",
        metrics.get("classification_report_text", ""),
        "Confusion Matrix (rows=actual, cols=predicted):",
        f"  Labels: {metrics['classes']}",
    ]
    for label, row in zip(metrics["classes"], metrics["confusion_matrix"]):
        lines.append(f"  {label:<15}: {row}")

    lines.append("")
    (reports_dir / "evaluation.txt").write_text("\n".join(lines), encoding="utf-8")

    save_confusion_matrix_plot(
        cm=metrics["confusion_matrix"],
        classes=metrics["classes"],
        output_path=reports_dir / "confusion_matrix.png",
    )


if __name__ == "__main__":
    import joblib
    from src.train import MODEL_PATH, load_or_build_feature_dataset, split_by_session

    artifact = joblib.load(MODEL_PATH)
    df = load_or_build_feature_dataset()
    _, test_df = split_by_session(df, n_splits=4)
    feat_cols = artifact["feature_names"]
    m = evaluate_model(
        model=artifact["model"],
        X_test=test_df[feat_cols].to_numpy(dtype=float),
        y_test=test_df["machine_state"].to_numpy(),
        classes=artifact["classes"],
        cv_score=artifact.get("metrics_summary", {}).get("cv_f1_macro"),
        best_params=artifact.get("best_params"),
        train_windows=len(df) - len(test_df),
        test_windows=len(test_df),
    )
    save_evaluation_reports(m, Path(__file__).resolve().parent.parent / "reports")
    print(f"Evaluation reports saved. Test Accuracy: {m['accuracy']:.4f}")
