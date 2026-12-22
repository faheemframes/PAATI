"""Baseline classifier: TF-IDF (word + char n-grams) + Logistic Regression.

Produces held-out test metrics, subset metrics (real UCI vs synthetic Indian-domain),
paraphrased robustness metrics, latency benchmarks, confusion matrices, and failure cases.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT / "data" / "splits"
ARTIFACTS_DIR = ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    out = {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "accuracy": float((preds == y_true).mean()),
        "confusion_matrix": cm.tolist(),  # [[tn, fp], [fn, tp]]
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }
    if len(set(y_true.tolist())) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, probs))
        out["pr_auc"] = float(average_precision_score(y_true, probs))
    else:
        out["roc_auc"] = None
        out["pr_auc"] = None
    return out


def benchmark_latency(model: Pipeline, texts: list[str], warmup: int = 20) -> dict:
    # Single-message inference latency (matches interactive API / Streamlit setting)
    for t in texts[:warmup]:
        model.predict_proba([t])
    times_ms = []
    for t in texts:
        t0 = time.perf_counter()
        model.predict_proba([t])
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms)
    return {
        "n_messages": int(len(texts)),
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "device": f"CPU ({platform.processor() or platform.machine()})",
    }


def extract_failures(df: pd.DataFrame, probs: np.ndarray, threshold: float = 0.5, limit: int = 20) -> list[dict]:
    preds = (probs >= threshold).astype(int)
    rows = []
    for i, row in df.iterrows():
        y = int(row["label"])
        p = int(preds[i])
        if y != p:
            rows.append({
                "text": row["text"],
                "true_label": y,
                "pred_label": p,
                "scam_prob": round(float(probs[i]), 4),
                "source": row["source"],
                "error_type": "false_positive" if p == 1 else "false_negative",
                "tag": row.get("style") if "style" in df.columns else row.get("scam_type"),
            })
    # Sort most confident mistakes first (highest learning value for error analysis!)
    rows.sort(key=lambda r: abs(r["scam_prob"] - r["true_label"]), reverse=True)
    return rows[:limit]


def build_pipeline() -> Pipeline:
    return Pipeline([
        (
            "features",
            FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True, min_df=2)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=15000, sublinear_tf=True, min_df=3)),
            ]),
        ),
        ("clf", LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced", random_state=42)),
    ])


def main() -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(SPLITS_DIR / "train.csv")
    val_df = pd.read_csv(SPLITS_DIR / "val.csv")
    test_df = pd.read_csv(SPLITS_DIR / "test.csv")
    robust_df = pd.read_csv(SPLITS_DIR / "robustness.csv")

    t0 = time.perf_counter()
    pipe = build_pipeline()
    pipe.fit(train_df["text"].tolist(), train_df["label"].values)
    train_seconds = time.perf_counter() - t0

    # Tune probability threshold strictly on validation set (never test!)
    val_probs = pipe.predict_proba(val_df["text"].tolist())[:, 1]
    best_thresh, best_val_f1 = 0.5, -1.0
    for th in np.linspace(0.25, 0.75, 51):
        score = f1_score(val_df["label"].values, (val_probs >= th).astype(int), zero_division=0)
        if score > best_val_f1:
            best_val_f1 = score
            best_thresh = float(th)

    # Also report default 0.50 threshold for apples-to-apples transparency.
    test_probs = pipe.predict_proba(test_df["text"].tolist())[:, 1]
    robust_probs = pipe.predict_proba(robust_df["text"].tolist())[:, 1]

    uci_mask = (test_df["source"] == "uci_real").values
    synth_mask = (~uci_mask)

    test_metrics_05 = compute_metrics(test_df["label"].values, test_probs, threshold=0.5)
    test_metrics_tuned = compute_metrics(test_df["label"].values, test_probs, threshold=best_thresh)
    robust_metrics_05 = compute_metrics(robust_df["label"].values, robust_probs, threshold=0.5)
    robust_metrics_tuned = compute_metrics(robust_df["label"].values, robust_probs, threshold=best_thresh)

    latency = benchmark_latency(pipe, test_df["text"].tolist()[:300])

    # Top lexical weights (interpretability for error analysis!)
    word_vec = pipe.named_steps["features"].transformer_list[0][1]
    char_vec = pipe.named_steps["features"].transformer_list[1][1]
    feature_names = list(word_vec.get_feature_names_out()) + [f"char:{c}" for c in char_vec.get_feature_names_out()]
    coefs = pipe.named_steps["clf"].coef_[0]
    top_scam_idx = np.argsort(coefs)[-15:][::-1]
    top_ham_idx = np.argsort(coefs)[:15]

    joblib.dump(pipe, MODELS_DIR / "tfidf_logreg.joblib")

    report = {
        "model": "TF-IDF (word 1-2 + char 3-5) + LogisticRegression (balanced)",
        "train_seconds": round(train_seconds, 3),
        "val_metrics_05": compute_metrics(val_df["label"].values, val_probs, threshold=0.5),
        "tuned_threshold": round(best_thresh, 3),
        "val_f1_at_tuned_threshold": round(float(best_val_f1), 4),
        "test_overall": test_metrics_05,
        "test_overall_tuned": test_metrics_tuned,
        "test_uci_real": compute_metrics(test_df.loc[uci_mask, "label"].values, test_probs[uci_mask], threshold=0.5),
        "test_synthetic_domain": compute_metrics(test_df.loc[synth_mask, "label"].values, test_probs[synth_mask], threshold=0.5),
        "robustness_paraphrased": robust_metrics_05,
        "robustness_paraphrased_tuned": robust_metrics_tuned,
        "robustness_drop_f1": round(test_metrics_05["f1"] - robust_metrics_05["f1"], 4),
        "robustness_drop_recall": round(test_metrics_05["recall"] - robust_metrics_05["recall"], 4),
        "latency_single_msg": latency,
        "top_scam_features": [{"feature": feature_names[i], "weight": round(float(coefs[i]), 3)} for i in top_scam_idx],
        "top_legit_features": [{"feature": feature_names[i], "weight": round(float(coefs[i]), 3)} for i in top_ham_idx],
        "test_failures": extract_failures(test_df, test_probs, threshold=0.5, limit=25),
        "robustness_failures": extract_failures(robust_df, robust_probs, threshold=0.5, limit=25),
    }

    # Save per-row predictions for downstream comparison plots & McNemar test
    pd.DataFrame({"prob": test_probs, "label": test_df["label"], "source": test_df["source"]}).to_csv(
        ARTIFACTS_DIR / "baseline_test_preds.csv", index=False
    )
    pd.DataFrame({"prob": robust_probs, "label": robust_df["label"], "source": robust_df["source"]}).to_csv(
        ARTIFACTS_DIR / "baseline_robust_preds.csv", index=False
    )
    (ARTIFACTS_DIR / "baseline_metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "test_overall": report["test_overall"],
        "test_uci_real": report["test_uci_real"],
        "test_synthetic_domain": report["test_synthetic_domain"],
        "robustness_paraphrased": report["robustness_paraphrased"],
        "f1_drop": report["robustness_drop_f1"],
        "recall_drop": report["robustness_drop_recall"],
        "latency_ms_p50": report["latency_single_msg"]["p50_ms"],
    }, indent=2))
    return report


if __name__ == "__main__":
    main()
