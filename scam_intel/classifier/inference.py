"""Unified scam-message inference helper for Streamlit and tests."""

from __future__ import annotations

import time
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "artifacts" / "models"
BASELINE_PATH = MODELS_DIR / "tfidf_logreg.joblib"
DISTILBERT_DIR = MODELS_DIR / "distilbert_scam"


class ScamClassifierService:
    def __init__(self) -> None:
        self.baseline = joblib.load(BASELINE_PATH) if BASELINE_PATH.exists() else None
        self.tokenizer = None
        self.model = None
        self.device = None
        self._load_distilbert()

    def _load_distilbert(self) -> None:
        if not DISTILBERT_DIR.exists():
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            device = (
                torch.device("cuda")
                if torch.cuda.is_available()
                else torch.device("mps")
                if torch.backends.mps.is_available()
                else torch.device("cpu")
            )
            self.tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_DIR)
            self.model = AutoModelForSequenceClassification.from_pretrained(DISTILBERT_DIR).to(device)
            self.model.eval()
            self.device = device
        except Exception:
            self.tokenizer = None
            self.model = None
            self.device = None

    def predict(self, text: str, threshold: float = 0.5) -> dict:
        result: dict = {"text": text, "threshold": threshold}
        if self.baseline is not None:
            t0 = time.perf_counter()
            prob = float(self.baseline.predict_proba([text])[0, 1])
            ms = (time.perf_counter() - t0) * 1000.0
            result["baseline"] = {
                "model": "TF-IDF + LogReg",
                "scam_prob": prob,
                "label": "SCAM" if prob >= threshold else "LEGITIMATE",
                "latency_ms": round(ms, 2),
            }
        if self.model is not None and self.tokenizer is not None:
            import torch

            t0 = time.perf_counter()
            enc = self.tokenizer(text, truncation=True, max_length=160, return_tensors="pt").to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits
                prob = float(torch.softmax(logits, dim=-1)[0, 1].item())
            if self.device.type == "mps":
                torch.mps.synchronize()
            elif self.device.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            result["distilbert"] = {
                "model": f"DistilBERT ({self.device.type.upper()})",
                "scam_prob": prob,
                "label": "SCAM" if prob >= threshold else "LEGITIMATE",
                "latency_ms": round(ms, 2),
            }
        return result
