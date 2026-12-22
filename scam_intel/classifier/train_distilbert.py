"""Fine-tune distilbert-base-uncased (PyTorch + Hugging Face Transformers) for scam
vs. legitimate message detection.

Auto-selects CUDA -> Apple MPS -> CPU. Logs per-step/per-epoch loss curves,
evaluates on held-out test set (overall, UCI-real, and synthetic Indian-domain subsets),
tests robustness on LLM-paraphrased scams + hard negatives, and benchmarks single-message
inference latency.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT / "data" / "splits"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_OUT = ARTIFACTS_DIR / "models" / "distilbert_scam"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MessageDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int = 160):
        self.encodings = tokenizer(
            texts, truncation=True, max_length=max_len, padding="max_length", return_tensors="pt"
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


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
        "confusion_matrix": cm.tolist(),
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


@torch.no_grad()
def predict_probs(model, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, float]:
    model.eval()
    all_probs = []
    total_loss = 0.0
    n_batches = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        total_loss += float(outputs.loss.item())
        n_batches += 1
        probs = torch.softmax(outputs.logits, dim=-1)[:, 1].detach().cpu().numpy()
        all_probs.append(probs)
    return np.concatenate(all_probs), total_loss / max(n_batches, 1)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def benchmark_latency(model, tokenizer, texts: list[str], device: torch.device, max_len: int = 160, warmup: int = 10) -> dict:
    model.eval()
    for t in texts[:warmup]:
        enc = tokenizer(t, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        _ = model(**enc)
        _sync(device)

    times_ms = []
    for t in texts:
        t0 = time.perf_counter()
        enc = tokenizer(t, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        _ = model(**enc)
        _sync(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms)
    return {
        "n_messages": int(len(texts)),
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "device": f"{device.type.upper()} ({platform.processor() or platform.machine()})",
    }


def extract_failures(df: pd.DataFrame, probs: np.ndarray, threshold: float = 0.5, limit: int = 25) -> list[dict]:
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
    rows.sort(key=lambda r: abs(r["scam_prob"] - r["true_label"]), reverse=True)
    return rows[:limit]


def train(
    model_name: str = "distilbert-base-uncased",
    epochs: int = 4,
    batch_size: int = 32,
    lr: float = 2e-5,
    max_len: int = 160,
    seed: int = 42,
    weight_decay: float = 0.01,
) -> dict:
    set_seed(seed)
    device = select_device()
    print(f"Training {model_name} on device={device} (epochs={epochs}, bs={batch_size}, lr={lr}, max_len={max_len})")

    MODEL_OUT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(SPLITS_DIR / "train.csv")
    val_df = pd.read_csv(SPLITS_DIR / "val.csv")
    test_df = pd.read_csv(SPLITS_DIR / "test.csv")
    robust_df = pd.read_csv(SPLITS_DIR / "robustness.csv")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "legitimate", 1: "scam"},
        label2id={"legitimate": 0, "scam": 1},
    ).to(device)

    train_ds = MessageDataset(train_df["text"].tolist(), train_df["label"].tolist(), tokenizer, max_len)
    val_ds = MessageDataset(val_df["text"].tolist(), val_df["label"].tolist(), tokenizer, max_len)
    test_ds = MessageDataset(test_df["text"].tolist(), test_df["label"].tolist(), tokenizer, max_len)
    robust_ds = MessageDataset(robust_df["text"].tolist(), robust_df["label"].tolist(), tokenizer, max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    robust_loader = DataLoader(robust_ds, batch_size=64, shuffle=False)

    # Mild class weighting to handle UCI SMS imbalance (~87% ham vs ~13% spam) without collapsing precision
    counts = train_df["label"].value_counts().sort_index()
    total = float(counts.sum())
    weights = torch.tensor([total / (2.0 * counts[0]), total / (2.0 * counts[1])], dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=math.ceil(0.1 * total_steps), num_training_steps=total_steps
    )

    history_steps = []
    history_epochs = []
    best_val_f1 = -1.0
    best_epoch = 0
    global_step = 0
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch_idx, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            loss_val = float(loss.item())
            running_loss += loss_val
            global_step += 1
            if global_step % 15 == 0 or batch_idx == len(train_loader):
                history_steps.append({
                    "step": global_step,
                    "epoch": epoch + batch_idx / len(train_loader) - 1,
                    "train_loss": round(loss_val, 5),
                    "lr": float(scheduler.get_last_lr()[0]),
                })

        train_loss = running_loss / len(train_loader)
        val_probs, val_loss = predict_probs(model, val_loader, device)
        val_metrics = compute_metrics(val_df["label"].values, val_probs, threshold=0.5)
        epoch_rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_precision": round(val_metrics["precision"], 4),
            "val_recall": round(val_metrics["recall"], 4),
            "val_f1": round(val_metrics["f1"], 4),
            "val_roc_auc": round(val_metrics["roc_auc"], 4) if val_metrics["roc_auc"] is not None else None,
        }
        history_epochs.append(epoch_rec)
        print(f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_f1={val_metrics['f1']:.4f} val_p={val_metrics['precision']:.4f} val_r={val_metrics['recall']:.4f}")

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_epoch = epoch
            model.save_pretrained(MODEL_OUT)
            tokenizer.save_pretrained(MODEL_OUT)

    train_seconds = time.perf_counter() - t_start

    # Reload best checkpoint (selected on validation F1 only!)
    best_model = AutoModelForSequenceClassification.from_pretrained(MODEL_OUT).to(device)
    val_probs, _ = predict_probs(best_model, val_loader, device)

    # Also tune threshold on validation set
    best_thresh, best_th_f1 = 0.5, -1.0
    for th in np.linspace(0.20, 0.80, 61):
        score = f1_score(val_df["label"].values, (val_probs >= th).astype(int), zero_division=0)
        if score > best_th_f1:
            best_th_f1 = score
            best_thresh = float(th)

    test_probs, _ = predict_probs(best_model, test_loader, device)
    robust_probs, _ = predict_probs(best_model, robust_loader, device)

    uci_mask = (test_df["source"] == "uci_real").values
    synth_mask = ~uci_mask

    test_metrics_05 = compute_metrics(test_df["label"].values, test_probs, threshold=0.5)
    test_metrics_tuned = compute_metrics(test_df["label"].values, test_probs, threshold=best_thresh)
    robust_metrics_05 = compute_metrics(robust_df["label"].values, robust_probs, threshold=0.5)
    robust_metrics_tuned = compute_metrics(robust_df["label"].values, robust_probs, threshold=best_thresh)

    # Benchmark inference latency on the training device AND CPU for real-world deployment clarity
    sample_texts = test_df["text"].tolist()[:200]
    latency_device = benchmark_latency(best_model, tokenizer, sample_texts, device=device, max_len=max_len)
    if device.type != "cpu":
        cpu_model = best_model.to("cpu")
        latency_cpu = benchmark_latency(cpu_model, tokenizer, sample_texts[:100], device=torch.device("cpu"), max_len=max_len, warmup=5)
    else:
        latency_cpu = latency_device

    report = {
        "model": model_name,
        "hyperparams": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "max_len": max_len,
            "weight_decay": weight_decay,
            "class_weights": [round(float(weights[0].item()), 4), round(float(weights[1].item()), 4)],
            "seed": seed,
        },
        "device_trained": f"{device.type.upper()} ({platform.processor() or platform.machine()})",
        "train_seconds": round(train_seconds, 2),
        "best_epoch": best_epoch,
        "best_val_f1_05": round(float(best_val_f1), 4),
        "tuned_threshold": round(best_thresh, 3),
        "val_f1_at_tuned_threshold": round(float(best_th_f1), 4),
        "history_epochs": history_epochs,
        "history_steps": history_steps,
        "test_overall": test_metrics_05,
        "test_overall_tuned": test_metrics_tuned,
        "test_uci_real": compute_metrics(test_df.loc[uci_mask, "label"].values, test_probs[uci_mask], threshold=0.5),
        "test_synthetic_domain": compute_metrics(test_df.loc[synth_mask, "label"].values, test_probs[synth_mask], threshold=0.5),
        "robustness_paraphrased": robust_metrics_05,
        "robustness_paraphrased_tuned": robust_metrics_tuned,
        "robustness_drop_f1": round(test_metrics_05["f1"] - robust_metrics_05["f1"], 4),
        "robustness_drop_recall": round(test_metrics_05["recall"] - robust_metrics_05["recall"], 4),
        "latency_single_msg": latency_device,
        "latency_cpu_single_msg": latency_cpu,
        "test_failures": extract_failures(test_df, test_probs, threshold=0.5, limit=25),
        "robustness_failures": extract_failures(robust_df, robust_probs, threshold=0.5, limit=25),
    }

    pd.DataFrame({"prob": test_probs, "label": test_df["label"], "source": test_df["source"]}).to_csv(
        ARTIFACTS_DIR / "distilbert_test_preds.csv", index=False
    )
    pd.DataFrame({"prob": robust_probs, "label": robust_df["label"], "source": robust_df["source"]}).to_csv(
        ARTIFACTS_DIR / "distilbert_robust_preds.csv", index=False
    )
    (ARTIFACTS_DIR / "distilbert_metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "best_epoch": best_epoch,
        "train_seconds": report["train_seconds"],
        "test_overall": report["test_overall"],
        "test_uci_real": report["test_uci_real"],
        "test_synthetic_domain": report["test_synthetic_domain"],
        "robustness_paraphrased": report["robustness_paraphrased"],
        "f1_drop": report["robustness_drop_f1"],
        "recall_drop": report["robustness_drop_recall"],
        "latency_device_p50_ms": report["latency_single_msg"]["p50_ms"],
        "latency_cpu_p50_ms": report["latency_cpu_single_msg"]["p50_ms"],
    }, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, max_len=args.max_len, seed=args.seed)


if __name__ == "__main__":
    main()
