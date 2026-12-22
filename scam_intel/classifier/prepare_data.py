"""Download UCI SMS Spam Collection, merge clearly-labeled synthetic Paatti data,
deduplicate, check zero leakage against the robustness set, and create stratified
70/15/15 train/val/test splits.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"

UCI_URLS = [
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
]
RANDOM_SEED = 42


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def download_uci_sms() -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = RAW_DIR / "SMSSpamCollection"
    if target.exists() and target.stat().st_size > 100_000:
        return target

    last_err: Exception | None = None
    for url in UCI_URLS:
        try:
            print(f"Downloading UCI SMS Spam Collection from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw_bytes = resp.read()
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                member = next(n for n in zf.namelist() if n.endswith("SMSSpamCollection"))
                content = zf.read(member)
            target.write_bytes(content)
            sha = hashlib.sha256(content).hexdigest()
            (RAW_DIR / "SMSSpamCollection.sha256").write_text(f"{sha}  SMSSpamCollection\n")
            print(f"Saved {target} ({len(content)} bytes, sha256={sha[:12]}...)")
            return target
        except Exception as exc:  # pragma: no cover - network fallback
            last_err = exc
            print(f"Failed from {url}: {exc}")
    raise RuntimeError(f"Could not download UCI SMS Spam Collection: {last_err}")


def load_uci(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "\t" not in line:
            continue
        label_str, text = line.split("\t", 1)
        label = 1 if label_str.strip().lower() == "spam" else 0
        rows.append({
            "text": text.strip(),
            "label": label,
            "source": "uci_real",
            "is_synthetic": False,
            "scam_type": "uci_spam" if label == 1 else "uci_ham",
        })
    return pd.DataFrame(rows)


def load_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return pd.DataFrame(rows)


def prepare() -> dict:
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    uci_path = download_uci_sms()
    uci_df = load_uci(uci_path)
    raw_uci_count = len(uci_df)

    synth_df = load_jsonl(DATA_DIR / "synthetic_paatti_messages.jsonl")
    robust_df = load_jsonl(DATA_DIR / "paraphrased_robustness.jsonl")

    # Normalize & deduplicate UCI + synthetic before splitting to avoid train/test leakage.
    combined = pd.concat([uci_df, synth_df], ignore_index=True)
    combined["_norm"] = combined["text"].map(norm_text)

    # Remove any accidental duplicate rows (keeping first; conflicting labels dropped cleanly).
    label_conflicts = combined.groupby("_norm")["label"].nunique()
    conflict_norms = set(label_conflicts[label_conflicts > 1].index)
    if conflict_norms:
        combined = combined[~combined["_norm"].isin(conflict_norms)]

    dedup_df = combined.drop_duplicates(subset=["_norm"], keep="first").reset_index(drop=True)
    duplicates_removed = len(combined) - len(dedup_df)

    # Guarantee zero overlap with held-out robustness test set.
    robust_df["_norm"] = robust_df["text"].map(norm_text)
    overlap = set(dedup_df["_norm"]) & set(robust_df["_norm"])
    if overlap:
        raise ValueError(f"Leakage detected between train/val/test and robustness set: {len(overlap)} rows")

    # Stratify by (source, label) so real UCI and synthetic Paatti classes appear proportionally in all splits.
    dedup_df["_strat"] = dedup_df["source"] + "__" + dedup_df["label"].astype(str)
    train_df, temp_df = train_test_split(
        dedup_df, test_size=0.30, random_state=RANDOM_SEED, stratify=dedup_df["_strat"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=RANDOM_SEED, stratify=temp_df["_strat"]
    )

    cols = ["text", "label", "source", "is_synthetic", "scam_type"]
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        out = df[cols].reset_index(drop=True)
        out.to_csv(SPLITS_DIR / f"{name}.csv", index=False)

    robust_cols = ["text", "label", "source", "is_synthetic", "style"]
    robust_out = robust_df[robust_cols].drop_duplicates(subset=["text"]).reset_index(drop=True)
    robust_out.to_csv(SPLITS_DIR / "robustness.csv", index=False)

    # Verify strict disjointness across splits.
    s_train = set(train_df["_norm"])
    s_val = set(val_df["_norm"])
    s_test = set(test_df["_norm"])
    s_rob = set(robust_df["_norm"])
    assert not (s_train & s_val), "train/val overlap"
    assert not (s_train & s_test), "train/test overlap"
    assert not (s_val & s_test), "val/test overlap"
    assert not ((s_train | s_val | s_test) & s_rob), "robustness leakage"

    def split_summary(df: pd.DataFrame) -> dict:
        return {
            "total": int(len(df)),
            "label_counts": {str(k): int(v) for k, v in Counter(df["label"]).items()},
            "source_counts": {str(k): int(v) for k, v in Counter(df["source"]).items()},
        }

    summary = {
        "seed": RANDOM_SEED,
        "raw_uci_rows": int(raw_uci_count),
        "raw_synthetic_rows": int(len(synth_df)),
        "label_conflicts_dropped": int(len(conflict_norms)),
        "duplicates_removed": int(duplicates_removed),
        "deduplicated_total": int(len(dedup_df)),
        "train": split_summary(train_df),
        "val": split_summary(val_df),
        "test": split_summary(test_df),
        "robustness": split_summary(robust_out),
        "sha256_uci": (RAW_DIR / "SMSSpamCollection.sha256").read_text().split()[0]
        if (RAW_DIR / "SMSSpamCollection.sha256").exists()
        else None,
    }
    (SPLITS_DIR / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    prepare()
