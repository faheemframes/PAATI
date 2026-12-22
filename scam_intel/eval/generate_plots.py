"""Generate clean, publication-grade matplotlib figures from saved real metrics."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
FIG_DIR = ARTIFACTS_DIR / "figures"

plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#1e293b",
    "axes.edgecolor": "#475569",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "grid.color": "#334155",
    "font.size": 10,
})


def plot_loss_curves(db_metrics: dict) -> None:
    steps = db_metrics["history_steps"]
    epochs = db_metrics["history_epochs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    ax1.plot([s["epoch"] for s in steps], [s["train_loss"] for s in steps], color="#38bdf8", alpha=0.55, label="Step train loss")
    ax1.plot([e["epoch"] for e in epochs], [e["train_loss"] for e in epochs], "o-", color="#0ea5e9", lw=2.3, label="Epoch train loss")
    ax1.plot([e["epoch"] for e in epochs], [e["val_loss"] for e in epochs], "s-", color="#fb7185", lw=2.3, label="Epoch val loss")
    ax1.set_title("DistilBERT Training & Validation Loss", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, alpha=0.35)
    ax1.legend(framealpha=0.25)

    ep = [e["epoch"] for e in epochs]
    ax2.plot(ep, [e["val_f1"] for e in epochs], "o-", color="#34d399", lw=2.3, label="Val F1")
    ax2.plot(ep, [e["val_precision"] for e in epochs], "^--", color="#a78bfa", lw=1.8, label="Val Precision")
    ax2.plot(ep, [e["val_recall"] for e in epochs], "v--", color="#fbbf24", lw=1.8, label="Val Recall")
    ax2.set_title("Validation Metrics by Epoch", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0.5, 1.02)
    ax2.set_xticks(ep)
    ax2.grid(True, alpha=0.35)
    ax2.legend(framealpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "distilbert_loss_curves.png", dpi=160)
    plt.close(fig)


def plot_confusion_matrices(base_m: dict, db_m: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6))
    panels = [
        (axes[0, 0], base_m["test_overall"]["confusion_matrix"], "TF-IDF + LogReg\nHeld-out Test"),
        (axes[0, 1], db_m["test_overall"]["confusion_matrix"], "DistilBERT\nHeld-out Test"),
        (axes[1, 0], base_m["robustness_paraphrased"]["confusion_matrix"], "TF-IDF + LogReg\nParaphrased Robustness"),
        (axes[1, 1], db_m["robustness_paraphrased"]["confusion_matrix"], "DistilBERT\nParaphrased Robustness"),
    ]
    labels = ["Legit", "Scam"]
    for ax, cm_list, title in panels:
        cm = np.array(cm_list)
        im = ax.imshow(cm, cmap="Blues", aspect="auto")
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title, fontweight="bold")
        thresh = (cm.max() + cm.min()) / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=15, fontweight="bold",
                        color="#f8fafc" if cm[i, j] > thresh else "#0f172a")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrices.png", dpi=160)
    plt.close(fig)


def plot_robustness_comparison(base_m: dict, db_m: dict) -> None:
    categories = ["Test\n(Overall)", "Test\n(UCI Real)", "Test\n(Synth India)", "Paraphrased\nRobustness"]
    base_f1 = [
        base_m["test_overall"]["f1"],
        base_m["test_uci_real"]["f1"],
        base_m["test_synthetic_domain"]["f1"],
        base_m["robustness_paraphrased"]["f1"],
    ]
    db_f1 = [
        db_m["test_overall"]["f1"],
        db_m["test_uci_real"]["f1"],
        db_m["test_synthetic_domain"]["f1"],
        db_m["robustness_paraphrased"]["f1"],
    ]
    base_rec = [
        base_m["test_overall"]["recall"],
        base_m["test_uci_real"]["recall"],
        base_m["test_synthetic_domain"]["recall"],
        base_m["robustness_paraphrased"]["recall"],
    ]
    db_rec = [
        db_m["test_overall"]["recall"],
        db_m["test_uci_real"]["recall"],
        db_m["test_synthetic_domain"]["recall"],
        db_m["robustness_paraphrased"]["recall"],
    ]

    x = np.arange(len(categories))
    w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for ax, b_vals, d_vals, title in [
        (ax1, base_f1, db_f1, "F1 Score by Evaluation Slice"),
        (ax2, base_rec, db_rec, "Scam Recall by Evaluation Slice"),
    ]:
        r1 = ax.bar(x - w / 2, b_vals, w, label="TF-IDF + LogReg", color="#64748b")
        r2 = ax.bar(x + w / 2, d_vals, w, label="DistilBERT (Fine-tuned)", color="#38bdf8")
        ax.set_ylim(0, 1.22)
        ax.set_xticks(x, categories)
        ax.set_title(title, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.35)
        ax.legend(loc="upper center", ncol=2, framealpha=0.35, facecolor="#1e293b")
        for bars in (r1, r2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "robustness_comparison.png", dpi=160)
    plt.close(fig)


def plot_roc_pr() -> None:
    bt = pd.read_csv(ARTIFACTS_DIR / "baseline_test_preds.csv")
    dt = pd.read_csv(ARTIFACTS_DIR / "distilbert_test_preds.csv")
    br = pd.read_csv(ARTIFACTS_DIR / "baseline_robust_preds.csv")
    dr = pd.read_csv(ARTIFACTS_DIR / "distilbert_robust_preds.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for name, df, color, ls in [
        ("TF-IDF Test", bt, "#94a3b8", "--"),
        ("DistilBERT Test", dt, "#38bdf8", "-"),
        ("TF-IDF Robustness", br, "#fbbf24", "--"),
        ("DistilBERT Robustness", dr, "#fb7185", "-"),
    ]:
        fpr, tpr, _ = roc_curve(df["label"], df["prob"])
        ax1.plot(fpr, tpr, color=color, linestyle=ls, lw=2.0, label=name)
        prec, rec, _ = precision_recall_curve(df["label"], df["prob"])
        ax2.plot(rec, prec, color=color, linestyle=ls, lw=2.0, label=name)

    ax1.plot([0, 1], [0, 1], ":", color="#475569")
    ax1.set_title("ROC Curves (Test vs Paraphrased Robustness)", fontweight="bold")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.grid(True, alpha=0.35)
    ax1.legend(framealpha=0.25)

    ax2.set_title("Precision-Recall Curves (Test vs Paraphrased Robustness)", fontweight="bold")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.grid(True, alpha=0.35)
    ax2.legend(framealpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "roc_pr_curves.png", dpi=160)
    plt.close(fig)


def plot_mule_graph() -> None:
    graph_data = json.loads((ARTIFACTS_DIR / "mule_graph.json").read_text(encoding="utf-8"))
    G = nx.Graph()
    for n in graph_data["nodes"]:
        G.add_node(n["id"], **{k: v for k, v in n.items() if k != "id"})
    for e in graph_data["edges"]:
        G.add_edge(e["source"], e["target"])

    color_map = {
        "call": "#38bdf8",
        "account_number": "#f43f5e",
        "phone_number": "#fbbf24",
        "upi_id": "#34d399",
        "ifsc": "#a78bfa",
    }
    shape_labels = [
        ("Call (conv)", "#38bdf8"),
        ("Bank Account", "#f43f5e"),
        ("Phone Number", "#fbbf24"),
        ("UPI ID", "#34d399"),
        ("IFSC Code", "#a78bfa"),
    ]
    # Lay out each connected component cleanly in its own panel cell so rings never overlap
    comps = sorted(nx.connected_components(G), key=lambda s: (-sum(1 for n in s if n.startswith("call:")), sorted(s)[0]))
    anchors = [(0.0, 2.75), (3.2, 2.75), (0.0, 0.0), (3.2, 0.0), (5.8, 2.75), (5.8, 0.0)]
    pos = {}
    for idx, comp in enumerate(comps):
        sub = G.subgraph(comp)
        sub_pos = nx.spring_layout(sub, seed=42 + idx, k=0.9, iterations=120)
        cx, cy = anchors[idx] if idx < len(anchors) else (idx * 2.5, 0.0)
        scale = 1.05 if len(comp) >= 8 else 0.65
        for n, (x, y) in sub_pos.items():
            pos[n] = (cx + x * scale, cy + y * scale)
    fig, ax = plt.subplots(figsize=(13.5, 8.2))
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#64748b", width=1.4, alpha=0.8)

    for ntype, col in color_map.items():
        nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == ntype]
        sizes = [420 if ntype == "call" else 230 + 65 * G.degree(n) for n in nodes]
        nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=col, node_size=sizes, alpha=0.94, linewidths=1.2, edgecolors="#0f172a", ax=ax)

    labels = {
        n: (d["label"] if d.get("node_type") in ("call", "upi_id") else d["label"][-6:])
        for n, d in G.nodes(data=True)
    }
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=7.0, font_color="#f8fafc", ax=ax,
                            bbox=dict(facecolor="#0f172a", alpha=0.45, edgecolor="none", pad=0.6))

    # Ring title annotations
    ring_titles = ["RING_01 (5 calls)", "RING_02 (4 calls)", "RING_03 (4 calls)", "RING_04 (3 calls)", "SOLO_01 (1 call)", "SOLO_02 (1 call)"]
    for idx, rt in enumerate(ring_titles[:len(comps)]):
        cx, cy = anchors[idx]
        ax.text(cx, cy + (1.15 if idx < 4 else 0.85), rt, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#cbd5e1")

    handles = [plt.Line2D([0], [0], marker="o", color="w", label=lbl, markerfacecolor=col, markersize=9) for lbl, col in shape_labels]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=5, framealpha=0.35, facecolor="#1e293b", edgecolor="#475569")
    ax.set_title("Synthetic Mule-Account Intelligence Graph (4 Connected Rings + 2 Solo Calls)", fontweight="bold", fontsize=12.5)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "mule_graph.png", dpi=160)
    plt.close(fig)


def plot_graphrag_categories() -> None:
    det_path = ARTIFACTS_DIR / "graphrag_eval_deterministic.json"
    llm_path = ARTIFACTS_DIR / "graphrag_eval_llm.json"
    if not det_path.exists():
        return
    det = json.loads(det_path.read_text(encoding="utf-8"))
    cats = list(det["by_category"].keys())
    ns = [det["by_category"][c]["n"] for c in cats]
    det_accs = [det["by_category"][c]["accuracy"] for c in cats]

    fig, ax = plt.subplots(figsize=(11, 5.4))
    y = np.arange(len(cats))
    if llm_path.exists():
        llm = json.loads(llm_path.read_text(encoding="utf-8"))
        llm_accs = [llm["by_category"][c]["accuracy"] for c in cats]
        h = 0.36
        b1 = ax.barh(y - h / 2, det_accs, height=h, color="#64748b", label=f"Deterministic ({det['correct']}/{det['n_questions']} = {det['accuracy']*100:.1f}%, {det['latency_p50_ms']:.2f} ms)")
        b2 = ax.barh(y + h / 2, llm_accs, height=h, color="#34d399", label=f"Gemini 2.5 Flash ({llm['correct']}/{llm['n_questions']} = {llm['accuracy']*100:.1f}%, {llm['latency_p50_ms']:.0f} ms)")
        for bars in (b1, b2):
            for b in bars:
                v = b.get_width()
                ax.text(v + 0.015, b.get_y() + b.get_height() / 2, f"{v*100:.0f}%", va="center", fontsize=8, fontweight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, framealpha=0.35, facecolor="#1e293b")
        ax.set_title("GraphRAG Accuracy by Category: Deterministic Template vs. Live Gemini 2.5 Flash", fontweight="bold")
    else:
        bars = ax.barh(y, det_accs, color="#34d399", height=0.6)
        for b, v in zip(bars, det_accs):
            ax.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v*100:.0f}%", va="center", fontsize=9, fontweight="bold")
        ax.set_title(f"GraphRAG Evaluation by Category ({det['correct']}/{det['n_questions']} = {det['accuracy']*100:.1f}%)", fontweight="bold")

    ax.set_yticks(y, [f"{c} (n={n})" for c, n in zip(cats, ns)])
    ax.set_xlim(0, 1.16)
    ax.set_xlabel("Accuracy")
    ax.grid(True, axis="x", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "graphrag_accuracy.png", dpi=160)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    base_m = json.loads((ARTIFACTS_DIR / "baseline_metrics.json").read_text(encoding="utf-8"))
    db_m = json.loads((ARTIFACTS_DIR / "distilbert_metrics.json").read_text(encoding="utf-8"))
    plot_loss_curves(db_m)
    plot_confusion_matrices(base_m, db_m)
    plot_robustness_comparison(base_m, db_m)
    plot_roc_pr()
    plot_mule_graph()
    plot_graphrag_categories()
    print(f"Saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
