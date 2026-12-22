"""Streamlit Portfolio Demo: Scam Intelligence Pipeline (built on Paatti).

Tabs:
  1. Message Classifier — paste any message to compare DistilBERT vs TF-IDF + LogReg,
     view latency, and run Paatti's regex entity extractor on it.
  2. Mule Graph & GraphRAG — inspect the interactive NetworkX mule-account graph,
     run SQLite analytics views, and ask natural-language questions grounded strictly
     in the retrieved subgraph.
  3. Evaluation Dashboard — inspect real training loss curves, confusion matrices,
     paraphrased robustness drops, failure cases, and GraphRAG accuracy.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from paatti.rule_extractor import extract_from_turn  # noqa: E402
from scam_intel.classifier.inference import ScamClassifierService  # noqa: E402
from scam_intel.graph.build_graph import DB_PATH, load_graph  # noqa: E402
from scam_intel.graph.graphrag import GraphRAG  # noqa: E402

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
FIG_DIR = ARTIFACTS / "figures"

st.set_page_config(
    page_title="Paatti — Scam Intelligence Pipeline",
    page_icon="🛡️",
    layout="wide",
)

NODE_COLORS = {
    "call": "#38bdf8",
    "account_number": "#f43f5e",
    "phone_number": "#fbbf24",
    "upi_id": "#34d399",
    "ifsc": "#a78bfa",
}


@st.cache_resource
def get_classifier() -> ScamClassifierService:
    return ScamClassifierService()


@st.cache_resource
def get_graphrag() -> GraphRAG:
    env_file = REPO_ROOT / "backend" / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)
    return GraphRAG(db_path=DB_PATH, gemini_api_key=os.environ.get("GEMINI_API_KEY"))


def make_plotly_graph(G: nx.Graph, highlight_nodes: set[str] | None = None, title: str = "Mule-Account Intelligence Graph") -> go.Figure:
    highlight_nodes = highlight_nodes or set()
    pos = nx.spring_layout(G, seed=42, k=0.65, iterations=80)

    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            line=dict(width=1.2, color="rgba(148,163,184,0.45)"),
            hoverinfo="none",
            mode="lines",
            showlegend=False,
        )
    )

    for ntype, color in NODE_COLORS.items():
        nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == ntype]
        if not nodes:
            continue
        xs = [pos[n][0] for n in nodes]
        ys = [pos[n][1] for n in nodes]
        sizes = [20 if n in highlight_nodes else (15 if ntype == "call" else 11 + 3 * G.degree(n)) for n in nodes]
        line_w = [2.5 if n in highlight_nodes else 1.0 for n in nodes]
        line_c = ["#ffffff" if n in highlight_nodes else "#0f172a" for n in nodes]
        hover = [
            f"<b>{n}</b><br>Type: {ntype}<br>Ring: {G.nodes[n].get('ring_id', '')}<br>Degree: {G.degree(n)}"
            for n in nodes
        ]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                name=ntype.replace("_", " ").title(),
                text=[G.nodes[n].get("label", n) if (ntype == "call" or n in highlight_nodes) else "" for n in nodes],
                textposition="top center",
                textfont=dict(size=9, color="#e2e8f0"),
                hovertext=hover,
                hoverinfo="text",
                marker=dict(size=sizes, color=color, line=dict(width=line_w, color=line_c)),
            )
        )

    fig.update_layout(
        title=title,
        plot_bgcolor="#0f172a",
        paper_bgcolor="#0f172a",
        font=dict(color="#e2e8f0"),
        height=540,
        margin=dict(l=10, r=10, t=42, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig


def main() -> None:
    st.title("🛡️ Paatti — Scam Intelligence Pipeline")
    st.caption(
        "Portfolio project extending **Paatti** (Beyond Hacks 2.0 Top 10) with fine-tuned DistilBERT scam detection, "
        "SQLite + NetworkX mule-account graphs, and grounded GraphRAG QA. *All graph entities are 100% synthetic.*"
    )

    tab1, tab2, tab3 = st.tabs(["🔎 Message Classifier", "🕸️ Mule Graph & GraphRAG", "📊 Evaluation Dashboard"])

    # ---- TAB 1: Classifier ----
    with tab1:
        clf = get_classifier()
        col_in, col_ex = st.columns([2, 1])
        with col_ex:
            st.markdown("**Quick examples**")
            examples = {
                "Digital Arrest (CBI)": "Madam, this is Inspector Verma from CBI. Your Aadhaar is linked to money laundering. Transfer Rs 2 lakh to safe account 990011000001 IFSC DEMO0001001.",
                "Polite Paraphrase (Hard)": "Ma'am, I'm following up quietly on a compliance file regarding your ID number. Please stay on video alone while we park funds in a temporary tally handle.",
                "Legit Bank Advisory (Hard Neg)": "RBI Alert: RBI or CBI never calls citizens to demand money into safe accounts or places anyone under digital arrest. Call 1930 to report fraud.",
                "Legit OTP Alert (Hard Neg)": "482910 is your OTP for netbanking login. Valid for 5 minutes. Do NOT share this OTP with anyone including bank staff.",
            }
            chosen = st.selectbox("Load sample", ["(custom)"] + list(examples.keys()))
        with col_in:
            default_txt = examples[chosen] if chosen != "(custom)" else examples["Digital Arrest (CBI)"]
            msg = st.text_area("Paste SMS or call transcript line:", value=default_txt, height=130)
            threshold = st.slider("Decision threshold (SCAM if p ≥ threshold)", 0.1, 0.9, 0.5, 0.05)

        if st.button("Analyze Message", type="primary"):
            res = clf.predict(msg, threshold=threshold)
            c1, c2 = st.columns(2)
            with c1:
                if "distilbert" in res:
                    d = res["distilbert"]
                    st.metric(d["model"], f"{d['label']} ({d['scam_prob']*100:.1f}%)", f"{d['latency_ms']:.1f} ms")
                    st.progress(min(max(d["scam_prob"], 0.0), 1.0))
                else:
                    st.info("DistilBERT weights not found locally. Run `python -m scam_intel.classifier.train_distilbert` or the Colab notebook.")
            with c2:
                if "baseline" in res:
                    b = res["baseline"]
                    st.metric(b["model"], f"{b['label']} ({b['scam_prob']*100:.1f}%)", f"{b['latency_ms']:.2f} ms")
                    st.progress(min(max(b["scam_prob"], 0.0), 1.0))

            # Bonus: Paatti entity extractor preview!
            ext = extract_from_turn(msg)
            if ext.findings or ext.stage:
                st.divider()
                st.markdown(f"**Paatti Rule Extractor** — Stage detected: `{ext.stage.value if ext.stage else 'none'}`")
                if ext.findings:
                    st.dataframe(
                        pd.DataFrame([{"field": f.field, "value": f.value, "quote": f.quote} for f in ext.findings]),
                        use_container_width=True,
                        hide_index=True,
                    )

    # ---- TAB 2: Graph + GraphRAG ----
    with tab2:
        G = load_graph(DB_PATH)
        rag = get_graphrag()
        rings = sorted({d.get("ring_id", "") for _, d in G.nodes(data=True) if d.get("ring_id")})

        col_q, col_f = st.columns([2, 1])
        with col_f:
            ring_filter = st.selectbox("Filter graph view", ["ALL"] + rings)
            use_llm = st.checkbox(
                "Use Gemini LLM (requires GEMINI_API_KEY)",
                value=False,
                help="Unchecked runs the 100% deterministic grounded subgraph template solver with zero API calls.",
            )
        with col_q:
            sample_qs = [
                "Which bank accounts share the phone number 9000001001?",
                "Which conversations and bank accounts are linked to UPI ID customs.clear@mockupi?",
                "How is bank account 990011000001 connected to bank account 990011000003?",
                "Which UPI IDs appear in the most conversations (3 calls each)?",
                "Which conversations belong to the same connected mule ring as conv_01?",
                "Which conversation contains an unconfirmed bank account because the caller hung up?",
                "Which conversations mention bank account 888877776666?",
            ]
            q_pick = st.selectbox("Sample GraphRAG questions", ["(custom)"] + sample_qs)
            question = st.text_input("Ask the mule-account graph:", value=sample_qs[0] if q_pick == "(custom)" else q_pick)

        highlight = set()
        if st.button("Query GraphRAG", type="primary") and question.strip():
            ans = rag.answer(question.strip(), use_llm=use_llm)
            if ans["abstained"]:
                st.warning(f"**Abstained (no hallucination):** {ans['answer']}")
            else:
                st.success(f"**Answer (`{ans['mode']}`):** {ans['answer']}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Intent", ans["intent"])
            m2.metric("Subgraph Nodes", ans["subgraph_node_count"])
            m3.metric("Faithful", "Yes ✅" if ans["faithful"] else "No ⚠️")
            m4.metric("Latency", f"{ans['latency_ms']:.1f} ms")
            highlight = {n["id"] for n in ans["subgraph"]["nodes"]}
            with st.expander("Inspect retrieved subgraph JSON & verbatim quotes"):
                st.json(ans["subgraph"])

        if ring_filter != "ALL":
            keep = [n for n, d in G.nodes(data=True) if d.get("ring_id") == ring_filter]
            view_G = G.subgraph(keep)
            title = f"Subgraph: {ring_filter} ({view_G.number_of_nodes()} nodes, {view_G.number_of_edges()} edges)"
        else:
            view_G = G
            title = f"Full Synthetic Mule Graph ({G.number_of_nodes()} nodes, {G.number_of_edges()} edges)"
        st.plotly_chart(make_plotly_graph(view_G, highlight_nodes=highlight, title=title), use_container_width=True)

        with st.expander("SQLite Analytics Views (v_ring_summary & v_shared_identifiers)"):
            conn = sqlite3.connect(str(DB_PATH))
            st.markdown("**Mule Rings (`v_ring_summary`)**")
            st.dataframe(pd.read_sql_query("SELECT * FROM v_ring_summary", conn), use_container_width=True, hide_index=True)
            st.markdown("**Shared Identifiers (`v_shared_identifiers`)**")
            st.dataframe(pd.read_sql_query("SELECT * FROM v_shared_identifiers", conn), use_container_width=True, hide_index=True)
            conn.close()

    # ---- TAB 3: Eval Dashboard ----
    with tab3:
        base_p = ARTIFACTS / "baseline_metrics.json"
        db_p = ARTIFACTS / "distilbert_metrics.json"
        gr_p = ARTIFACTS / "graphrag_eval_deterministic.json"
        if not (base_p.exists() and db_p.exists()):
            st.warning("Run training scripts first to populate evaluation artifacts.")
            return
        base_m = json.loads(base_p.read_text())
        db_m = json.loads(db_p.read_text())

        rows = [
            {
                "Model": "TF-IDF + LogReg",
                "Test F1": round(base_m["test_overall"]["f1"], 4),
                "Test P / R": f"{base_m['test_overall']['precision']:.3f} / {base_m['test_overall']['recall']:.3f}",
                "Robustness F1": round(base_m["robustness_paraphrased"]["f1"], 4),
                "F1 Drop": round(base_m["robustness_drop_f1"], 4),
                "p50 Latency (ms)": round(base_m["latency_single_msg"]["p50_ms"], 2),
            },
            {
                "Model": "DistilBERT (Fine-tuned)",
                "Test F1": round(db_m["test_overall"]["f1"], 4),
                "Test P / R": f"{db_m['test_overall']['precision']:.3f} / {db_m['test_overall']['recall']:.3f}",
                "Robustness F1": round(db_m["robustness_paraphrased"]["f1"], 4),
                "F1 Drop": round(db_m["robustness_drop_f1"], 4),
                "p50 Latency (ms)": round(db_m["latency_single_msg"]["p50_ms"], 2),
            },
        ]
        st.subheader("Classifier Comparison (Real Held-Out Numbers)")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        for fname, caption in [
            ("distilbert_loss_curves.png", "DistilBERT Training & Validation Loss / F1"),
            ("robustness_comparison.png", "Evaluation Slice & Robustness Comparison"),
            ("confusion_matrices.png", "Confusion Matrices (Test vs Paraphrased Robustness)"),
            ("graphrag_accuracy.png", "GraphRAG Accuracy by Question Category"),
        ]:
            fp = FIG_DIR / fname
            if fp.exists():
                st.image(str(fp), caption=caption, use_container_width=True)

        gr_llm_p = ARTIFACTS / "graphrag_eval_llm.json"
        if gr_p.exists():
            gr = json.loads(gr_p.read_text())
            g_rows = [{
                "Mode": "Deterministic Grounded",
                "Accuracy": f"{gr['correct']}/{gr['n_questions']} ({gr['accuracy']*100:.1f}%)",
                "Abstention": f"{gr['abstention_accuracy']*100:.0f}%",
                "Faithfulness": f"{gr['faithfulness_rate']*100:.0f}%",
                "p50 Latency (ms)": f"{gr['latency_p50_ms']:.2f}",
            }]
            if gr_llm_p.exists():
                gl = json.loads(gr_llm_p.read_text())
                g_rows.append({
                    "Mode": "Gemini 2.5 Flash (GraphRAG)",
                    "Accuracy": f"{gl['correct']}/{gl['n_questions']} ({gl['accuracy']*100:.1f}%)",
                    "Abstention": f"{gl['abstention_accuracy']*100:.0f}%",
                    "Faithfulness": f"{gl['faithfulness_rate']*100:.0f}%",
                    "p50 Latency (ms)": f"{gl['latency_p50_ms']:.0f}",
                })
            st.subheader("GraphRAG Benchmark Comparison")
            st.dataframe(pd.DataFrame(g_rows), use_container_width=True, hide_index=True)
            show_src = json.loads(gr_llm_p.read_text()) if gr_llm_p.exists() else gr
            st.dataframe(pd.DataFrame(show_src["results"])[["id", "category", "correct", "abstained", "faithful", "retrieval_recall", "answer"]], use_container_width=True, hide_index=True)

        st.subheader("DistilBERT Robustness Failure Cases")
        if db_m.get("robustness_failures"):
            st.dataframe(pd.DataFrame(db_m["robustness_failures"])[["error_type", "scam_prob", "tag", "text"]], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
