"""Automated verification tests for the Scam Intelligence Pipeline."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

from scam_intel.classifier.prepare_data import norm_text
from scam_intel.graph.build_graph import DB_PATH, load_graph
from scam_intel.graph.graphrag import GraphRAG

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data" / "splits"
ARTIFACTS = ROOT / "artifacts"


def test_data_splits_zero_leakage():
    train = pd.read_csv(SPLITS / "train.csv")
    val = pd.read_csv(SPLITS / "val.csv")
    test = pd.read_csv(SPLITS / "test.csv")
    rob = pd.read_csv(SPLITS / "robustness.csv")

    s_tr = set(train["text"].map(norm_text))
    s_va = set(val["text"].map(norm_text))
    s_te = set(test["text"].map(norm_text))
    s_ro = set(rob["text"].map(norm_text))

    assert not (s_tr & s_va)
    assert not (s_tr & s_te)
    assert not (s_va & s_te)
    assert not ((s_tr | s_va | s_te) & s_ro)
    assert len(rob) >= 100
    assert {"uci_real", "synthetic_paatti", "synthetic_legit_hard_neg"}.issubset(set(train["source"]))


def test_sqlite_schema_and_synthetic_flag():
    assert DB_PATH.exists()
    conn = sqlite3.connect(str(DB_PATH))
    convs = conn.execute("SELECT COUNT(*), MIN(is_synthetic) FROM conversations").fetchone()
    assert convs[0] == 18
    assert convs[1] == 1  # every conversation strictly marked synthetic

    # Ensure zero accidental real-looking bank codes slipped into synthetic DB
    bad_ifsc = conn.execute(
        "SELECT COUNT(*) FROM entities WHERE entity_type='ifsc' AND value NOT GLOB 'DEMO*' AND value NOT GLOB 'MOCK*' AND value NOT GLOB 'TEST*'"
    ).fetchone()[0]
    assert bad_ifsc == 0

    rings = conn.execute("SELECT COUNT(*) FROM v_ring_summary WHERE call_count >= 2").fetchone()[0]
    assert rings == 4
    conn.close()


def test_graph_structure_and_spoken_digits():
    G = load_graph(DB_PATH)
    assert G.has_node("account:990033000001")  # extracted from spoken words in conv_10!
    assert G.has_edge("call:conv_10", "account:990033000001")
    assert G.has_edge("call:conv_01", "phone:9000001001")
    assert G.has_edge("call:conv_02", "phone:9000001001")


def test_graphrag_grounding_and_abstention():
    rag = GraphRAG(db_path=DB_PATH)
    # Multi-call shared phone
    r1 = rag.answer("Which bank accounts share the phone number 9000001001?", use_llm=False)
    assert r1["faithful"]
    assert not r1["abstained"]
    assert "990011000001" in r1["answer"] and "990011000002" in r1["answer"]

    # Missing entity abstention
    r2 = rag.answer("Which conversations mention bank account 888877776666?", use_llm=False)
    assert r2["abstained"]
    assert r2["faithful"]

    # Off-graph PII abstention
    r3 = rag.answer("What is the real home address of Inspector Rajesh Verma?", use_llm=False)
    assert r3["abstained"]
    assert r3["faithful"]


def test_faithfulness_guard_catches_hallucination():
    rag = GraphRAG(db_path=DB_PATH)
    ctx = rag.retrieve("Which conversations mention phone number 9000001001?")
    hallucinated = rag.verify_grounding("It links to account 999988887777 and bad@okhdfcbank.", ctx)
    assert "999988887777" in hallucinated
    assert "bad@okhdfcbank" in hallucinated


def test_metrics_artifacts_present():
    base = json.loads((ARTIFACTS / "baseline_metrics.json").read_text())
    gr = json.loads((ARTIFACTS / "graphrag_eval_deterministic.json").read_text())
    assert 0.0 <= base["test_overall"]["f1"] <= 1.0
    assert gr["n_questions"] >= 20
    assert gr["faithfulness_rate"] == 1.0
