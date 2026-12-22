"""Evaluate GraphRAG question-answering over 28 ground-truth questions.

Reports:
  - Overall accuracy (answer contains all expected entities + proper abstention / polarity)
  - Subgraph retrieval recall (did the retrieved subgraph include all expected entities?)
  - Grounding faithfulness (0 hallucinated identifiers not present in retrieved subgraph)
  - Per-category accuracy breakdown
  - Latency (mean/p50/p95 ms)
Supports deterministic grounded mode AND optional Gemini LLM mode (`--use-llm`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from scam_intel.graph.graphrag import GraphRAG

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = ROOT / "data" / "graphrag_eval_questions.json"
ARTIFACTS_DIR = ROOT / "artifacts"


def _load_gemini_key() -> str | None:
    # Load from repo backend/.env only at runtime if present (never printed or logged).
    env_file = ROOT.parent / "backend" / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)
    return os.environ.get("GEMINI_API_KEY")


def grade_result(q: dict, res: dict) -> dict:
    ans = res["answer"]
    ans_low = ans.lower()
    ans_norm = ans_low.replace(",", "")
    subgraph_ids = set()
    for n in res["subgraph"]["nodes"]:
        subgraph_ids.add(n["id"].lower())
        if "label" in n:
            subgraph_ids.add(str(n["label"]).lower())

    expected_entities = [str(e).lower() for e in q.get("expected_entities", [])]
    if q.get("should_abstain"):
        correct = bool(res["abstained"])
        retrieval_recall = 1.0 if res["subgraph_node_count"] == 0 else 0.0
    else:
        # Check entity presence in answer (strip commas so 7,00,000 matches 700000)
        entities_ok = all(
            (re.search(rf"\b{re.escape(e)}\b", ans_norm) if len(e) <= 3 and e.isalpha() else e in ans_norm)
            for e in expected_entities
        )
        if q.get("expected_connected") is False:
            polarity_ok = bool(re.search(r"\b(not connected|no,\s|disconnected|separate rings?)\b", ans_low))
            correct = (not res["abstained"]) and entities_ok and polarity_ok
        elif q.get("expected_isolated") is True:
            polarity_ok = bool(re.search(r"(\bno,\s|\bisolated\b|\bonly in conversation\b|\bonly mentioned in\b|\bno cross-call\b|\bnot connected\b)", ans_low))
            correct = (not res["abstained"]) and entities_ok and polarity_ok
        elif "expected_number" in q:
            correct = (not res["abstained"]) and str(q["expected_number"]) in ans_low
        elif q.get("category") == "multi_hop" and len(expected_entities) > 3:
            # Accept any valid shortest path connecting the two endpoints + both endpoints cited
            facts = res["subgraph"].get("facts", {})
            if facts.get("connected") and facts.get("shortest_path"):
                path_ids = [p.split(":", 1)[-1].lower() for p in facts["shortest_path"]]
                correct = (not res["abstained"]) and all(p in ans_low for p in path_ids)
            else:
                correct = False
        else:
            correct = (not res["abstained"]) and entities_ok

        # Retrieval recall checks how many expected entities/calls made it into the retrieved subgraph
        if expected_entities and q.get("category") not in ("aggregation",):
            hits = sum(
                1 for e in expected_entities
                if any(e == sid or e in sid for sid in subgraph_ids)
            )
            retrieval_recall = hits / len(expected_entities)
        else:
            retrieval_recall = 1.0 if (res["subgraph_node_count"] > 0 or res["subgraph"]["facts"]) else 0.0

    return {
        "id": q["id"],
        "category": q["category"],
        "question": q["question"],
        "correct": bool(correct),
        "abstained": bool(res["abstained"]),
        "should_abstain": bool(q.get("should_abstain")),
        "faithful": bool(res["faithful"]),
        "retrieval_recall": round(float(retrieval_recall), 4),
        "unsupported_identifiers": res["unsupported_identifiers"],
        "subgraph_nodes": res["subgraph_node_count"],
        "subgraph_edges": res["subgraph_edge_count"],
        "latency_ms": res["latency_ms"],
        "mode": res["mode"],
        "answer": ans,
    }


def evaluate(use_llm: bool = False, model_name: str = "gemini-2.5-flash") -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    api_key = _load_gemini_key() if use_llm else None
    rag = GraphRAG(gemini_api_key=api_key, model_name=model_name)

    results = []
    by_cat: dict[str, list[dict]] = defaultdict(list)
    modes_seen: dict[str, int] = defaultdict(int)

    for idx, q in enumerate(questions):
        res = rag.answer(q["question"], use_llm=use_llm)
        # Mild pacing for free-tier Gemini API rate limits if enabled
        if use_llm and res.get("llm_error") and "429" in res["llm_error"]:
            time.sleep(8.0)
            res = rag.answer(q["question"], use_llm=use_llm)
        elif use_llm and idx < len(questions) - 1:
            time.sleep(1.0)
        graded = grade_result(q, res)
        results.append(graded)
        by_cat[q["category"]].append(graded)
        modes_seen[graded["mode"]] += 1

    n = len(results)
    acc = sum(r["correct"] for r in results) / n
    faith = sum(r["faithful"] for r in results) / n
    ret_rec = float(np.mean([r["retrieval_recall"] for r in results]))
    abst_qs = [r for r in results if r["should_abstain"]]
    abst_acc = sum(r["correct"] for r in abst_qs) / max(len(abst_qs), 1)
    lat = np.array([r["latency_ms"] for r in results])

    cat_summary = {
        cat: {
            "n": len(items),
            "correct": sum(x["correct"] for x in items),
            "accuracy": round(sum(x["correct"] for x in items) / len(items), 4),
            "avg_retrieval_recall": round(float(np.mean([x["retrieval_recall"] for x in items])), 4),
        }
        for cat, items in sorted(by_cat.items())
    }

    report = {
        "mode_requested": f"llm:{model_name}" if use_llm else "deterministic_grounded",
        "modes_executed": dict(modes_seen),
        "n_questions": n,
        "correct": sum(r["correct"] for r in results),
        "accuracy": round(float(acc), 4),
        "abstention_accuracy": round(float(abst_acc), 4),
        "faithfulness_rate": round(float(faith), 4),
        "avg_retrieval_recall": round(ret_rec, 4),
        "latency_mean_ms": round(float(lat.mean()), 2),
        "latency_p50_ms": round(float(np.percentile(lat, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(lat, 95)), 2),
        "by_category": cat_summary,
        "results": results,
    }

    out_name = "graphrag_eval_llm.json" if use_llm else "graphrag_eval_deterministic.json"
    (ARTIFACTS_DIR / out_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    failures = [r for r in results if not r["correct"]]
    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(f"  [{f['id']}] ({f['category']}) Q: {f['question']} -> A: {f['answer']}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--model", default="gemini-2.5-flash")
    args = parser.parse_args()
    evaluate(use_llm=args.use_llm, model_name=args.model)


if __name__ == "__main__":
    main()
