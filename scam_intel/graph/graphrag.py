"""GraphRAG Question-Answering Layer over the synthetic mule-account graph.

Architecture:
  1. Entity & Intent Extraction: extracts referenced call IDs, accounts, phones,
     UPI IDs, and IFSC codes from the user question (including identifiers absent
     from the graph so the retriever cleanly reports missing evidence).
  2. Subgraph Retrieval: fetches ONLY the relevant NetworkX subgraph + SQLite
     verbatim evidence quotes (1-hop, 2-hop, connected ring, shortest path, or
     global SQL/graph stats for explicit aggregation questions).
  3. Grounded Answer Generation:
     - Optional LLM mode (`gemini-2.5-flash` via `google-genai` when `GEMINI_API_KEY`
       is configured and `use_llm=True`), instructed to answer strictly from the
       retrieved subgraph JSON and refuse when evidence is missing.
     - Deterministic grounded template mode (`use_llm=False` or fallback), which
       synthesizes strictly from the retrieved subgraph with zero external calls.
  4. Faithfulness / Hallucination Guard: verifies every identifier cited in the
     answer actually exists in the retrieved subgraph.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx

from .build_graph import DB_PATH, load_graph

# Regexes to detect entity candidates inside natural-language questions
RE_CALL = re.compile(r"\b(conv_\d{2})\b", re.IGNORECASE)
RE_UPI = re.compile(r"\b([a-zA-Z0-9][a-zA-Z0-9.\-_]{1,64}@[a-zA-Z]{2,32})\b")
RE_IFSC = re.compile(r"\b([A-Za-z]{4}0[A-Za-z0-9]{6})\b")
RE_DIGITS = re.compile(r"\b(\d{10,18})\b")

# Questions requesting off-graph private/PII facts that must trigger strict abstention
OFF_GRAPH_PII_TERMS = (
    "home address", "real address", "real name", "passport", "aadhaar number",
    "date of birth", "ip address", "bank balance", "salary", "email password",
)

SYSTEM_PROMPT = """You are a forensic mule-account intelligence analyst answering questions strictly from the provided SUBGRAPH JSON extracted from Paatti scam-honeypot transcripts.

GRAPH SEMANTICS:
- This is a bipartite graph linking conversation nodes (`call:conv_XX`) to identifier nodes (`account:*`, `phone:*`, `upi:*`, `ifsc:*`) via `MENTIONED_IN` edges.
- Two identifiers "share" a phone, UPI, account, IFSC, or call whenever they appear in the same conversation node (2-hop path `entity1 -- call -- entity2`) or belong to the same connected component/mule ring.
- Node metadata may include `claimed_agency`, `amount_inr`, `call_date`, `persona`, and `ring_id`.

STRICT RULES:
1. Use ONLY nodes, edges, attributes, counts, arithmetic sums of provided `amount_inr` values, and verbatim quotes present in SUBGRAPH JSON.
2. NEVER invent accounts, phones, UPI IDs, IFSC codes, call IDs, names, or addresses.
3. If `missing_entities` is non-empty, or the subgraph truly lacks the needed nodes/attributes to answer, respond starting with "INSUFFICIENT_CONTEXT:" and state plainly what is missing.
4. Keep answers concise (1-3 sentences), answer directly (Yes/No when asked), and cite exact IDs (e.g., conv_01, 990011000001)."""


@dataclass
class SubgraphContext:
    intent: str
    anchor_nodes: list[str]
    missing_entities: list[str]
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    facts: dict[str, Any] = field(default_factory=dict)

    def all_ids_set(self) -> set[str]:
        ids: set[str] = set()
        for n in self.nodes:
            ids.add(n["id"])
            if "label" in n:
                ids.add(str(n["label"]))
        for k, v in self.facts.items():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, str):
                        ids.add(item)
                    elif isinstance(item, dict):
                        for dv in item.values():
                            if isinstance(dv, str):
                                ids.add(dv)
            elif isinstance(v, str):
                ids.add(v)
        return ids

    def to_prompt_json(self) -> str:
        return json.dumps(
            {
                "intent": self.intent,
                "anchor_nodes": self.anchor_nodes,
                "missing_entities": self.missing_entities,
                "nodes": self.nodes[:40],
                "edges": [
                    {
                        "source": e["source"],
                        "target": e["target"],
                        "edge_type": e.get("edge_type", "MENTIONED_IN"),
                        "confirmed": bool(e.get("confirmed", False)),
                        "quote": e.get("quote", "")[:180],
                    }
                    for e in self.edges[:40]
                ],
                "facts": self.facts,
            },
            indent=2,
        )


def _node_dict(G: nx.Graph, nid: str) -> dict[str, Any]:
    return {"id": nid, **G.nodes[nid]}


def _edge_dict(G: nx.Graph, u: str, v: str) -> dict[str, Any]:
    return {"source": u, "target": v, **G[u][v]}


def _extract_mentions(question: str, G: nx.Graph) -> tuple[list[str], list[str]]:
    """Return (matched_node_ids, missing_entity_strings)."""
    found: list[str] = []
    missing: list[str] = []
    seen_vals: set[str] = set()

    def lookup_or_missing(val: str, candidate_ids: list[str]) -> None:
        if val in seen_vals:
            return
        seen_vals.add(val)
        matched = next((cid for cid in candidate_ids if cid in G), None)
        if matched:
            if matched not in found:
                found.append(matched)
        else:
            missing.append(val)

    for m in RE_CALL.finditer(question):
        cid = m.group(1).lower()
        lookup_or_missing(cid, [f"call:{cid}"])

    for m in RE_UPI.finditer(question):
        u = m.group(1).lower()
        lookup_or_missing(u, [f"upi:{u}"])

    for m in RE_IFSC.finditer(question):
        code = m.group(1).upper()
        lookup_or_missing(code, [f"ifsc:{code}"])

    for m in RE_DIGITS.finditer(question):
        d = m.group(1)
        lookup_or_missing(d, [f"account:{d}", f"phone:{d}"])

    return found, missing


def _detect_intent(question: str, anchors: list[str], missing: list[str]) -> str:
    q = question.lower()
    if any(term in q for term in OFF_GRAPH_PII_TERMS):
        return "off_graph_pii"
    if missing and not anchors:
        return "missing_entity"
    if "how many" in q and "ring" in q:
        return "ring_count"
    if "unconfirmed" in q or "hung up" in q:
        return "unconfirmed_lookup"
    if "spoken word" in q or "spoken digit" in q:
        return "spoken_digits_lookup"
    if any(k in q for k in ("most conversation", "most calls", "top hub", "highest degree", "centrality", "bridge")):
        return "hub_centrality"
    if len(anchors) >= 2 and any(k in q for k in ("connected", "path", "link", "reach")):
        return "connectivity_path"
    if any(k in q for k in ("same connected", "same mule ring", "same ring", "belong to the ring", "ring as")):
        return "ring_membership"
    if len(anchors) == 1 and any(k in q for k in ("isolated", "any other conversation", "any other ring")):
        return "isolated_check"
    if anchors:
        return "ego_lookup"
    return "unknown"


def _subgraph_from_nodes(G: nx.Graph, node_ids: set[str]) -> tuple[list[dict], list[dict]]:
    sub = G.subgraph(node_ids)
    nodes = [_node_dict(G, n) for n in sorted(sub.nodes())]
    edges = [_edge_dict(G, u, v) for u, v in sorted(sub.edges())]
    return nodes, edges


class GraphRAG:
    def __init__(self, db_path: Path = DB_PATH, gemini_api_key: str | None = None, model_name: str = "gemini-2.5-flash"):
        self.db_path = Path(db_path)
        self.G = load_graph(self.db_path)
        self.gemini_api_key = gemini_api_key if gemini_api_key is not None else os.environ.get("GEMINI_API_KEY")
        self.model_name = model_name

    def _query_db(self, sql: str, params: tuple = ()) -> list[dict]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def retrieve(self, question: str) -> SubgraphContext:
        anchors, missing = _extract_mentions(question, self.G)
        intent = _detect_intent(question, anchors, missing)

        if intent in ("off_graph_pii", "missing_entity", "unknown"):
            return SubgraphContext(
                intent=intent,
                anchor_nodes=anchors,
                missing_entities=missing,
                nodes=[],
                edges=[],
                facts={"reason": "No matching graph evidence for this query."},
            )

        if intent == "ring_count":
            rows = self._query_db("SELECT ring_id, call_count, calls FROM v_ring_summary WHERE call_count >= 2")
            calls = set()
            for r in rows:
                for c in (r["calls"] or "").split(","):
                    if c:
                        calls.add(f"call:{c}")
            nodes, edges = _subgraph_from_nodes(self.G, calls)
            return SubgraphContext(
                intent=intent,
                anchor_nodes=[],
                missing_entities=[],
                nodes=nodes,
                edges=edges,
                facts={"multi_call_ring_count": len(rows), "rings": rows},
            )

        if intent == "unconfirmed_lookup":
            rows = self._query_db(
                """SELECT em.conversation_id, e.entity_type, e.value, e.node_id, em.quote
                   FROM entity_mentions em
                   JOIN entities e ON e.id = em.entity_id
                   WHERE em.confirmed = 0
                   ORDER BY em.conversation_id, e.entity_type"""
            )
            node_ids = {f"call:{r['conversation_id']}" for r in rows} | {r["node_id"] for r in rows}
            nodes, edges = _subgraph_from_nodes(self.G, node_ids)
            return SubgraphContext(
                intent=intent,
                anchor_nodes=sorted(node_ids),
                missing_entities=[],
                nodes=nodes,
                edges=edges,
                facts={"unconfirmed_mentions": rows},
            )

        if intent == "spoken_digits_lookup":
            rows = self._query_db(
                """SELECT t.conversation_id, t.turn_index, t.text, e.entity_type, e.value, e.node_id
                   FROM turns t
                   JOIN entity_mentions em ON em.conversation_id = t.conversation_id AND em.turn_index = t.turn_index
                   JOIN entities e ON e.id = em.entity_id
                   WHERE t.used_spoken_num = 1
                   ORDER BY t.conversation_id"""
            )
            # Filter if a specific call was mentioned
            call_filters = {a.split(":", 1)[1] for a in anchors if a.startswith("call:")}
            if call_filters:
                rows = [r for r in rows if r["conversation_id"] in call_filters]
            node_ids = {f"call:{r['conversation_id']}" for r in rows} | {r["node_id"] for r in rows}
            nodes, edges = _subgraph_from_nodes(self.G, node_ids)
            return SubgraphContext(
                intent=intent,
                anchor_nodes=anchors,
                missing_entities=missing,
                nodes=nodes,
                edges=edges,
                facts={"spoken_digit_extractions": rows},
            )

        if intent == "hub_centrality":
            q = question.lower()
            if "upi" in q:
                etype_filter = "upi_id"
            elif "phone" in q:
                etype_filter = "phone_number"
            elif "account" in q:
                etype_filter = "account_number"
            elif "ifsc" in q:
                etype_filter = "ifsc"
            else:
                etype_filter = None

            if etype_filter:
                rows = self._query_db(
                    "SELECT entity_type, value, node_id, call_count, conversation_ids FROM v_shared_identifiers WHERE entity_type = ? ORDER BY call_count DESC, value",
                    (etype_filter,),
                )
            else:
                rows = self._query_db(
                    "SELECT entity_type, value, node_id, call_count, conversation_ids FROM v_shared_identifiers ORDER BY call_count DESC, value LIMIT 10"
                )
            if rows:
                max_calls = rows[0]["call_count"]
                top_rows = [r for r in rows if r["call_count"] == max_calls]
            else:
                top_rows = []
            node_ids = {r["node_id"] for r in top_rows}
            for r in top_rows:
                for c in (r["conversation_ids"] or "").split(","):
                    if c:
                        node_ids.add(f"call:{c}")
            nodes, edges = _subgraph_from_nodes(self.G, node_ids)
            return SubgraphContext(
                intent=intent,
                anchor_nodes=sorted(r["node_id"] for r in top_rows),
                missing_entities=[],
                nodes=nodes,
                edges=edges,
                facts={"top_hubs": top_rows, "all_ranked": rows[:8]},
            )

        if intent == "connectivity_path":
            src, dst = anchors[0], anchors[1]
            if nx.has_path(self.G, src, dst):
                path = nx.shortest_path(self.G, src, dst)
                all_paths = list(nx.all_shortest_paths(self.G, src, dst))[:3]
                # Also collect any 1-hop neighbors of the path endpoints for richer context
                node_ids = set()
                for p in all_paths:
                    node_ids.update(p)
                # Expand with immediate shared-ring context if small (so alternative hubs like verify.desk01@okdemo are visible)
                comp = nx.node_connected_component(self.G, src)
                if len(comp) <= 20:
                    node_ids.update(comp)
                nodes, edges = _subgraph_from_nodes(self.G, node_ids)
                return SubgraphContext(
                    intent=intent,
                    anchor_nodes=[src, dst],
                    missing_entities=missing,
                    nodes=nodes,
                    edges=edges,
                    facts={"connected": True, "shortest_path": path, "shortest_hop_count": len(path) - 1, "alternative_paths": all_paths},
                )
            else:
                node_ids = {src, dst} | set(self.G.neighbors(src)) | set(self.G.neighbors(dst))
                nodes, edges = _subgraph_from_nodes(self.G, node_ids)
                return SubgraphContext(
                    intent=intent,
                    anchor_nodes=[src, dst],
                    missing_entities=missing,
                    nodes=nodes,
                    edges=edges,
                    facts={
                        "connected": False,
                        "src_ring": self.G.nodes[src].get("ring_id"),
                        "dst_ring": self.G.nodes[dst].get("ring_id"),
                    },
                )

        if intent == "ring_membership":
            anchor = anchors[0]
            comp = nx.node_connected_component(self.G, anchor)
            nodes, edges = _subgraph_from_nodes(self.G, comp)
            ring_calls = sorted(n.split(":", 1)[1] for n in comp if n.startswith("call:"))
            return SubgraphContext(
                intent=intent,
                anchor_nodes=anchors,
                missing_entities=missing,
                nodes=nodes,
                edges=edges,
                facts={"ring_id": self.G.nodes[anchor].get("ring_id"), "ring_calls": ring_calls, "ring_size": len(ring_calls)},
            )

        if intent == "isolated_check":
            anchor = anchors[0]
            comp = nx.node_connected_component(self.G, anchor)
            ring_calls = sorted(n.split(":", 1)[1] for n in comp if n.startswith("call:"))
            nodes, edges = _subgraph_from_nodes(self.G, comp)
            return SubgraphContext(
                intent=intent,
                anchor_nodes=anchors,
                missing_entities=missing,
                nodes=nodes,
                edges=edges,
                facts={"is_isolated": len(ring_calls) == 1, "ring_id": self.G.nodes[anchor].get("ring_id"), "ring_calls": ring_calls},
            )

        # Default ego_lookup (2-hop ego graph so "which accounts share phone X?" gets phone -> calls -> accounts!)
        node_ids: set[str] = set()
        for a in anchors:
            ego = nx.ego_graph(self.G, a, radius=2)
            node_ids.update(ego.nodes())
        nodes, edges = _subgraph_from_nodes(self.G, node_ids)
        linked_calls = sorted(n.split(":", 1)[1] for n in node_ids if n.startswith("call:") and any(self.G.has_edge(a, n) for a in anchors))
        direct_neighbors = sorted(n for a in anchors for n in self.G.neighbors(a))
        two_hop_accounts = sorted(
            self.G.nodes[n]["label"]
            for n in node_ids
            if self.G.nodes[n].get("node_type") == "account_number" and n not in anchors
        )
        two_hop_phones = sorted(
            self.G.nodes[n]["label"]
            for n in node_ids
            if self.G.nodes[n].get("node_type") == "phone_number" and n not in anchors
        )
        two_hop_upis = sorted(
            self.G.nodes[n]["label"]
            for n in node_ids
            if self.G.nodes[n].get("node_type") == "upi_id" and n not in anchors
        )
        return SubgraphContext(
            intent=intent,
            anchor_nodes=anchors,
            missing_entities=missing,
            nodes=nodes,
            edges=edges,
            facts={
                "direct_calls": linked_calls,
                "direct_neighbors": direct_neighbors,
                "linked_accounts_2hop": two_hop_accounts,
                "linked_phones_2hop": two_hop_phones,
                "linked_upis_2hop": two_hop_upis,
            },
        )

    def _synthesize_deterministic(self, question: str, ctx: SubgraphContext) -> str:
        f = ctx.facts
        if ctx.intent == "off_graph_pii":
            return "INSUFFICIENT_CONTEXT: The mule-account graph only stores synthetic scam transcripts and banking/contact identifiers. It does not contain real personal names, home addresses, or private identity records."
        if ctx.intent == "missing_entity":
            miss = ", ".join(ctx.missing_entities)
            return f"INSUFFICIENT_CONTEXT: Identifier(s) [{miss}] do not exist in the mule-account graph."
        if ctx.intent == "unknown":
            return "INSUFFICIENT_CONTEXT: No matching entity or graph query pattern was found in the retrieved subgraph."

        if ctx.intent == "ring_count":
            rlist = ", ".join(f"{r['ring_id']} ({r['call_count']} calls)" for r in f["rings"])
            return f"There are {f['multi_call_ring_count']} multi-call mule rings in the graph: {rlist}."

        if ctx.intent == "unconfirmed_lookup":
            items = f["unconfirmed_mentions"]
            if not items:
                return "There are no unconfirmed identifiers in the graph."
            desc = ", ".join(f"{r['value']} ({r['entity_type']}) in {r['conversation_id']}" for r in items)
            return f"Unconfirmed identifier(s) from incomplete/hangup calls: {desc}."

        if ctx.intent == "spoken_digits_lookup":
            items = f["spoken_digit_extractions"]
            if not items:
                return "INSUFFICIENT_CONTEXT: No spoken-digit extractions matched in the subgraph."
            desc = "; ".join(f"{r['value']} ({r['entity_type']}) in {r['conversation_id']} (quote: \"{r['text']}\")" for r in items)
            return f"Spoken-word digit identifier(s) extracted: {desc}."

        if ctx.intent == "hub_centrality":
            hubs = f["top_hubs"]
            if not hubs:
                return "INSUFFICIENT_CONTEXT: No shared hub identifiers found."
            desc = ", ".join(f"{h['value']} ({h['call_count']} calls: {h['conversation_ids']})" for h in hubs)
            return f"Top shared hub identifier(s): {desc}."

        if ctx.intent == "connectivity_path":
            src, dst = ctx.anchor_nodes[0], ctx.anchor_nodes[1]
            if f["connected"]:
                chain = " -> ".join(f["shortest_path"])
                return f"Yes, {src} and {dst} are connected via a {f['shortest_hop_count']}-hop shortest path: {chain}."
            return f"No, {src} (ring {f['src_ring']}) and {dst} (ring {f['dst_ring']}) are NOT connected in the mule graph."

        if ctx.intent == "ring_membership":
            calls = ", ".join(f["ring_calls"])
            return f"Ring {f['ring_id']} contains {f['ring_size']} connected conversations: {calls}."

        if ctx.intent == "isolated_check":
            a = ctx.anchor_nodes[0]
            calls = ", ".join(f["ring_calls"])
            if f["is_isolated"]:
                return f"No, {a} is isolated in {f['ring_id']} and appears only in conversation {calls} with no cross-call links."
            return f"Yes, {a} belongs to {f['ring_id']} connecting conversations: {calls}."

        # ego_lookup
        a = ctx.anchor_nodes[0]
        parts = [f"For {a}, direct linked conversation(s): {', '.join(f['direct_calls']) or 'none'}."]
        if f["linked_accounts_2hop"]:
            parts.append(f"Linked bank account(s): {', '.join(f['linked_accounts_2hop'])}.")
        if f["linked_phones_2hop"]:
            parts.append(f"Linked phone number(s): {', '.join(f['linked_phones_2hop'])}.")
        if f["linked_upis_2hop"]:
            parts.append(f"Linked UPI ID(s): {', '.join(f['linked_upis_2hop'])}.")
        return " ".join(parts)

    def _synthesize_gemini(self, question: str, ctx: SubgraphContext) -> str:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.gemini_api_key)
        prompt = f"QUESTION: {question}\n\nSUBGRAPH JSON:\n{ctx.to_prompt_json()}\n\nAnswer concisely from SUBGRAPH JSON only."
        resp = client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.0,
                max_output_tokens=300,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )
        return (resp.text or "").strip()

    @staticmethod
    def verify_grounding(answer: str, ctx: SubgraphContext) -> list[str]:
        """Flag any identifier cited in the answer that does NOT exist in the retrieved subgraph."""
        allowed = ctx.all_ids_set() | set(ctx.missing_entities)
        # Also allow bare call IDs like conv_01 if call:conv_01 is allowed
        for a in list(allowed):
            if a.startswith("call:"):
                allowed.add(a.split(":", 1)[1])
            elif ":" in a:
                allowed.add(a.split(":", 1)[1])

        unsupported = []
        for rx in (RE_CALL, RE_UPI, RE_IFSC, RE_DIGITS):
            for m in rx.finditer(answer):
                token = m.group(1)
                check_val = token.lower() if rx in (RE_CALL, RE_UPI) else token.upper() if rx is RE_IFSC else token
                if check_val not in allowed and token not in allowed:
                    unsupported.append(token)
        return sorted(set(unsupported))

    def answer(self, question: str, use_llm: bool = False) -> dict[str, Any]:
        t0 = time.perf_counter()
        ctx = self.retrieve(question)
        mode = "deterministic_grounded"
        llm_error = None

        if use_llm and self.gemini_api_key:
            try:
                ans = self._synthesize_gemini(question, ctx)
                if ans:
                    mode = f"gemini:{self.model_name}"
                else:
                    ans = self._synthesize_deterministic(question, ctx)
            except Exception as exc:
                llm_error = str(exc)
                ans = self._synthesize_deterministic(question, ctx)
                mode = "deterministic_fallback"
        else:
            ans = self._synthesize_deterministic(question, ctx)

        unsupported = self.verify_grounding(ans, ctx)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "question": question,
            "answer": ans,
            "abstained": ans.startswith("INSUFFICIENT_CONTEXT"),
            "mode": mode,
            "llm_error": llm_error,
            "intent": ctx.intent,
            "anchor_nodes": ctx.anchor_nodes,
            "missing_entities": ctx.missing_entities,
            "subgraph_node_count": len(ctx.nodes),
            "subgraph_edge_count": len(ctx.edges),
            "subgraph": {"nodes": ctx.nodes, "edges": ctx.edges, "facts": ctx.facts},
            "unsupported_identifiers": unsupported,
            "faithful": len(unsupported) == 0,
            "latency_ms": round(latency_ms, 2),
        }
