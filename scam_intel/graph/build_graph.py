"""Build typed NetworkX mule-account graph from SQLite (`mule_intel.db`),
detect connected mule rings, compute centrality metrics, write ring assignments
back into SQLite (`mule_rings`), and export GraphML + JSON + Neo4j Cypher.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
DB_PATH = ARTIFACTS_DIR / "mule_intel.db"
GRAPH_JSON = ARTIFACTS_DIR / "mule_graph.json"
GRAPH_ML = ARTIFACTS_DIR / "mule_graph.graphml"
CYPHER_PATH = ARTIFACTS_DIR / "neo4j_export.cypher"
SUMMARY_PATH = ARTIFACTS_DIR / "graph_summary.json"


def build_graph(db_path: Path = DB_PATH) -> tuple[nx.Graph, dict]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    G = nx.Graph()

    # 1. Conversation nodes
    convs = [dict(r) for r in conn.execute("SELECT * FROM conversations ORDER BY id").fetchall()]
    for c in convs:
        nid = f"call:{c['id']}"
        G.add_node(
            nid,
            node_type="call",
            label=c["id"],
            persona=c["persona"],
            claimed_agency=c["claimed_agency"] or "unknown",
            amount_inr=int(c["amount_inr"] or 0),
            call_date=c["call_date"] or "",
            stage=c["stage"] or "",
        )

    # 2. Entity nodes
    ents = [dict(r) for r in conn.execute("SELECT * FROM entities ORDER BY node_id").fetchall()]
    for e in ents:
        G.add_node(
            e["node_id"],
            node_type=e["entity_type"],
            label=e["value"],
            value=e["value"],
            first_seen_date=e["first_seen_date"] or "",
        )

    # 3. MENTIONED_IN edges (call <-> entity) with exact verbatim quotes
    mentions = [
        dict(r)
        for r in conn.execute(
            """SELECT em.conversation_id, em.turn_index, em.quote, em.confirmed,
                      e.node_id, e.entity_type, e.value
               FROM entity_mentions em
               JOIN entities e ON e.id = em.entity_id
               ORDER BY em.conversation_id, em.turn_index"""
        ).fetchall()
    ]
    ent_to_calls: dict[str, set[str]] = defaultdict(set)
    call_to_ents: dict[str, set[str]] = defaultdict(set)

    for m in mentions:
        cid = f"call:{m['conversation_id']}"
        eid = m["node_id"]
        ent_to_calls[eid].add(m["conversation_id"])
        call_to_ents[m["conversation_id"]].add(eid)
        if G.has_edge(cid, eid):
            # Preserve first quote and mark confirmed if any mention is confirmed
            G[cid][eid]["confirmed"] = int(G[cid][eid]["confirmed"] or m["confirmed"])
        else:
            G.add_edge(
                cid,
                eid,
                edge_type="MENTIONED_IN",
                turn_index=int(m["turn_index"]),
                quote=m["quote"],
                confirmed=int(m["confirmed"]),
            )

    # 4. Also annotate derived cross-call edges metadata (kept separate for clarity, or typed attributes)
    # Build connected components directly over the full bipartite graph -> mule rings!
    components = sorted(nx.connected_components(G), key=lambda s: (-sum(1 for n in s if n.startswith("call:")), sorted(s)[0]))

    ring_rows = []
    ring_summary = []
    multi_ring_idx = 1
    solo_idx = 1
    for comp in components:
        call_nodes = sorted(n.split(":", 1)[1] for n in comp if n.startswith("call:"))
        if not call_nodes:
            continue
        if len(call_nodes) >= 2:
            ring_id = f"RING_{multi_ring_idx:02d}"
            multi_ring_idx += 1
            is_multi = 1
        else:
            ring_id = f"SOLO_{solo_idx:02d}"
            solo_idx += 1
            is_multi = 0

        for n in comp:
            G.nodes[n]["ring_id"] = ring_id
            G.nodes[n]["is_multi_call_ring"] = is_multi
        for c in call_nodes:
            ring_rows.append((c, ring_id, len(call_nodes), is_multi))
        ring_summary.append({
            "ring_id": ring_id,
            "is_multi_call": bool(is_multi),
            "call_count": len(call_nodes),
            "calls": call_nodes,
            "entity_count": sum(1 for n in comp if not n.startswith("call:")),
        })

    # Write mule_rings back to SQLite so SQL analytics views stay in sync!
    with conn:
        conn.execute("DELETE FROM mule_rings")
        conn.executemany(
            "INSERT INTO mule_rings (conversation_id, ring_id, ring_size, is_multi_call) VALUES (?, ?, ?, ?)",
            ring_rows,
        )

    # 5. Compute graph centrality & call counts per node
    degree_dict = dict(G.degree())
    betw = nx.betweenness_centrality(G)
    for n in G.nodes:
        G.nodes[n]["degree"] = int(degree_dict[n])
        G.nodes[n]["betweenness"] = round(float(betw[n]), 4)
        if not n.startswith("call:"):
            G.nodes[n]["call_count"] = len(ent_to_calls[n])

    # Shared-link projection pairs (for quick summary & Neo4j visualization)
    shared_links = []
    for eid, calls in sorted(ent_to_calls.items()):
        if len(calls) >= 2:
            etype = G.nodes[eid]["node_type"]
            for c1, c2 in combinations(sorted(calls), 2):
                shared_links.append({
                    "source": f"call:{c1}",
                    "target": f"call:{c2}",
                    "via": eid,
                    "edge_type": f"SHARED_{etype.upper().replace('_NUMBER', '').replace('_ID', '')}",
                })

    # Export JSON
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    graph_data = {
        "nodes": [{"id": n, **attrs} for n, attrs in G.nodes(data=True)],
        "edges": [{"source": u, "target": v, **attrs} for u, v, attrs in G.edges(data=True)],
        "shared_links": shared_links,
        "rings": ring_summary,
    }
    GRAPH_JSON.write_text(json.dumps(graph_data, indent=2), encoding="utf-8")

    # Export GraphML (strings/ints/floats only)
    nx.write_graphml(G, str(GRAPH_ML))

    # Export optional Neo4j Cypher script (demonstrates graph DB portability!)
    cypher_lines = ["// Neo4j Cypher import script generated from Paatti synthetic mule graph", "// All identifiers are 100% synthetic/fake."]
    for n, attrs in G.nodes(data=True):
        label = attrs["node_type"].upper().replace("_NUMBER", "").replace("_ID", "")
        safe_id = n.replace("'", "\\'")
        safe_lbl = str(attrs.get("label", n)).replace("'", "\\'")
        ring = attrs.get("ring_id", "")
        cypher_lines.append(
            f"MERGE (n:{label} {{id: '{safe_id}'}}) SET n.label = '{safe_lbl}', n.ring_id = '{ring}', n.synthetic = true;"
        )
    for u, v, attrs in G.edges(data=True):
        su, sv = u.replace("'", "\\'"), v.replace("'", "\\'")
        cypher_lines.append(
            f"MATCH (a {{id: '{su}'}}), (b {{id: '{sv}'}}) MERGE (a)-[r:MENTIONED_IN {{turn: {int(attrs['turn_index'])}, confirmed: {bool(attrs['confirmed'])}}}]->(b);"
        )
    CYPHER_PATH.write_text("\n".join(cypher_lines) + "\n", encoding="utf-8")

    # Top hub entities
    ent_hubs = sorted(
        [
            {
                "node_id": n,
                "entity_type": attrs["node_type"],
                "value": attrs["label"],
                "call_count": attrs["call_count"],
                "betweenness": attrs["betweenness"],
                "ring_id": attrs["ring_id"],
            }
            for n, attrs in G.nodes(data=True)
            if not n.startswith("call:")
        ],
        key=lambda x: (-x["call_count"], -x["betweenness"], x["node_id"]),
    )

    summary = {
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "call_nodes": len(convs),
        "entity_nodes": len(ents),
        "multi_call_rings": sum(1 for r in ring_summary if r["is_multi_call"]),
        "solo_calls": sum(1 for r in ring_summary if not r["is_multi_call"]),
        "shared_identifier_count": sum(1 for eid, cs in ent_to_calls.items() if len(cs) >= 2),
        "derived_shared_call_pairs": len(shared_links),
        "rings": ring_summary,
        "top_hubs": ent_hubs[:10],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    conn.close()
    print(json.dumps(summary, indent=2))
    return G, summary


def load_graph(db_path: Path = DB_PATH) -> nx.Graph:
    if GRAPH_JSON.exists():
        data = json.loads(GRAPH_JSON.read_text(encoding="utf-8"))
        G = nx.Graph()
        for node in data["nodes"]:
            nid = node["id"]
            attrs = {k: v for k, v in node.items() if k != "id"}
            G.add_node(nid, **attrs)
        for edge in data["edges"]:
            u, v = edge["source"], edge["target"]
            attrs = {k: val for k, val in edge.items() if k not in ("source", "target")}
            G.add_edge(u, v, **attrs)
        return G
    G, _ = build_graph(db_path)
    return G


if __name__ == "__main__":
    build_graph()
