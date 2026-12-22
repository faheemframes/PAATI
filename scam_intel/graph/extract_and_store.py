"""Extract entities from synthetic Paatti-style conversations by reusing
`backend/paatti/rule_extractor.py` and `validators.py`, then persist them
into a clean, normalized SQLite database (`scam_intel/artifacts/mule_intel.db`).
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

# Reuse Paatti's real extractor & validators directly!
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from paatti.rule_extractor import extract_from_turn  # noqa: E402
from paatti.validators import words_to_digits  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CONV_PATH = ROOT / "data" / "synthetic_conversations.json"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
DB_PATH = ROOT / "artifacts" / "mule_intel.db"

NODE_PREFIX = {
    "account_number": "account",
    "phone_number": "phone",
    "upi_id": "upi",
    "ifsc": "ifsc",
}


def make_node_id(entity_type: str, value: str) -> str:
    return f"{NODE_PREFIX[entity_type]}:{value}"


def build_database(conv_path: Path = CONV_PATH, db_path: Path = DB_PATH) -> dict:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    payload = json.loads(conv_path.read_text(encoding="utf-8"))
    conversations = payload["conversations"]

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))

    total_mentions = 0
    spoken_hits = 0

    with conn:
        for conv in conversations:
            conv_id = conv["id"]
            confirmed_fields = set(conv.get("confirmed_fields", []))
            claimed_agency = None
            amount_inr = None
            highest_stage = None
            stage_rank = {"hook": 1, "fear": 2, "isolation": 3, "extraction": 4}

            turn_rows = []
            turn_extractions = []
            for idx, turn in enumerate(conv["turns"]):
                text = turn["text"]
                used_spoken = False
                if turn["role"] == "scammer":
                    converted = words_to_digits(text)
                    # Detect turns where at least 6 words became digits (e.g. spoken account numbers)
                    raw_digits = sum(c.isdigit() for c in text)
                    conv_digits = sum(c.isdigit() for c in converted)
                    if conv_digits - raw_digits >= 6:
                        used_spoken = True
                        spoken_hits += 1

                    ext = extract_from_turn(text, turn_index=idx)
                    if ext.stage and (highest_stage is None or stage_rank[ext.stage.value] > stage_rank[highest_stage]):
                        highest_stage = ext.stage.value
                    for f in ext.findings:
                        if f.field == "claimed_agency" and claimed_agency is None:
                            claimed_agency = f.value
                        elif f.field == "amount" and amount_inr is None:
                            amount_inr = int(f.value)
                    turn_extractions.append((idx, ext))

                turn_rows.append((conv_id, idx, turn["role"], text, int(used_spoken)))

            conn.execute(
                """INSERT INTO conversations (id, persona, ring_hint, call_date, is_synthetic,
                                              claimed_agency, amount_inr, stage, turn_count)
                   VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?)""",
                (
                    conv_id,
                    conv["persona"],
                    conv.get("ring_hint"),
                    conv.get("date"),
                    claimed_agency,
                    amount_inr,
                    highest_stage,
                    len(conv["turns"]),
                ),
            )
            conn.executemany(
                """INSERT INTO turns (conversation_id, turn_index, role, text, used_spoken_num)
                   VALUES (?, ?, ?, ?, ?)""",
                turn_rows,
            )

            for idx, ext in turn_extractions:
                for f in ext.findings:
                    if f.field not in NODE_PREFIX:
                        continue
                    node_id = make_node_id(f.field, f.value)
                    conn.execute(
                        """INSERT OR IGNORE INTO entities (entity_type, value, node_id, is_synthetic, first_seen_date)
                           VALUES (?, ?, ?, 1, ?)""",
                        (f.field, f.value, node_id, conv.get("date")),
                    )
                    ent_id = conn.execute(
                        "SELECT id FROM entities WHERE entity_type = ? AND value = ?",
                        (f.field, f.value),
                    ).fetchone()["id"]
                    is_confirmed = 1 if f.field in confirmed_fields else 0
                    cur = conn.execute(
                        """INSERT OR IGNORE INTO entity_mentions
                           (conversation_id, entity_id, turn_index, quote, confirmed, extractor)
                           VALUES (?, ?, ?, ?, ?, 'paatti_rule_extractor')""",
                        (conv_id, ent_id, idx, f.quote, is_confirmed),
                    )
                    if cur.rowcount:
                        total_mentions += 1

    # Cross-call entity-type reconciliation:
    # A 10-digit Indian mobile number can be misclassified by regex as `account_number`
    # when context words like "WhatsApp/call" are absent (e.g. "Send screenshot to 9000003002").
    # If the exact same value already appears as a `phone_number` in another mention,
    # reconcile the ambiguous `account_number` node into the canonical `phone_number` node.
    reconciled = []
    with conn:
        collisions = conn.execute(
            """SELECT a.id AS acct_id, p.id AS phone_id, a.value
               FROM entities a
               JOIN entities p ON a.value = p.value
               WHERE a.entity_type = 'account_number' AND p.entity_type = 'phone_number'"""
        ).fetchall()
        for row in collisions:
            conn.execute(
                """UPDATE OR IGNORE entity_mentions
                   SET entity_id = ?, extractor = extractor || '+reconciled_phone'
                   WHERE entity_id = ?""",
                (row["phone_id"], row["acct_id"]),
            )
            conn.execute("DELETE FROM entity_mentions WHERE entity_id = ?", (row["acct_id"],))
            conn.execute("DELETE FROM entities WHERE id = ?", (row["acct_id"],))
            reconciled.append(row["value"])

    # Compute counts summary
    stats = {
        "db_path": str(db_path),
        "conversations": conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0],
        "turns": conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0],
        "entities_total": conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0],
        "entities_by_type": {
            r["entity_type"]: r["c"]
            for r in conn.execute("SELECT entity_type, COUNT(*) AS c FROM entities GROUP BY entity_type ORDER BY entity_type").fetchall()
        },
        "entity_mentions": total_mentions,
        "shared_identifiers": conn.execute("SELECT COUNT(*) FROM v_shared_identifiers").fetchone()[0],
        "spoken_digit_turns": spoken_hits,
        "reconciled_phone_collisions": reconciled,
    }
    conn.close()
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    build_database()
