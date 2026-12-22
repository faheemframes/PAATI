-- Normalized SQLite schema for Paatti Scam Intelligence Pipeline
-- Stores synthetic multi-turn scam transcripts, validated extracted entities,
-- verbatim evidence mentions, derived links, and connected mule-ring assignments.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS conversations (
    id              TEXT PRIMARY KEY,
    persona         TEXT NOT NULL,
    ring_hint       TEXT,
    call_date       TEXT,
    is_synthetic    INTEGER NOT NULL DEFAULT 1,
    claimed_agency  TEXT,
    amount_inr      INTEGER,
    stage           TEXT,
    turn_count      INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS turns (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    turn_index      INTEGER NOT NULL,
    role            TEXT NOT NULL CHECK (role IN ('scammer', 'paatti')),
    text            TEXT NOT NULL,
    used_spoken_num INTEGER NOT NULL DEFAULT 0,
    UNIQUE (conversation_id, turn_index)
);

CREATE TABLE IF NOT EXISTS entities (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_type     TEXT NOT NULL CHECK (entity_type IN ('account_number', 'phone_number', 'upi_id', 'ifsc')),
    value           TEXT NOT NULL,
    node_id         TEXT NOT NULL UNIQUE,
    is_synthetic    INTEGER NOT NULL DEFAULT 1,
    first_seen_date TEXT,
    UNIQUE (entity_type, value)
);

CREATE TABLE IF NOT EXISTS entity_mentions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    entity_id       INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    turn_index      INTEGER NOT NULL,
    quote           TEXT NOT NULL,
    confirmed       INTEGER NOT NULL DEFAULT 0,
    extractor       TEXT NOT NULL DEFAULT 'paatti_rule_extractor',
    UNIQUE (conversation_id, entity_id, turn_index)
);

CREATE TABLE IF NOT EXISTS mule_rings (
    conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
    ring_id         TEXT NOT NULL,
    ring_size       INTEGER NOT NULL,
    is_multi_call   INTEGER NOT NULL
);

-- Derived analytic views (demonstrating multi-table SQL joins & aggregations)

CREATE VIEW IF NOT EXISTS v_shared_identifiers AS
SELECT
    e.entity_type,
    e.value,
    e.node_id,
    COUNT(DISTINCT em.conversation_id) AS call_count,
    GROUP_CONCAT(DISTINCT em.conversation_id) AS conversation_ids,
    MAX(em.confirmed) AS ever_confirmed
FROM entities e
JOIN entity_mentions em ON em.entity_id = e.id
GROUP BY e.id
HAVING COUNT(DISTINCT em.conversation_id) >= 2
ORDER BY call_count DESC, e.entity_type, e.value;

CREATE VIEW IF NOT EXISTS v_accounts_sharing_phone AS
SELECT DISTINCT
    p.value AS phone_number,
    a.value AS account_number,
    em_p.conversation_id
FROM entity_mentions em_p
JOIN entities p ON p.id = em_p.entity_id AND p.entity_type = 'phone_number'
JOIN entity_mentions em_a ON em_a.conversation_id = em_p.conversation_id
JOIN entities a ON a.id = em_a.entity_id AND a.entity_type = 'account_number'
ORDER BY p.value, a.value;

CREATE VIEW IF NOT EXISTS v_ring_summary AS
SELECT
    mr.ring_id,
    COUNT(DISTINCT mr.conversation_id) AS call_count,
    COUNT(DISTINCT e.id) AS unique_identifiers,
    SUM(CASE WHEN e.entity_type = 'account_number' THEN 1 ELSE 0 END) AS account_mentions,
    SUM(CASE WHEN e.entity_type = 'upi_id' THEN 1 ELSE 0 END) AS upi_mentions,
    SUM(CASE WHEN e.entity_type = 'phone_number' THEN 1 ELSE 0 END) AS phone_mentions,
    GROUP_CONCAT(DISTINCT mr.conversation_id) AS calls
FROM mule_rings mr
LEFT JOIN entity_mentions em ON em.conversation_id = mr.conversation_id
LEFT JOIN entities e ON e.id = em.entity_id
GROUP BY mr.ring_id
ORDER BY call_count DESC, mr.ring_id;

CREATE INDEX IF NOT EXISTS idx_turns_conv ON turns(conversation_id);
CREATE INDEX IF NOT EXISTS idx_mentions_conv ON entity_mentions(conversation_id);
CREATE INDEX IF NOT EXISTS idx_mentions_entity ON entity_mentions(entity_id);
CREATE INDEX IF NOT EXISTS idx_entities_type_val ON entities(entity_type, value);
