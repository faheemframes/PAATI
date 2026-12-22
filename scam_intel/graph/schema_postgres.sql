-- PostgreSQL-compatible equivalent schema for production deployment
-- (SQLite schema.sql is executed by default for zero-config local/portfolio reproducibility.)

CREATE TABLE IF NOT EXISTS conversations (
    id              TEXT PRIMARY KEY,
    persona         TEXT NOT NULL,
    ring_hint       TEXT,
    call_date       DATE,
    is_synthetic    BOOLEAN NOT NULL DEFAULT TRUE,
    claimed_agency  TEXT,
    amount_inr      BIGINT,
    stage           TEXT,
    turn_count      INTEGER NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS turns (
    id              BIGSERIAL PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    turn_index      INTEGER NOT NULL,
    role            TEXT NOT NULL CHECK (role IN ('scammer', 'paatti')),
    text            TEXT NOT NULL,
    used_spoken_num BOOLEAN NOT NULL DEFAULT FALSE,
    UNIQUE (conversation_id, turn_index)
);

CREATE TABLE IF NOT EXISTS entities (
    id              BIGSERIAL PRIMARY KEY,
    entity_type     TEXT NOT NULL CHECK (entity_type IN ('account_number', 'phone_number', 'upi_id', 'ifsc')),
    value           TEXT NOT NULL,
    node_id         TEXT NOT NULL UNIQUE,
    is_synthetic    BOOLEAN NOT NULL DEFAULT TRUE,
    first_seen_date DATE,
    UNIQUE (entity_type, value)
);

CREATE TABLE IF NOT EXISTS entity_mentions (
    id              BIGSERIAL PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    entity_id       BIGINT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    turn_index      INTEGER NOT NULL,
    quote           TEXT NOT NULL,
    confirmed       BOOLEAN NOT NULL DEFAULT FALSE,
    extractor       TEXT NOT NULL DEFAULT 'paatti_rule_extractor',
    UNIQUE (conversation_id, entity_id, turn_index)
);

CREATE TABLE IF NOT EXISTS mule_rings (
    conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
    ring_id         TEXT NOT NULL,
    ring_size       INTEGER NOT NULL,
    is_multi_call   BOOLEAN NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_turns_conv ON turns(conversation_id);
CREATE INDEX IF NOT EXISTS idx_mentions_conv ON entity_mentions(conversation_id);
CREATE INDEX IF NOT EXISTS idx_mentions_entity ON entity_mentions(entity_id);
CREATE INDEX IF NOT EXISTS idx_entities_type_val ON entities(entity_type, value);
