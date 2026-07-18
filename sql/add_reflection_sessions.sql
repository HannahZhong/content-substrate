-- =============================================================================
-- Reflection Sessions: Self-Awareness & Pattern Tracking
-- =============================================================================
-- Run in Supabase SQL Editor AFTER setup_vector_db.sql and
-- update_vector_dimension.sql have been applied.
--
-- Creates:
--   1. reflection_sessions table (cleaned diary / self-reflection chunks)
--   2. HNSW index on embedding column (1536-dim, cosine)
--   3. search_reflection_sessions() vector search function
--   4. RLS policies
-- =============================================================================


-- ---------------------------------------------------------------------------
-- 1. reflection_sessions — stores cleaned self-reflection chunks
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS reflection_sessions (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    -- Preserved raw text: emotional language, complaints, trauma vocabulary intact
    raw_input       TEXT NOT NULL,

    -- AI-distilled high-signal summary for embedding
    refined_insight TEXT,

    -- Behavioral pattern label from personal dictionary
    pattern_type    TEXT,

    -- Objective trigger event stripped of emotional modifiers
    trigger_event   TEXT,

    -- Domain classification
    domain          TEXT CHECK (domain IN (
        '职场', '原生家庭', '亲密关系', '自我实现',
        '财务', '健康', '学习成长', '社交', '其他'
    )),

    -- Embedding of refined_insight (NOT raw_input) — 1536-dim OpenAI
    embedding       vector(1536),

    -- Metadata
    source_file     TEXT,
    chunk_index     INTEGER,
    prompt_text     TEXT,           -- original Gemini prompt
    session_topic   TEXT,           -- topic grouping for multi-turn conversations

    -- created_at = REAL historical timestamp from diary, NOT ingestion time
    created_at      TIMESTAMPTZ NOT NULL,
    ingested_at     TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);


-- ---------------------------------------------------------------------------
-- 2. Indexes
-- ---------------------------------------------------------------------------

CREATE INDEX IF NOT EXISTS reflection_sessions_domain_idx
    ON reflection_sessions(domain);

CREATE INDEX IF NOT EXISTS reflection_sessions_pattern_idx
    ON reflection_sessions(pattern_type);

CREATE INDEX IF NOT EXISTS reflection_sessions_created_idx
    ON reflection_sessions(created_at);

CREATE INDEX IF NOT EXISTS reflection_sessions_embedding_idx
    ON reflection_sessions USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);


-- ---------------------------------------------------------------------------
-- 3. updated_at trigger (reuses existing function from setup_vector_db.sql)
-- ---------------------------------------------------------------------------

CREATE TRIGGER update_reflection_sessions_updated_at
    BEFORE UPDATE ON reflection_sessions
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();


-- ---------------------------------------------------------------------------
-- 4. RLS
-- ---------------------------------------------------------------------------

ALTER TABLE reflection_sessions ENABLE ROW LEVEL SECURITY;

CREATE POLICY "Allow all for authenticated users on reflection_sessions"
    ON reflection_sessions FOR ALL TO authenticated
    USING (true) WITH CHECK (true);

CREATE POLICY "Allow read for anonymous users on reflection_sessions"
    ON reflection_sessions FOR SELECT TO anon
    USING (true);


-- ---------------------------------------------------------------------------
-- 5. search_reflection_sessions() — vector search
-- ---------------------------------------------------------------------------

CREATE OR REPLACE FUNCTION search_reflection_sessions(
    query_embedding   vector(1536),
    match_threshold   float DEFAULT 0.5,
    match_count       int   DEFAULT 10,
    filter_domain     text  DEFAULT NULL,
    filter_pattern    text  DEFAULT NULL
)
RETURNS TABLE (
    id              UUID,
    refined_insight TEXT,
    pattern_type    TEXT,
    trigger_event   TEXT,
    domain          TEXT,
    created_at      TIMESTAMPTZ,
    similarity      float
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        rs.id,
        rs.refined_insight,
        rs.pattern_type,
        rs.trigger_event,
        rs.domain,
        rs.created_at,
        1 - (rs.embedding <=> query_embedding) AS similarity
    FROM reflection_sessions rs
    WHERE
        rs.embedding IS NOT NULL
        AND (filter_domain IS NULL OR rs.domain = filter_domain)
        AND (filter_pattern IS NULL OR rs.pattern_type = filter_pattern)
        AND (1 - (rs.embedding <=> query_embedding)) > match_threshold
    ORDER BY rs.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;
