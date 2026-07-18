-- =============================================================================
-- Migration 010: Create transcript_chunks table
-- =============================================================================

-- Enable pgvector extension if not already enabled
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS transcript_chunks (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    show_name         TEXT NOT NULL,
    season            INTEGER NOT NULL,
    episode           INTEGER NOT NULL,
    scene_id          TEXT NOT NULL,          -- Format like 'S01E01_Scene_04'
    
    -- Chunk content
    target_speaker    TEXT NOT NULL,          -- Core sentence speaker (e.g., 'Bree')
    context_text      TEXT,                   -- Preceding context
    target_text       TEXT NOT NULL,          -- Core sentence
    reaction_text     TEXT,                   -- Reaction after
    full_chunk        TEXT NOT NULL,          -- Full concatenated text
    embedding         vector(1536),           -- Vector for full_chunk
    
    -- Consumption tracking & high value marker (v2)
    usage_count       INTEGER DEFAULT 0,      -- Times consumed by the generation engine
    is_high_value     BOOLEAN DEFAULT false,  -- Marker for high-value corporate speak / subtext
    
    created_at        TIMESTAMPTZ DEFAULT NOW(),
    updated_at        TIMESTAMPTZ DEFAULT NOW(),
    
    -- Idempotency constraint
    UNIQUE (show_name, season, episode, scene_id, target_text)
);

-- Indexes
CREATE INDEX IF NOT EXISTS transcript_chunks_embedding_idx
    ON transcript_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS transcript_chunks_scene_idx
    ON transcript_chunks (show_name, season, episode, scene_id);

CREATE INDEX IF NOT EXISTS transcript_chunks_highvalue_idx
    ON transcript_chunks (is_high_value) WHERE is_high_value = true;

-- Trigger for updated_at
DROP TRIGGER IF EXISTS update_transcript_chunks_updated_at ON transcript_chunks;
CREATE TRIGGER update_transcript_chunks_updated_at
    BEFORE UPDATE ON transcript_chunks
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();
