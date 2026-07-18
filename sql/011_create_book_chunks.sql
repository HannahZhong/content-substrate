-- =============================================================================
-- Migration 011: Create book_chunks table
-- =============================================================================

-- Enable pgvector extension if not already enabled
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS book_chunks (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    book_title        TEXT NOT NULL,
    author            TEXT,
    
    -- Hierarchy & Taxonomy Metadata
    chapter_name      TEXT NOT NULL,          -- H1
    category          TEXT,                   -- H2
    sub_category      TEXT,                   -- H3
    
    -- Chunk content
    chunk_content     TEXT NOT NULL,          -- Core theory/text under this hierarchy
    example_phrases   TEXT[],                 -- Extracted ready-to-use phrases (array)
    embedding         vector(1536),           -- Mixed vector (chunk_content + example_phrases)
    
    -- Consumption tracking & high value marker (v2)
    usage_count       INTEGER DEFAULT 0,      -- Times consumed by the system
    is_high_value     BOOLEAN DEFAULT false,  -- Marker for universal DE corporate speak phrases
    
    created_at        TIMESTAMPTZ DEFAULT NOW(),
    updated_at        TIMESTAMPTZ DEFAULT NOW(),
    
    -- Idempotency constraint (hash could be used, but unique constraint on taxonomy is a good start)
    UNIQUE (book_title, chapter_name, category, sub_category)
);

-- Indexes
CREATE INDEX IF NOT EXISTS book_chunks_embedding_idx
    ON book_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS book_chunks_category_idx
    ON book_chunks (category, sub_category);

CREATE INDEX IF NOT EXISTS book_chunks_phrases_idx
    ON book_chunks USING gin (example_phrases);

CREATE INDEX IF NOT EXISTS book_chunks_highvalue_idx
    ON book_chunks (is_high_value) WHERE is_high_value = true;

-- Trigger for updated_at
DROP TRIGGER IF EXISTS update_book_chunks_updated_at ON book_chunks;
CREATE TRIGGER update_book_chunks_updated_at
    BEFORE UPDATE ON book_chunks
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();
