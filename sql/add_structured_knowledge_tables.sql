-- =============================================================================
-- Structured Knowledge Pipeline: Context Nodes & Review Card Extensions
-- =============================================================================
-- Run this in Supabase SQL Editor AFTER setup_vector_db.sql and
-- update_vector_dimension.sql have been applied.
--
-- Creates:
--   1. context_nodes table (hierarchical document chunks for RAG)
--   2. New columns on cards (parent_node_id, prerequisite_keywords, knowledge_gaps)
--   3. FTS tsvector column + trigger on cards
--   4. hybrid_search_cards() function (vector + full-text search)
--   5. search_context_nodes() function
-- =============================================================================


-- ---------------------------------------------------------------------------
-- 1. context_nodes — stores hierarchical document chunks
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS context_nodes (
    node_id    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),

    content       TEXT NOT NULL,
    tag_path      TEXT[] DEFAULT '{}',

    source_file   TEXT,
    source_type   TEXT CHECK (source_type IN ('book', 'documentation')),
    heading_level INTEGER,
    heading_title TEXT,
    parent_node_id UUID REFERENCES context_nodes(node_id),
    word_count    INTEGER,

    embedding     vector(1536)
);

CREATE INDEX IF NOT EXISTS context_nodes_tag_path_idx
    ON context_nodes USING GIN (tag_path);
CREATE INDEX IF NOT EXISTS context_nodes_source_idx
    ON context_nodes(source_file);
CREATE INDEX IF NOT EXISTS context_nodes_parent_idx
    ON context_nodes(parent_node_id);
CREATE INDEX IF NOT EXISTS context_nodes_embedding_idx
    ON context_nodes USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Reuse the updated_at trigger function created by setup_vector_db.sql
CREATE TRIGGER update_context_nodes_updated_at
    BEFORE UPDATE ON context_nodes
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- RLS
ALTER TABLE context_nodes ENABLE ROW LEVEL SECURITY;

CREATE POLICY "Allow all for authenticated users on context_nodes"
    ON context_nodes FOR ALL TO authenticated
    USING (true) WITH CHECK (true);

CREATE POLICY "Allow read for anonymous users on context_nodes"
    ON context_nodes FOR SELECT TO anon
    USING (true);


-- ---------------------------------------------------------------------------
-- 2. Extend cards table for Review Card fields
-- ---------------------------------------------------------------------------

ALTER TABLE cards
    ADD COLUMN IF NOT EXISTS parent_node_id UUID REFERENCES context_nodes(node_id);

ALTER TABLE cards
    ADD COLUMN IF NOT EXISTS prerequisite_keywords TEXT[] DEFAULT '{}';

ALTER TABLE cards
    ADD COLUMN IF NOT EXISTS knowledge_gaps TEXT[] DEFAULT '{}';

CREATE INDEX IF NOT EXISTS cards_parent_node_idx
    ON cards(parent_node_id);
CREATE INDEX IF NOT EXISTS cards_prereq_idx
    ON cards USING GIN (prerequisite_keywords);


-- ---------------------------------------------------------------------------
-- 3. FTS: weighted tsvector column + auto-update trigger
-- ---------------------------------------------------------------------------

ALTER TABLE cards
    ADD COLUMN IF NOT EXISTS fts_vector tsvector;

CREATE OR REPLACE FUNCTION cards_fts_trigger_fn()
RETURNS TRIGGER AS $$
BEGIN
    NEW.fts_vector :=
        setweight(to_tsvector('english', COALESCE(NEW.title, '')), 'A') ||
        setweight(to_tsvector('english',
            COALESCE(NEW.category, '') || ' ' ||
            COALESCE(array_to_string(NEW.prerequisite_keywords, ' '), '')
        ), 'B') ||
        setweight(to_tsvector('english', COALESCE(NEW.content, '')), 'D');
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS cards_fts_update ON cards;
CREATE TRIGGER cards_fts_update
    BEFORE INSERT OR UPDATE ON cards
    FOR EACH ROW
    EXECUTE FUNCTION cards_fts_trigger_fn();

CREATE INDEX IF NOT EXISTS cards_fts_idx ON cards USING GIN (fts_vector);

-- Backfill existing rows so they get a tsvector
UPDATE cards SET updated_at = NOW() WHERE fts_vector IS NULL;


-- ---------------------------------------------------------------------------
-- 4. hybrid_search_cards() — vector similarity + full-text ranking
-- ---------------------------------------------------------------------------

CREATE OR REPLACE FUNCTION hybrid_search_cards(
    query_embedding   vector(1536),
    query_text        text,
    match_count       int   DEFAULT 10,
    vector_weight     float DEFAULT 0.7,
    fts_weight        float DEFAULT 0.3,
    filter_category   text  DEFAULT NULL
)
RETURNS TABLE (
    id                    UUID,
    title                 TEXT,
    content               TEXT,
    source                TEXT,
    category              TEXT,
    tag_path              TEXT[],
    prerequisite_keywords TEXT[],
    knowledge_gaps        TEXT[],
    parent_node_id        UUID,
    metadata              JSONB,
    similarity            float
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        c.id,
        c.title,
        c.content,
        c.source,
        c.category,
        c.tag_path,
        c.prerequisite_keywords,
        c.knowledge_gaps,
        c.parent_node_id,
        c.metadata,
        (
            vector_weight * GREATEST(1 - (c.embedding <=> query_embedding), 0) +
            fts_weight * COALESCE(
                ts_rank(c.fts_vector, plainto_tsquery('english', query_text)), 0
            )
        ) AS similarity
    FROM cards c
    WHERE
        (filter_category IS NULL OR c.category = filter_category)
        AND c.embedding IS NOT NULL
    ORDER BY similarity DESC
    LIMIT match_count;
END;
$$;


-- ---------------------------------------------------------------------------
-- 5. search_context_nodes() — vector search over context nodes
-- ---------------------------------------------------------------------------

CREATE OR REPLACE FUNCTION search_context_nodes(
    query_embedding   vector(1536),
    match_threshold   float DEFAULT 0.5,
    match_count       int   DEFAULT 5,
    filter_source     text  DEFAULT NULL
)
RETURNS TABLE (
    node_id       UUID,
    content       TEXT,
    tag_path      TEXT[],
    source_file   TEXT,
    heading_title TEXT,
    similarity    float
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        cn.node_id,
        cn.content,
        cn.tag_path,
        cn.source_file,
        cn.heading_title,
        1 - (cn.embedding <=> query_embedding) AS similarity
    FROM context_nodes cn
    WHERE
        (filter_source IS NULL OR cn.source_file = filter_source)
        AND cn.embedding IS NOT NULL
        AND (1 - (cn.embedding <=> query_embedding)) > match_threshold
    ORDER BY cn.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;
