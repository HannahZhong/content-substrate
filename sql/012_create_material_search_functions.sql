-- =============================================================================
-- Migration 012: Create material search RPC functions
-- =============================================================================

-- 1. search_transcript_chunks
CREATE OR REPLACE FUNCTION search_transcript_chunks(
    query_embedding vector(1536),
    match_threshold float DEFAULT 0.5,
    match_count     int   DEFAULT 10,
    filter_speaker  text  DEFAULT NULL
)
RETURNS TABLE (
    id             UUID,
    scene_id       TEXT,
    target_speaker TEXT,
    full_chunk     TEXT,
    is_high_value  BOOLEAN,
    usage_count    INTEGER,
    similarity     float
)
LANGUAGE plpgsql AS $$
BEGIN
    RETURN QUERY
    SELECT tc.id, tc.scene_id, tc.target_speaker, tc.full_chunk,
           tc.is_high_value, tc.usage_count,
           1 - (tc.embedding <=> query_embedding) AS similarity
    FROM transcript_chunks tc
    WHERE tc.embedding IS NOT NULL
      AND (filter_speaker IS NULL OR tc.target_speaker = filter_speaker)
      AND (1 - (tc.embedding <=> query_embedding)) > match_threshold
    ORDER BY tc.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;

-- 2. search_book_chunks
CREATE OR REPLACE FUNCTION search_book_chunks(
    query_embedding vector(1536),
    match_threshold float DEFAULT 0.5,
    match_count     int   DEFAULT 10,
    filter_category text  DEFAULT NULL
)
RETURNS TABLE (
    id             UUID,
    book_title     TEXT,
    chapter_name   TEXT,
    category       TEXT,
    sub_category   TEXT,
    chunk_content  TEXT,
    example_phrases TEXT[],
    is_high_value  BOOLEAN,
    usage_count    INTEGER,
    similarity     float
)
LANGUAGE plpgsql AS $$
BEGIN
    RETURN QUERY
    SELECT bc.id, bc.book_title, bc.chapter_name, bc.category, bc.sub_category,
           bc.chunk_content, bc.example_phrases,
           bc.is_high_value, bc.usage_count,
           1 - (bc.embedding <=> query_embedding) AS similarity
    FROM book_chunks bc
    WHERE bc.embedding IS NOT NULL
      AND (filter_category IS NULL OR bc.category = filter_category)
      AND (1 - (bc.embedding <=> query_embedding)) > match_threshold
    ORDER BY bc.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;
