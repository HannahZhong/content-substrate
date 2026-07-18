# Cross-Project Contract

content-substrate is the **shared upstream** for several separate applications.
This document is the contract those apps rely on. It's the "public API" of the
substrate — even though that API is just tables + a few SQL functions.

---

## 1. What consumers get

Consumers query these tables (defined in [`sql/`](../sql/)):

| Table | Produced by | Grain | Key columns for retrieval |
|---|---|---|---|
| `transcript_chunks` | `material_ingestion/transcript_pipeline.py` | one dialogue moment (windowed) | `full_chunk`, `target_speaker`, `embedding` |
| `book_chunks` | `material_ingestion/book_pipeline.py` | one book section | `chunk_content`, `example_phrases`, `category`, `embedding` |
| `context_nodes` | `structured_knowledge/pipeline.py` | one doc section (RAG) | `content`, `tag_path`, `embedding` |
| `cards` | `structured_knowledge/pipeline.py` | one review question | `question`, `answer`, `prerequisite_keywords` |
| `reflection_sessions` | `reflection_sessions/pipeline.py` | one distilled insight | `refined_insight`, `pattern_type`, `embedding` |

## 2. How consumers query (don't re-implement retrieval)

The substrate ships **SQL RPC functions** so every consumer runs identical,
correct vector search instead of hand-rolling `<=>` operators:

```sql
-- Find the most relevant dialogue lines to a query vector, optionally by speaker
SELECT * FROM search_transcript_chunks(
    query_embedding := $1,   -- 1536-dim vector, SAME model as ingestion
    match_threshold := 0.5,
    match_count     := 10,
    filter_speaker  := NULL
);

-- Find the most relevant book sections, optionally within one category
SELECT * FROM search_book_chunks(
    query_embedding := $1,
    match_threshold := 0.5,
    match_count     := 10,
    filter_category := 'Pushback'
);
```

Both are defined in
[`sql/012_create_material_search_functions.sql`](../sql/012_create_material_search_functions.sql).
They return a `similarity` score and the consumption columns, so a consumer can
weight by `is_high_value` and penalize by `usage_count` in one pass.

## 3. The rules a consumer must honor

1. **Use the same embedding model for the query vector.** `text-embedding-3-small`,
   1536-dim. This is the invariant from
   [system-design §2](./system-design.md#2-the-one-invariant-everything-depends-on).
   A mismatched query model returns confident nonsense.
2. **Treat upstream sources as read-only.** Some tables (e.g. an externally-owned
   `reflection_sessions` in the original deployment) are maintained by a *different*
   app. A consumer may `SELECT` from them but must never `INSERT/UPDATE/DELETE`.
   Consumption tracking is written only to tables this substrate owns.
3. **Don't cache stale vectors.** If the substrate is re-embedded (model change),
   any consumer holding onto old query vectors must regenerate them.

## 4. Why this boundary is valuable

Because ingestion lives here and retrieval lives downstream:

- A new app (say, a tutoring app) can launch **without** re-solving EPUB parsing,
  scene detection, or dedup — it just runs `search_book_chunks(...)`.
- An ingestion improvement (a better cleaning rule, a new source adapter) benefits
  **every** downstream app at once, with no changes on their side.
- The expensive, stateful, failure-prone work is isolated in one place with its own
  observability, instead of being copy-pasted (and subtly broken) into each app.

This is the same reason a company centralizes its data platform: the pre-project
foundation is built once, correctly, and everything else is built on top of it.
