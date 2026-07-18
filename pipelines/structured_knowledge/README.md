# Structured Knowledge Ingestion Pipeline

Processes technical books and documentation into hierarchical **Context Nodes** and spaced-repetition **Review Cards** with prerequisite tracking.

## Data Model

```
Context_Node (1) ──→ (N) Review_Card
     │                      │
     │  content (RAG only)  │  question / answer (spaced repetition)
     │  tag_path []         │  prerequisite_keywords []
     │  embedding           │  knowledge_gaps []
     │                      │  parent_node_id → Context_Node
     └──────────────────────┘
```

**Context Nodes** store complete section text for RAG retrieval — they do **not** enter the review queue.

**Review Cards** are LLM-extracted assessment questions linked back to their source node, enriched with prerequisite keywords and predicted knowledge gaps.

## Pipeline Steps

| Step | What happens | Output |
|------|-------------|--------|
| 1. Hierarchical Chunking | Parse Markdown/EPUB/PDF by heading levels (H1→H2→H3) | `ContextNode` objects with `tag_path` |
| 2. Embed Nodes | `text-embedding-3-small` (1536-dim) | Vectors for RAG retrieval |
| 3. Upload Nodes | Upsert to `context_nodes` table | Supabase rows |
| 4. LLM Extraction | `gpt-4o-mini` generates Q&A cards per node | `ReviewCard` objects |
| 5. Embed Cards | Embedding includes title + tag_path + prerequisites + Q&A | Vectors for hybrid search |
| 6. Save & Upload | JSON artifacts + Supabase `cards` table upsert | Persisted data |

## Setup

Run the SQL migration in **Supabase SQL Editor** before first use:

```sql
-- database/add_structured_knowledge_tables.sql
-- Creates: context_nodes table, cards extensions, FTS trigger, hybrid search function
```

## Usage

```bash
# Place input files in input/structured_knowledge/<topic>/
# Supported formats: .md, .epub, .pdf

# Process markdown documentation
python -m pipelines.structured_knowledge.pipeline \
    --dir input/structured_knowledge/terraform/ \
    --source-type documentation --base-tag "Terraform"

# Process a book (EPUB or PDF)
python -m pipelines.structured_knowledge.pipeline \
    --file input/structured_knowledge/ai_engineering.epub \
    --source-type book --base-tag "AI Engineering"

# Dry run (parse only, no API calls)
python -m pipelines.structured_knowledge.pipeline \
    --dir input/structured_knowledge/my_docs/ --dry-run

# Nodes only (skip LLM card extraction)
python -m pipelines.structured_knowledge.pipeline \
    --dir input/structured_knowledge/my_docs/ --skip-extraction

# JSON only (skip Supabase upload)
python -m pipelines.structured_knowledge.pipeline \
    --dir input/structured_knowledge/my_docs/ --skip-upload
```

## CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--file` | — | Single input file (.md / .epub / .pdf) |
| `--dir` | — | Directory to scan recursively |
| `--source-type` | `book` | `book` or `documentation` |
| `--base-tag` | auto | Root tag for hierarchy (e.g., `"Terraform"`) |
| `--model` | `gpt-4o-mini` | Model key for card extraction |
| `--min-words` | `50` | Min words for a section to become a node |
| `--dry-run` | off | Parse only, no API calls |
| `--skip-upload` | off | Save JSON, skip Supabase |
| `--skip-embeddings` | off | Skip all embedding generation |
| `--skip-extraction` | off | Skip LLM card extraction |

## FTS & Hybrid Search

The SQL migration adds a `fts_vector` tsvector column to `cards` with weighted fields:

| Weight | Fields |
|--------|--------|
| **A** | `title` |
| **B** | `category`, `prerequisite_keywords` |
| **D** | `content` |

The `hybrid_search_cards(query_embedding, query_text)` function blends vector similarity (70%) with FTS ranking (30%), ensuring prerequisite cards surface alongside direct matches.

## Output

JSON artifacts are saved to `output/processed_cards/`:

- `sk_nodes_<timestamp>.json` — serialized Context Nodes
- `sk_cards_<timestamp>.json` — serialized Review Cards

## File Structure

```
pipelines/structured_knowledge/
├── README.md          # this file
├── __init__.py        # public API exports
├── chunker.py         # ContextNode + hierarchical parsing
├── extractor.py       # ReviewCard + LLM extraction prompt
└── pipeline.py        # orchestrator + CLI entry point
```
