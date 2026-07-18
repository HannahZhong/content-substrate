# content-substrate — Architecture Overview

> **The offline data-refinement layer that turns messy human content — subtitles, EPUB/PDF books, chat exports, hand-written notes — into clean, chunked, vector-searchable rows in Postgres, so that every downstream AI app can retrieve knowledge without ever touching a raw file.**

> [!NOTE]
> This repository is the **shared ingestion foundation** underneath several of my other projects (flashcard app, code tutor, coaching app). It is deliberately scoped to *one job*: build the substrate. The apps that consume it are separate. This README documents the **architecture, the engineering trade-offs, and the data contract** — the source code is real and runnable on the bundled synthetic fixtures, but the actual source material (books, podcasts, transcripts, personal notes) is intentionally **not** committed.

---

## Table of Contents

1. [The Problem](#1-the-problem)
2. [System Architecture](#2-system-architecture)
3. [Key Engineering Decisions](#3-key-engineering-decisions)
4. [The Pipelines](#4-the-pipelines)
5. [The Data Contract](#5-the-data-contract)
6. [Data Quality by Design](#6-data-quality-by-design)
7. [Observability & Cost](#7-observability--cost)
8. [Run It Yourself](#8-run-it-yourself)
9. [Repository Layout](#9-repository-layout)
10. [Further Reading](#10-further-reading)

---

## 1. The Problem

I kept building AI apps — a flashcard app, a code tutor, a communication coach — and every single one started by re-solving the *same* unglamorous problem:

> How do I get from a pile of raw human content (a screenplay `.doc`, a stack of EPUBs, a year of chat history) to **clean, semantically chunked, correctly-embedded rows** I can run similarity search over?

That work is deceptively hard. EPUBs and PDFs have no reliable structure. Subtitles have timestamps; screenplays don't. Personal notes restate the same idea for months. Embed the wrong-sized vector, or embed with a mismatched model, and retrieval fails **silently** — it still returns rows, they're just wrong.

Doing this per-app meant the hard parts were **copy-pasted and subtly broken** in three places, and an improvement to one never reached the others.

**content-substrate fixes that by extracting ingestion into one place.** It is the *pre-project step* every app now depends on: producers write vectors here; consumers just query. The expensive, stateful, failure-prone work lives in one repo with its own cleaning rules, idempotency guarantees, and observability — and every downstream app inherits it for free.

---

## 2. System Architecture

content-substrate is an **offline batch layer**, not a service. There is no LLM deciding control flow — the pipelines are deterministic Python; the LLM is a *worker inside specific nodes* (refine, extract, adjudicate). The output is rows in Postgres + pgvector.

```mermaid
graph LR
    subgraph SRC[Raw Sources · never committed]
        S1[.doc / .srt / .vtt<br/>dialogue transcripts]
        S2[.epub / .pdf<br/>books]
        S3[.md / docs<br/>technical material]
        S4[Gemini / OneNote / Apple Notes<br/>reflections]
    end

    subgraph PIPES[content-substrate · this repo]
        P1(<b>transcript_pipeline</b><br/><i>scene detect + sliding window</i>):::pipe
        P2(<b>book_pipeline</b><br/><i>EPUB/PDF hierarchy + phrase extract</i>):::pipe
        P3(<b>structured_knowledge</b><br/><i>H1-H3 nodes + LLM review cards</i>):::pipe
        P4(<b>reflection_sessions</b><br/><i>refine + dedup + cluster</i>):::pipe
        EMB{{embedding.py<br/>single model, 1536-dim}}:::inv
    end

    subgraph DB[Postgres + pgvector · the substrate]
        T1[(transcript_chunks)]:::tbl
        T2[(book_chunks)]:::tbl
        T3[(context_nodes + cards)]:::tbl
        T4[(reflection_sessions)]:::tbl
        RPC[["search_*() SQL RPCs"]]:::rpc
    end

    subgraph APPS[Consumers · separate repos]
        A1[flashcard app]
        A2[code tutor]
        A3[coaching app]
    end

    S1 --> P1 --> EMB --> T1
    S2 --> P2 --> EMB --> T2
    S3 --> P3 --> EMB --> T3
    S4 --> P4 --> EMB --> T4
    T1 & T2 & T3 & T4 --> RPC --> A1 & A2 & A3

    classDef pipe fill:#f1f8e9,stroke:#4caf50,stroke-width:2px;
    classDef inv fill:#fff3cd,stroke:#d4a017,stroke-width:2px;
    classDef tbl fill:#e3f2fd,stroke:#1976d2,stroke-width:1px;
    classDef rpc fill:#e8daef,stroke:#6b4c8a,stroke-width:1px;
```

Four **producers** (the pipelines) feed one **substrate** (the tables), which many **consumers** (other apps, not in this repo) query through SQL RPCs. The full walkthrough is in [`docs/system-design.md`](./docs/system-design.md).

---

## 3. Key Engineering Decisions

### Decision 1 — One embedding model, enforced (the invariant everything rests on)

Cosine distance is only meaningful if both vectors come from the **same model in the same space**. Mix models and nearest-neighbor becomes noise — and the failure is *silent*. So the embedding model is defined **once** (`settings.subtext_embedding_model`, `text-embedding-3-small`, 1536-dim); no pipeline hardcodes it, the schema pins `vector(1536)`, and `verify_embedding_dimension()` fails loudly on a wrong-sized vector. Changing the model is a one-line edit that (by design) forces a full, safe rebuild of every table.

### Decision 2 — Chunking strategy is per-source, because "a unit of meaning" differs

A one-size chunker destroys retrieval quality. Each source gets a strategy matched to its natural unit:

- **Transcripts → sliding window.** A single line is meaningless alone; the pipeline keeps the target line *plus 3–5 lines of context before and 1–2 of reaction after*, so the chunk captures "what was said, in response to what, and how it landed."
- **Books → heading-aware (H1→H2→H3).** The author already grouped one complete idea per section. Respect that boundary instead of cutting every N characters mid-argument.
- **Docs → dual shape.** The same section becomes both a full-context RAG `context_node` *and* atomic spaced-repetition `cards` (LLM-extracted Q&A), because retrieval and review need different grains.
- **Reflections → refine + dedup + cluster.** Raw notes are noisy and repetitive; the value is the *distilled* insight, deduped across months of restating the same thing.

### Decision 3 — Adapter layers for inputs that don't fit the happy path

The clean strategies assume clean inputs; reality never cooperates. The load-bearing code is the normalization layer *before* the strategy:

- Books arrive as **EPUB or PDF**, not tidy Markdown. EPUB → real `<h1/h2/h3>` via `ebooklib`; PDF → **font-size heuristics** (`PyMuPDF`) because PDFs have no semantic headings.
- Transcripts might be **timestamp-free screenplays**, not `.srt`. Scene detection falls back from "time gap > 10s" to **structural cues** (`INT./EXT.`, `CUT TO:`, blank-line runs, `(V.O.)`).
- Reflections come from **three sources** (Gemini HTML, OneNote/Graph, Apple Notes) behind one interface, each with its own parser and a shared refine→vectorize→consolidate tail.

> This is the difference between a demo and a system: the interesting work is the 20% of inputs that break the happy path.

### Decision 4 — Everything is derived data, so everything is rebuildable

No table here is a source of truth — each is *derived* from raw content I still hold. That single property buys a lot: writes are **idempotent** (`ON CONFLICT` on a business key, so re-runs never duplicate), a chunking-strategy change is a `TRUNCATE` + re-run away, and I never fear "corrupting" the store because I can always regenerate it.

### Decision 5 — The LLM is a worker, never the orchestrator

Mechanical steps (parse, scene-detect, window, heading-split, upsert) are deterministic Python. Only *judgment* steps are LLM calls with structured outputs (refine a reflection, extract Q&A cards, adjudicate a near-duplicate, name a cluster). Keeping the model out of control flow is what makes a run debuggable: it either produced N clean rows or it didn't, and the counters tell you which stage lost them.

---

## 4. The Pipelines

| Pipeline | Input | Strategy | Output table(s) |
| --- | --- | --- | --- |
| [`material_ingestion/transcript_pipeline.py`](./pipelines/material_ingestion/transcript_pipeline.py) | `.doc` / `.srt` / `.vtt` dialogue | scene detection → sliding window (context + target + reaction) | `transcript_chunks` |
| [`material_ingestion/book_pipeline.py`](./pipelines/material_ingestion/book_pipeline.py) | `.epub` / `.pdf` | hierarchy normalization → section chunks → `Try saying:`/quote phrase extraction | `book_chunks` |
| [`structured_knowledge/`](./pipelines/structured_knowledge/) | `.md` / `.epub` / `.pdf` docs | H1→H2→H3 context nodes (RAG) + LLM-extracted review cards | `context_nodes`, `cards` |
| [`reflection_sessions/`](./pipelines/reflection_sessions/) | Gemini / OneNote / Apple Notes | parse → semantic chunk → LLM refine → vectorize → cross-source dedup → HDBSCAN cluster → enrich | `reflection_sessions` |

All four converge on the **same** `embedding.py` and the **same** 1536-dim contract.

---

## 5. The Data Contract

Consumers never re-implement retrieval. They call the SQL RPCs shipped in [`sql/012_create_material_search_functions.sql`](./sql/012_create_material_search_functions.sql):

```sql
-- Most relevant dialogue lines to a query vector, optionally filtered by speaker
SELECT * FROM search_transcript_chunks(
    query_embedding := $1,   -- MUST be text-embedding-3-small, 1536-dim
    match_threshold := 0.5,
    match_count     := 10,
    filter_speaker  := NULL
);
```

Each row carries retrieval metadata (`target_speaker`, `category`, `tag_path`) for *filtered* search, plus consumption columns (`usage_count`, `is_high_value`) so a consumer can weight the best material and penalize over-used material in a single query. The full contract — including the read-only-upstream rule — is in [`docs/cross-project-contract.md`](./docs/cross-project-contract.md).

---

## 6. Data Quality by Design

A vector store is global nearest-neighbor: every low-value row is a permanent chance to mis-retrieve. So cleaning is the foundation, not a polish step:

- **Noise stripped before embedding** — TOC/copyright/headers/OCR junk (books); subtitle tags and `[sound effects]` (transcripts).
- **Thin content dropped** — filler-only lines (`oh`/`hmm`), sub-`min_words` sections.
- **Degrade, don't crash** — <3-line scenes become one whole-scene chunk; over-long sections **soft-split at paragraph boundaries** (never mid-sentence) with cloned metadata.
- **Dedup with judgment** — reflections dedup cross-source (cosine ≥ 0.90 bumps a recurrence count) and in-batch (0.88), with an **LLM judge** on borderline pairs.

Details and rationale: [`docs/data-quality.md`](./docs/data-quality.md).

---

## 7. Observability & Cost

Every run emits the aggregate counters you actually watch in production — files parsed, chunks generated, dropped-as-noise, soft-splits, embedding calls, dedup ratio, clusters discovered. A sanitized sample run log is in [`examples/output/reflection_run_stats_sample.txt`](./examples/output/reflection_run_stats_sample.txt). Cost is controlled by **batching** embeddings and **skipping** unchanged content; the model registry in [`config_v2/settings.py`](./config_v2/settings.py) tracks per-model pricing so any job can be re-routed to a cheaper or local model with a one-line change.

---

## 8. Run It Yourself

The pipelines run on the **bundled synthetic fixtures** with no API keys and no database — the `--test` / `--dry-run` modes parse and chunk only:

```bash
pip install -r requirements.txt

# Transcript → scene chunks (prints a sample chunk with context; no DB, no embeddings)
python -m pipelines.material_ingestion.transcript_pipeline --test

# Technical doc → hierarchical context nodes (dry run shows the tag_path tree)
python -m pipelines.structured_knowledge.pipeline \
    --file examples/input/structured_knowledge_sample.md \
    --source-type documentation --base-tag "Difficult Conversations" \
    --min-words 10 --dry-run
```

To run the full path (embeddings + writes), copy `env.example` → `.env`, set `OPENAI_API_KEY` and `DATABASE_URL` (Postgres with the `vector` extension), and apply the migrations in [`sql/`](./sql/).

---

## 9. Repository Layout

```text
content-substrate/
├── README.md                        # This file — the showcase
├── requirements.txt
├── env.example                      # Config template (no secrets)
├── config_v2/
│   └── settings.py                  # Unified model registry + the 1536-dim invariant
├── pipelines/
│   ├── material_ingestion/          # transcript + book → transcript_chunks / book_chunks
│   ├── structured_knowledge/        # docs → context_nodes + review cards
│   └── reflection_sessions/         # chat/notes → refined, deduped, clustered insights
├── lib/db/                          # Postgres/pgvector client (Supabase-compatible shim)
├── sql/                             # Migrations + vector-search RPC functions
├── docs/
│   ├── system-design.md             # How & why it's structured this way
│   ├── data-quality.md              # Cleaning, drop rules, dedup
│   └── cross-project-contract.md    # The "public API" consumers depend on
└── examples/
    ├── input/                       # Tiny SYNTHETIC fixtures (no real source material)
    └── output/                      # Sanitized sample rows + a run log
```

---

## 10. Further Reading

- **[System Design](./docs/system-design.md)** — the producer/substrate/consumer model, the embedding invariant, per-source chunking, and adapter layers.
- **[Data Quality](./docs/data-quality.md)** — why cleaning matters more in a vector store, and every drop/degrade/dedup rule.
- **[Cross-Project Contract](./docs/cross-project-contract.md)** — the tables and SQL RPCs downstream apps build on, and the rules they must honor.
