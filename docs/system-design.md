# System Design

This document explains *how* content-substrate is put together and *why* it is
structured that way. It assumes you've read the top-level [`README.md`](../README.md).

---

## 1. The mental model: one substrate, many producers, many consumers

content-substrate is an **offline batch layer**. It does exactly one job:

> Take heterogeneous, messy human content (subtitles, EPUB/PDF books, chat
> exports, hand-written notes) and turn it into **clean, chunked, vectorized rows
> in Postgres** that downstream apps can retrieve against — without any of those
> apps ever touching a raw file or an ingestion detail.

```
PRODUCERS (this repo)                 SUBSTRATE (Postgres + pgvector)        CONSUMERS (other apps)
──────────────────────                ───────────────────────────────       ──────────────────────
transcript_pipeline  ─┐                ┌─ transcript_chunks (vector 1536)  ─┐
book_pipeline        ─┼──ingest──▶     ├─ book_chunks       (vector 1536)  ─┼─▶  flashcard app
structured_knowledge ─┤                ├─ context_nodes     (vector 1536)  ─┤     tutor app
reflection_sessions  ─┘                └─ cards / reflection_sessions      ─┘     coaching app
```

The consumers are **not** in this repo. They query the tables (or the SQL RPCs
in [`sql/012_create_material_search_functions.sql`](../sql/012_create_material_search_functions.sql))
and never re-implement parsing, cleaning, or embedding. That separation is the
entire point: ingestion is hard, stateful, and slow; retrieval should be trivial.

---

## 2. The one invariant everything depends on

**Every vector in every table is produced by the same embedding model at the
same dimension** (`text-embedding-3-small`, 1536-dim).

This is not a style preference — it is a *correctness* requirement. Cosine
distance between two vectors is only meaningful if both were produced by the same
model in the same vector space. If `book_chunks` were embedded with model A and a
query vector came from model B, the "nearest neighbor" it returns is
statistically indistinguishable from noise, and the failure is **silent** — the
query still returns rows, they're just wrong.

Two guardrails enforce this:

1. **Single source of truth.** No pipeline hardcodes a model name. They all call
   `settings.get_model_config("embed")` / `settings.subtext_embedding_model`
   ([`config_v2/settings.py`](../config_v2/settings.py)). Changing the model is a
   one-line edit in one place.
2. **A dimension assertion.** `embedding.py` exposes
   `verify_embedding_dimension()`, and the schema pins `vector(1536)`, so a
   wrong-sized vector fails loudly at write time instead of silently at read time.

> If the model ever changes, **all** tables must be re-embedded together. Because
> every table here is *derived data* (see §5), a full rebuild is safe and cheap
> — that is a deliberate design affordance, not an accident.

---

## 3. Why chunking strategy is per-source, not one-size-fits-all

A naive pipeline embeds whole documents, or blindly cuts every N characters. Both
destroy retrieval quality. content-substrate uses a **different chunking strategy
per source type**, because the "natural unit of meaning" differs:

| Source | Natural unit | Strategy | Why |
|---|---|---|---|
| Dialogue transcript | a line *in context* | **Sliding window**: target line + 3–5 lines before + 1–2 after | A single quip is meaningless alone; its meaning lives in what preceded and how the other person reacted. |
| Structured book | an author's section | **Heading-aware (H1→H2→H3)** | The author already grouped one complete idea per section; respect that boundary instead of cutting mid-argument. |
| Technical doc | a section, split into RAG node + review card | **Hierarchical nodes + LLM-extracted Q&A** | RAG needs full context; spaced-repetition needs atomic questions. Same source, two derived shapes. |
| Chat / notes | one reflective "unit" | **Semantic chunk → LLM refine → dedup → cluster** | Raw chat is noisy and repetitive; the value is the *distilled insight*, deduped across months of restating the same thing. |

Each strategy carries **metadata down with the content** (speaker, scene id,
chapter/category/sub-category, tag_path). That metadata is what lets a consumer
do *filtered* vector search — "find the most relevant line **spoken by X**" or
"search only within **category = Pushback**" — instead of pure nearest-neighbor.

---

## 4. Adapter layers: the code that survives contact with reality

The clean strategies above assume clean inputs. Real inputs are never clean. The
most load-bearing code in this repo is the **adapter layer** that normalizes
reality *before* the strategy runs:

- The book path is written against "H1/H2/H3 hierarchy", but real files arrive as
  **EPUB or PDF**. So `book_pipeline.py` normalizes first: EPUB via `ebooklib` +
  `BeautifulSoup` (real `<h1>/<h2>/<h3>` tags), PDF via `PyMuPDF` **font-size
  heuristics** (largest span → H1, next → H2, …) because PDFs have no semantic
  headings at all.
- The transcript path is written against timestamped `.srt`/`.vtt`, but a real
  source might be a **timestamp-free `.doc` screenplay**. So there's a scene
  detector that falls back from "gap > 10s" to **structural cues** (`INT./EXT.`,
  `CUT TO:`, blank-line runs, `(V.O.)` markers) — see `is_scene_boundary()`.
- The reflection path accepts **three different sources** (Gemini HTML export,
  OneNote via Microsoft Graph, Apple Notes markdown) behind one interface, each
  with its own parser but a shared refine → vectorize → consolidate tail.

This is the difference between a demo and a system: the interesting engineering is
in the 20% of inputs that don't fit the happy path.

---

## 5. Idempotency, rebuildability, observability

Because ingestion is expensive (LLM + embedding API calls), the pipelines are
built to be **re-run safely**:

- **Idempotent writes.** Every table has a business unique key and writes use
  `ON CONFLICT DO NOTHING` / `DO UPDATE`. Re-running a book or an episode does not
  create duplicate rows. (See the `UNIQUE(...)` constraints in `sql/`.)
- **Derived-data discipline.** Every table here is *derived* from a raw source you
  still have. Nothing in the substrate is a source of truth. That means a
  chunking-strategy change is a `TRUNCATE` + re-run away — you never fear
  "corrupting" data because you can always regenerate it.
- **Batch + skip.** Embeddings are batched (100/transcript, 50/book) and unchanged
  content is skipped, to control cost.
- **Observability by counters.** Each run emits aggregate stats — files parsed,
  chunks generated, dropped-as-noise, soft-splits, embedding calls, dedup ratio,
  clusters discovered (see
  [`examples/output/reflection_run_stats_sample.txt`](../examples/output/reflection_run_stats_sample.txt)).
  These are the numbers you actually watch in production to know whether a cleaning
  rule regressed.

---

## 6. Where the LLM sits (and where it deliberately doesn't)

The LLM is a **worker inside specific nodes**, never the control flow:

- **Mechanical steps** (parse, scene-detect, sliding-window, heading-split,
  idempotent upsert) are plain deterministic Python. No model, no temperature, no
  drift.
- **Judgment steps** (refine a raw reflection into a structured insight, extract
  Q&A review cards, adjudicate whether two near-duplicate chunks are truly the same
  point, name a cluster) are LLM calls with structured outputs.

Keeping the LLM out of orchestration is what makes the system debuggable: a run
either produced N clean rows or it didn't, and the counters + intermediate JSON
tell you exactly which stage lost them.
