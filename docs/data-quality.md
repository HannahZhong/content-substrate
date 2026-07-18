# Data Quality & Cleaning

A vector database is only as good as the junk you keep *out* of it. Vector search
is global nearest-neighbor: every low-value row you ingest is a permanent
opportunity to mis-retrieve. This doc collects the cleaning rules that protect the
substrate.

---

## 1. Why cleaning matters more here than in a normal DB

In a relational query, a garbage row is invisible unless you `SELECT` it. In a
vector store, a garbage row is a **magnet**: a chunk of `"Copyright © … all
rights reserved"` sits in the same space as real content, and for some queries it
will genuinely be the closest vector. One bad chunk degrades the answer quality of
every query near it. So cleaning is not cosmetic — it's the foundation.

---

## 2. Noise removal (applied before embedding)

Books and PDFs are full of non-content that must be stripped before a chunk is
ever embedded:

- Table of contents, index pages
- Copyright / ISBN / publisher boilerplate
- Headers, footers, page numbers, OCR artifacts
- Promotional links and marketing calls-to-action

Transcripts carry their own noise:

- HTML/subtitle tags (`<i>`, `<b>`, `<font>`)
- Sound-effect / accessibility markers (`[door slams]`, `(sighs)`, `♪ music ♪`)
- Inline stage directions mixed into a line of dialogue

## 3. Drop rules (content too thin to be worth a vector)

- **Filler-only lines.** A line that reduces to `oh` / `hmm` / `yeah` / `ok`
  carries no signal and is dropped (`is_too_short()` in `transcript_pipeline.py`).
- **Sub-threshold sections.** A document section under the `min_words` threshold is
  used for hierarchy (tag_path) but does **not** become its own node
  (`chunk_markdown()` in `structured_knowledge/chunker.py`).
- **Refine errors & pure lookups.** In the reflection pipeline, rows that fail
  refinement, or that classify as purely informational (no reflective signal), are
  filtered before vectorization.

## 4. Degrade, don't crash

Cleaning rules have explicit fallbacks so a weird input degrades gracefully
instead of dropping data on the floor:

- A scene with **fewer than 3 lines** skips the sliding window and is stored as a
  single whole-scene chunk.
- An over-long section is **soft-split at a paragraph boundary** (never mid-
  sentence), and each part clones its parent's metadata with a `-part2` / `-part3`
  suffix so lineage is preserved.
- A PDF with unreliable font metadata falls back from font-size heading detection
  to all-caps / numbered-heading heuristics.

## 5. Deduplication (reflection pipeline)

Personal notes restate the same realization for months. Storing each restatement
as a distinct vector pollutes retrieval and inflates counts. The pipeline dedups
in two places:

1. **Cross-source dedup** against rows already in the DB (cosine ≥ 0.90): a
   restated trap **bumps the existing row's recurrence count** instead of inserting
   a near-duplicate.
2. **In-batch consolidation**: semantic dedup (threshold 0.88) collapses
   near-identical chunks to a canonical row, then HDBSCAN clustering groups the
   survivors into named macro-themes.

An LLM judge adjudicates the borderline pairs — "are these two genuinely distinct
insights, or the same point reworded?" — so dedup isn't a blunt threshold.

## 6. Consumption feedback (the substrate learns what's used)

Two columns (`usage_count`, `is_high_value`) turn a one-shot dump into a living
asset:

- `usage_count` lets consumers apply a **diversity penalty** (don't surface the
  same phrase every day).
- `is_high_value` lets consumers **weight recall** toward the best material
  (e.g. a ready-to-use phrase extracted from a `Try saying:` marker).

Writes for consumption tracking happen **only on the material tables** — never on
a read-only upstream source. This keeps a clean boundary between "data this
substrate owns" and "data it merely reads."
