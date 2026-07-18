"""
Cross-source dedup against rows already in reflection_sessions.

The in-batch consolidator only dedups within the current run. This module
compares NEW reflection embeddings against the embeddings ALREADY stored in
Supabase, so that a note restating a trap you've already logged (e.g. from
OneNote) does not create a duplicate row — instead we bump the existing row's
recurrence_count. This is what makes "how many times have I fallen into this
trap" accurate across data sources.

Frameworks (entry_type='framework') are never matched/merged — a reusable
playbook is not a recurring trap.
"""

import json
import logging

import numpy as np

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 1536


def _parse_embedding(value) -> list[float] | None:
    """pgvector comes back from PostgREST as a JSON-ish string or a list."""
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return None
    return None


def fetch_existing_reflections(supabase, table: str = "reflection_sessions") -> list[dict]:
    """Fetch id + embedding + recurrence_count for existing reflection rows."""
    rows: list[dict] = []
    page, size = 0, 1000
    while True:
        resp = (
            supabase.table(table)
            .select("id, embedding, recurrence_count, refined_insight")
            .range(page * size, page * size + size - 1)
            .execute()
        )
        data = resp.data or []
        rows.extend(data)
        if len(data) < size:
            break
        page += 1
    logger.info(f"Fetched {len(rows)} existing rows from {table} for cross-source dedup")
    return rows


def cross_source_dedup(
    paired: list[tuple],
    supabase,
    threshold: float = 0.90,
) -> tuple[list[tuple], dict]:
    """
    Compare new (RefinedResult, embedding) pairs against existing DB rows.

    Args:
        threshold: cosine similarity at/above which a new reflection is treated
                   as a recurrence of an existing row (dropped from inserts).

    Returns:
        (new_paired, recurrence_updates)
          new_paired          : pairs to insert (no strong existing match, plus
                                all frameworks). chunk_index reassigned 0..N-1.
          recurrence_updates  : {existing_id: new_recurrence_count} to UPDATE.
    """
    existing = fetch_existing_reflections(supabase)

    # Build normalized matrix of existing embeddings (skip unparseable/zero).
    ex_ids: list = []
    ex_counts: list[int] = []
    ex_vecs: list[list[float]] = []
    for row in existing:
        emb = _parse_embedding(row.get("embedding"))
        if not emb or len(emb) != EMBEDDING_DIM:
            continue
        vec = np.asarray(emb, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm == 0:
            continue
        ex_ids.append(row["id"])
        ex_counts.append(row.get("recurrence_count") or 1)
        ex_vecs.append(vec / norm)

    if not ex_vecs:
        logger.info("No comparable existing embeddings; keeping all new rows.")
        for i, (r, _) in enumerate(paired):
            r.chunk_index = i
        return paired, {}

    ex_matrix = np.vstack(ex_vecs)  # (E, D), pre-normalized

    new_paired: list[tuple] = []
    updates: dict = {}
    matched = 0

    for result, embedding in paired:
        # Frameworks are never merged into recurrence.
        if getattr(result, "entry_type", "reflection") == "framework":
            new_paired.append((result, embedding))
            continue

        vec = np.asarray(embedding, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm == 0:
            new_paired.append((result, embedding))
            continue

        sims = ex_matrix @ (vec / norm)
        best = int(np.argmax(sims))
        if sims[best] >= threshold:
            existing_id = ex_ids[best]
            # Accumulate: existing base count + how many new ones map here.
            base = updates.get(existing_id, ex_counts[best])
            updates[existing_id] = base + 1
            matched += 1
        else:
            new_paired.append((result, embedding))

    for i, (r, _) in enumerate(new_paired):
        r.chunk_index = i

    logger.info(
        f"Cross-source dedup: {len(paired)} new → {len(new_paired)} to insert, "
        f"{matched} merged into {len(updates)} existing rows (threshold={threshold})"
    )
    return new_paired, updates


def apply_recurrence_updates(supabase, updates: dict, table: str = "reflection_sessions") -> int:
    """UPDATE recurrence_count for matched existing rows."""
    applied = 0
    for existing_id, new_count in updates.items():
        try:
            supabase.table(table).update({"recurrence_count": new_count}).eq("id", existing_id).execute()
            applied += 1
        except Exception as e:
            logger.error(f"Failed to bump recurrence for id={existing_id}: {e}")
    logger.info(f"Applied {applied}/{len(updates)} recurrence updates")
    return applied
