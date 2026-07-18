"""
Reflection Sessions Pipeline — Full Orchestrator

Processes Gemini chat history through 3 stages:
  Stage 1: Parse HTML → Semantic Chunking → Timestamp alignment
  Stage 2: Refining Agent → Structured field extraction (LLM)
  Stage 3: Vectorization → Embed refined_insight → Upload to Supabase

Usage:
  # Full pipeline (sync mode, good for ≤100 chunks):
  python -m pipelines.reflection_sessions.pipeline

  # Batch API mode (for large datasets):
  python -m pipelines.reflection_sessions.pipeline --batch

  # Resume from saved intermediate results:
  python -m pipelines.reflection_sessions.pipeline --resume temp/reflection_refined.json

  # Dry run (parse + chunk only, no LLM calls):
  python -m pipelines.reflection_sessions.pipeline --dry-run
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dotenv import load_dotenv

load_dotenv()

from pipelines.reflection_sessions.parser import parse_gemini_html
from pipelines.reflection_sessions.chunker import chunk_entries
from pipelines.reflection_sessions.refiner import (
    refine_sync,
    refine_concurrent,
    create_batch_file,
    submit_batch,
    poll_batch,
    download_batch_results,
    RefinedResult,
)
from pipelines.reflection_sessions.vectorizer import vectorize
from pipelines.reflection_sessions.consolidator import (
    consolidate,
    save_consolidation_report,
)
from pipelines.reflection_sessions.enricher import enrich_concurrent, EnrichmentResult

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_HTML_PATH = "input/gemini_chats/MyActivity.html"
TEMP_DIR = Path("temp/reflection_sessions")
OUTPUT_DIR = Path("output/reflection_sessions")


def _get_supabase_client():
    from lib.db.table_client import create_client
    url = os.getenv("SUPABASE_URL")
    if not url:
        raise ValueError("SUPABASE_URL not found in environment")
    key = os.getenv("SUPABASE_KEY") or os.getenv("SUPABASE_API_KEY")
    if not key:
        raise ValueError("SUPABASE_KEY not found in environment")
    return create_client(url, key)


def _get_model_config():
    """Resolve model config from the project's settings registry."""
    try:
        from config_v2.settings import settings
        config = settings.get_model_config("summarize")
        return {
            "model_id": config["model_id"],
            "api_key": config["api_key"],
            "base_url": config["base_url"],
        }
    except Exception:
        return {
            "model_id": os.getenv("GPT_MODEL", "gpt-4o"),
            "api_key": os.getenv("OPENAI_API_KEY"),
            "base_url": "https://api.openai.com/v1",
        }


def _save_intermediate(results: list[RefinedResult], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = []
    for r in results:
        data.append({
            "chunk_index": r.chunk_index,
            "raw_input": r.raw_input,
            "refined_insight": r.refined_insight,
            "pattern_type": r.pattern_type,
            "trigger_event": r.trigger_event,
            "domain": r.domain,
            "prompt_text": r.prompt_text,
            "session_topic": r.session_topic,
            "timestamp": r.timestamp,
            "entry_type": r.entry_type,
            "resolution": r.resolution,
            "strategic_analysis": r.strategic_analysis,
        })
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved {len(data)} refined results to {path}")


def _load_intermediate(path: Path) -> list[RefinedResult]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    results = []
    for d in data:
        results.append(RefinedResult(**d))
    logger.info(f"Loaded {len(results)} refined results from {path}")
    return results


def upload_to_supabase(
    paired: list[tuple[RefinedResult, list[float]]],
    source_file: str,
    enrichment_map: dict[int, EnrichmentResult] | None = None,
    macro_theme_map: dict[int, str] | None = None,
    dedup_meta: dict[int, dict] | None = None,
    batch_size: int = 50,
):
    """Upload refined + vectorized + enriched results to Supabase."""
    supabase = _get_supabase_client()
    enrichment_map = enrichment_map or {}
    macro_theme_map = macro_theme_map or {}
    dedup_meta = dedup_meta or {}

    records = []
    for result, embedding in paired:
        meta = dedup_meta.get(result.chunk_index, {})
        enrich = enrichment_map.get(result.chunk_index)

        record = {
            "raw_input": result.raw_input,
            "refined_insight": result.refined_insight,
            "pattern_type": result.pattern_type,
            "objective_events": result.trigger_event,
            "domain": result.domain,
            "embedding": embedding,
            "source_file": source_file,
            "chunk_index": result.chunk_index,
            "prompt_text": result.prompt_text,
            "session_topic": result.session_topic,
            "macro_theme": macro_theme_map.get(result.chunk_index, None),
            "recurrence_count": meta.get("frequency", 1),
            "created_at": result.timestamp,
            "entry_type": getattr(result, "entry_type", "reflection"),
            "resolution": json.dumps(result.resolution, ensure_ascii=False)
                if getattr(result, "resolution", None) else None,
            "strategic_analysis": getattr(result, "strategic_analysis", "") or None,
        }

        if enrich:
            record["emotional_markers"] = json.dumps(enrich.emotional_markers)
            record["cognitive_distortions"] = enrich.cognitive_distortions
            record["deep_tags"] = enrich.deep_tags
            record["severity_level"] = enrich.severity_level

        records.append(record)

    uploaded = 0
    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        try:
            supabase.table("reflection_sessions").insert(batch).execute()
            uploaded += len(batch)
            logger.info(f"Uploaded {uploaded}/{len(records)} records")
        except Exception as e:
            logger.error(f"Upload failed at batch {i//batch_size + 1}: {e}")

    logger.info(f"Upload complete: {uploaded}/{len(records)} records to reflection_sessions")
    return uploaded


def run_pipeline(
    html_path: str = DEFAULT_HTML_PATH,
    source: str = "gemini",
    use_batch: bool = False,
    resume_path: str | None = None,
    dry_run: bool = False,
    skip_upload: bool = False,
    max_workers: int = 8,
    split_pages: bool = True,
    drop_informational: bool = False,
):
    """Execute the full reflection sessions pipeline.

    Args:
        source: input source. "gemini" parses a Google Takeout HTML export;
                "onenote" reads a fetched OneNote export directory
                (see onenote_fetcher.py + onenote_parser.py).
        split_pages: for onenote, split multi-topic pages into per-talking-point
                chunks before refining (one row per reflection unit).
        drop_informational: drop rows classified pattern_type=="信息查询" (purely
                informational, no reflective signal). Refine errors are always dropped.
    """

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    source_file = Path(html_path).stem

    # ── Stage 1: Parse & Chunk ──────────────────────────────────────────────
    logger.info("=" * 70)
    logger.info(f"STAGE 1: Parse & Chunk (source={source})")
    logger.info("=" * 70)

    if source == "apple_notes":
        from pipelines.reflection_sessions.apple_notes_parser import parse_apple_notes_export
        chunks = parse_apple_notes_export(html_path)
        logger.info(f"Parsed {len(chunks)} Apple Notes from {html_path}")

        if not dry_run and not resume_path:
            logger.info("-" * 70)
            logger.info("STAGE 1a: Classifying notes (incident/analysis/framework/scrap)")
            logger.info("-" * 70)
            from pipelines.reflection_sessions.apple_refiner import classify_concurrent
            chunks, _cls_stats = classify_concurrent(
                chunks,
                api_key=os.getenv("OPENAI_API_KEY"),
                model_id="gpt-4o-mini",
                max_workers=max_workers,
            )

            if split_pages:
                logger.info("-" * 70)
                logger.info("STAGE 1b: Segmenting long multi-topic reflections (frameworks kept whole)")
                logger.info("-" * 70)
                from pipelines.reflection_sessions.segmenter import segment_pages
                reflections = [c for c in chunks if c.entry_type != "framework"]
                frameworks = [c for c in chunks if c.entry_type == "framework"]
                seg_config = _get_model_config()
                reflections = segment_pages(
                    reflections,
                    api_key=seg_config["api_key"],
                    model_id=seg_config["model_id"],
                    base_url=seg_config["base_url"],
                    max_workers=max_workers,
                )
                chunks = reflections + frameworks
                for i, c in enumerate(chunks):
                    c.chunk_index = i
        elif resume_path:
            logger.info("(resume: skipping classification/segmentation; using saved refined data)")

    elif source == "onenote":
        from pipelines.reflection_sessions.onenote_parser import parse_onenote_export
        chunks = parse_onenote_export(html_path)
        logger.info(f"Parsed {len(chunks)} OneNote pages from {html_path}")
        if chunks:
            logger.info(f"Date range: {chunks[0].timestamp} — {chunks[-1].timestamp}")

        if split_pages and not dry_run and not resume_path:
            logger.info("-" * 70)
            logger.info("STAGE 1b: Segmenting multi-topic pages into talking points")
            logger.info("-" * 70)
            from pipelines.reflection_sessions.segmenter import segment_pages
            seg_config = _get_model_config()
            chunks = segment_pages(
                chunks,
                api_key=seg_config["api_key"],
                model_id=seg_config["model_id"],
                base_url=seg_config["base_url"],
                max_workers=max_workers,
            )
        elif split_pages and dry_run:
            logger.info("(dry-run: skipping page segmentation, which needs LLM calls)")
        elif split_pages and resume_path:
            logger.info("(resume: skipping page segmentation; using saved refined data)")
    else:
        entries = parse_gemini_html(html_path)
        logger.info(f"Parsed {len(entries)} entries from {html_path}")

        if entries:
            logger.info(f"Date range: {entries[0].timestamp} — {entries[-1].timestamp}")

        chunks = chunk_entries(entries)
        logger.info(f"Created {len(chunks)} semantic chunks from {len(entries)} entries")

    if dry_run:
        logger.info("DRY RUN — printing first 10 chunks and exiting")
        for c in chunks[:10]:
            turns = len(getattr(c, "entries", []) or [])
            turns_note = f" ({turns} turns)" if turns else ""
            print(f"\n[Chunk {c.chunk_index}] {c.timestamp}{turns_note}")
            print(f"  Topic: {c.session_topic[:80]}")
            print(f"  Text: {len(c.raw_text)} chars")
        print(f"\n... {len(chunks)} total chunks")
        return

    # ── Stage 2: Refining Agent ─────────────────────────────────────────────
    logger.info("=" * 70)
    logger.info("STAGE 2: Refining Agent Processing")
    logger.info("=" * 70)

    refined_path = TEMP_DIR / f"{timestamp_str}_refined.json"

    if resume_path:
        results = _load_intermediate(Path(resume_path))
    elif use_batch:
        model_config = _get_model_config()
        jsonl_path = TEMP_DIR / f"{timestamp_str}_batch_input.jsonl"

        create_batch_file(
            chunks,
            jsonl_path,
            model_id=model_config["model_id"],
        )

        batch_id = submit_batch(jsonl_path, api_key=model_config["api_key"])
        logger.info(f"Batch submitted: {batch_id}")
        logger.info("Polling for completion...")

        output_file_id = poll_batch(
            batch_id,
            api_key=model_config["api_key"],
            poll_interval=30,
            max_wait=7200,
        )

        if not output_file_id:
            logger.error("Batch processing failed. Exiting.")
            return

        results = download_batch_results(
            output_file_id, chunks,
            api_key=model_config["api_key"],
        )
        _save_intermediate(results, refined_path)
    elif source == "apple_notes":
        model_config = _get_model_config()
        logger.info(f"Using {max_workers} concurrent workers (Apple dual-voice refiner)")
        from pipelines.reflection_sessions.apple_refiner import refine_apple_concurrent
        results = refine_apple_concurrent(
            chunks,
            model_id=model_config["model_id"],
            api_key=model_config["api_key"],
            base_url=model_config["base_url"],
            max_workers=max_workers,
        )
        _save_intermediate(results, refined_path)
    else:
        model_config = _get_model_config()
        logger.info(f"Using {max_workers} concurrent workers")
        results = refine_concurrent(
            chunks,
            model_id=model_config["model_id"],
            api_key=model_config["api_key"],
            base_url=model_config["base_url"],
            max_workers=max_workers,
        )
        _save_intermediate(results, refined_path)

    logger.info(f"Refined {len(results)} chunks")

    # ── Stage 2b: Filter low-value rows ──────────────────────────────────────
    # Always drop hard refine errors; optionally drop purely informational
    # ("信息查询") entries that carry no reflective signal. Reindex to keep
    # chunk_index == positional (required by the consolidation step below).
    before_filter = len(results)
    filtered = []
    dropped_err = dropped_info = 0
    for r in results:
        if "REFINE_ERROR" in (r.refined_insight or "") or "BATCH_PARSE_ERROR" in (r.refined_insight or ""):
            dropped_err += 1
            continue
        if drop_informational and r.pattern_type == "信息查询":
            dropped_info += 1
            continue
        filtered.append(r)

    if dropped_err or dropped_info:
        for i, r in enumerate(filtered):
            r.chunk_index = i
        results = filtered
        logger.info(
            f"Filtered low-value rows: {before_filter} → {len(results)} "
            f"(dropped {dropped_err} errors, {dropped_info} informational)"
        )

    # ── Stage 3: Vectorization ──────────────────────────────────────────────
    logger.info("=" * 70)
    logger.info("STAGE 3: Vectorization (refined_insight only)")
    logger.info("=" * 70)

    paired = vectorize(results)
    logger.info(f"Generated {len(paired)} embeddings")

    # ── Stage 3b: Cross-source dedup (apple_notes) ──────────────────────────
    # Merge new reflections that restate a trap already stored in the DB
    # (bumping its recurrence_count) instead of inserting duplicates.
    recurrence_updates: dict = {}
    if source == "apple_notes":
        logger.info("=" * 70)
        logger.info("STAGE 3b: Cross-source dedup vs existing reflection_sessions")
        logger.info("=" * 70)
        try:
            from pipelines.reflection_sessions.cross_source_dedup import cross_source_dedup
            supabase = _get_supabase_client()
            paired, recurrence_updates = cross_source_dedup(paired, supabase, threshold=0.90)
        except Exception as e:
            logger.warning(f"Cross-source dedup skipped ({e}); inserting all new rows.")
            for i, (r, _) in enumerate(paired):
                r.chunk_index = i

    # ── Stage 4: Consolidation (dedup + clustering) ──────────────────────────
    logger.info("=" * 70)
    logger.info("STAGE 4: Consolidation (semantic dedup + pattern clustering)")
    logger.info("=" * 70)

    # NOTE: cluster naming (name_clusters_with_llm) uses gpt-4o-mini against the
    # OpenAI endpoint, so it needs the OpenAI key — NOT the summarize config's
    # key (which may be OpenRouter/local). Passing the wrong key was why themes
    # fell back to "Cluster_N".
    consolidation = consolidate(
        paired,
        dedup_threshold=0.88,
        min_cluster_size=4,
        min_samples=2,
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    # Build macro_theme lookup from cluster results
    macro_theme_map: dict[int, str] = {}
    for cluster in consolidation["clusters"]:
        for idx in cluster.member_indices:
            canonical_idx = consolidation["dedup_records"][idx].canonical_index \
                if idx < len(consolidation["dedup_records"]) else idx
            macro_theme_map[canonical_idx] = cluster.macro_theme

    # Build dedup metadata: frequency + merged info
    dedup_meta: dict[int, dict] = {}
    canonical_set: set[int] = set()
    for rec in consolidation["dedup_records"]:
        canonical_set.add(rec.canonical_index)
        dedup_meta[rec.canonical_index] = {
            "frequency": rec.frequency,
            "first_seen": rec.first_seen,
            "last_seen": rec.last_seen,
        }

    # Filter paired to canonical entries only (drop duplicates)
    paired_deduped = []
    for result, embedding in paired:
        if result.chunk_index in canonical_set:
            paired_deduped.append((result, embedding))

    logger.info(
        f"After dedup: {len(paired)} → {len(paired_deduped)} canonical records"
    )

    # Save output manifest + consolidation report
    output_path = OUTPUT_DIR / f"{timestamp_str}_reflection_sessions.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_data = []
    for result, embedding in paired_deduped:
        meta = dedup_meta.get(result.chunk_index, {})
        output_data.append({
            "chunk_index": result.chunk_index,
            "timestamp": result.timestamp,
            "domain": result.domain,
            "pattern_type": result.pattern_type,
            "trigger_event": result.trigger_event,
            "refined_insight": result.refined_insight,
            "prompt_text": result.prompt_text,
            "session_topic": result.session_topic,
            "macro_theme": macro_theme_map.get(result.chunk_index, ""),
            "frequency": meta.get("frequency", 1),
            "raw_input_length": len(result.raw_input),
            "embedding_dim": len(embedding),
            "entry_type": getattr(result, "entry_type", "reflection"),
            "resolution": getattr(result, "resolution", None),
            "strategic_analysis": getattr(result, "strategic_analysis", "") or "",
        })
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved output manifest to {output_path}")

    report_path = OUTPUT_DIR / f"{timestamp_str}_consolidation_report.json"
    save_consolidation_report(
        consolidation,
        [r for r, _ in paired],
        report_path,
    )

    # ── Stage 5: Enrichment (emotional_markers, distortions, tags, severity) ─
    logger.info("=" * 70)
    logger.info("STAGE 5: PRD Enrichment (emotional_markers, cognitive_distortions, "
                "deep_tags, severity_level)")
    logger.info("=" * 70)

    enrich_model_config = _get_model_config()
    enrichment_results = enrich_concurrent(
        [{"chunk_index": r.chunk_index, "raw_input": r.raw_input}
         for r, _ in paired_deduped],
        api_key=os.getenv("OPENAI_API_KEY"),
        model_id="gpt-4o-mini",
        max_workers=max_workers,
    )
    enrichment_map = {e.chunk_index: e for e in enrichment_results}
    logger.info(f"Enriched {len(enrichment_results)} records")

    high_severity = [e for e in enrichment_results if e.severity_level >= 7]
    if high_severity:
        logger.warning(f"Found {len(high_severity)} high-severity entries (>=7)")

    # ── Stage 6: Upload to Supabase ─────────────────────────────────────────
    if skip_upload:
        logger.info("Skipping Supabase upload (--skip-upload)")
    else:
        logger.info("=" * 70)
        logger.info("STAGE 6: Upload to Supabase (reflection_sessions)")
        logger.info("=" * 70)
        upload_to_supabase(
            paired_deduped, source_file,
            enrichment_map=enrichment_map,
            macro_theme_map=macro_theme_map,
            dedup_meta=dedup_meta,
        )
        if recurrence_updates:
            from pipelines.reflection_sessions.cross_source_dedup import apply_recurrence_updates
            apply_recurrence_updates(_get_supabase_client(), recurrence_updates)

    # ── Summary ─────────────────────────────────────────────────────────────
    logger.info("=" * 70)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 70)

    domains = {}
    patterns = {}
    for r, _ in paired_deduped:
        domains[r.domain] = domains.get(r.domain, 0) + 1
        patterns[r.pattern_type] = patterns.get(r.pattern_type, 0) + 1

    logger.info(f"Total chunks refined: {len(paired)}")
    logger.info(f"After dedup: {len(paired_deduped)} canonical records")
    logger.info(f"Clusters discovered: {consolidation['stats']['clusters_discovered']}")
    logger.info(f"Domain distribution: {json.dumps(domains, ensure_ascii=False)}")
    logger.info(f"Top patterns: {json.dumps(dict(sorted(patterns.items(), key=lambda x: -x[1])[:10]), ensure_ascii=False)}")
    logger.info(f"Output: {output_path}")
    logger.info(f"Report: {report_path}")
    logger.info(f"Intermediate: {refined_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Reflection Sessions Pipeline: Gemini chats → structured insights → vectors",
    )
    parser.add_argument(
        "--source", "-s",
        choices=["gemini", "onenote", "apple_notes"],
        default="gemini",
        help="Input source (default: gemini)",
    )
    parser.add_argument(
        "--input", "-i",
        default=None,
        help="Path to input. For gemini: MyActivity.html "
             f"(default: {DEFAULT_HTML_PATH}). "
             "For onenote: the fetched export dir (default: input/onenote). "
             "For apple_notes: dir of exported .md notes (default: input/apple_notes).",
    )
    parser.add_argument(
        "--batch", "-b",
        action="store_true",
        help="Use OpenAI Batch API for async processing (cost-effective for large sets)",
    )
    parser.add_argument(
        "--resume", "-r",
        help="Resume from saved intermediate JSON (skip Stage 2)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse & chunk only, no LLM calls",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Skip Supabase upload (save locally only)",
    )
    parser.add_argument(
        "--workers", "-w",
        type=int,
        default=8,
        help="Number of concurrent workers for LLM calls (default: 8)",
    )
    parser.add_argument(
        "--no-split",
        action="store_true",
        help="(onenote) Do NOT split multi-topic pages; keep one row per page",
    )
    parser.add_argument(
        "--drop-informational",
        action="store_true",
        help="Drop purely informational rows (pattern_type='信息查询'); refine errors always dropped",
    )

    args = parser.parse_args()

    input_path = args.input
    if input_path is None:
        input_path = {
            "onenote": "input/onenote",
            "apple_notes": "input/apple_notes",
        }.get(args.source, DEFAULT_HTML_PATH)

    run_pipeline(
        html_path=input_path,
        source=args.source,
        use_batch=args.batch,
        resume_path=args.resume,
        dry_run=args.dry_run,
        skip_upload=args.skip_upload,
        max_workers=args.workers,
        split_pages=not args.no_split,
        drop_informational=args.drop_informational,
    )


if __name__ == "__main__":
    main()
