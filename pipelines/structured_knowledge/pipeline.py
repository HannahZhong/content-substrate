#!/usr/bin/env python3
"""
Structured Knowledge Ingestion Pipeline.

End-to-end pipeline that processes technical books and documentation:
  1. Parse documents into hierarchical Context Nodes (chunking)
  2. Upload Context Nodes to Supabase (with embeddings)
  3. LLM-extract Review Cards from each Context Node
  4. Generate embeddings for Review Cards
  5. Save JSON artifacts
  6. Upload Review Cards to Supabase

Supports Markdown (.md), EPUB (.epub), and PDF (.pdf) input formats.

Usage:
    # Process a directory of markdown files
    python -m pipelines.structured_knowledge.pipeline \\
        --dir input/structured_knowledge/ai_engineering/

    # Single markdown file
    python -m pipelines.structured_knowledge.pipeline \\
        --file input/structured_knowledge/terraform_state.md

    # EPUB or PDF book
    python -m pipelines.structured_knowledge.pipeline \\
        --file input/structured_knowledge/ai_engineering.epub \\
        --source-type book --base-tag "AI Engineering"

    # Preview without API calls
    python -m pipelines.structured_knowledge.pipeline \\
        --dir input/structured_knowledge/terraform/ --dry-run

    # Skip Supabase upload (JSON only)
    python -m pipelines.structured_knowledge.pipeline \\
        --dir input/structured_knowledge/terraform/ --skip-upload
"""

import os
import sys
import json
import time
import uuid
import hashlib
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load .env (same pattern as existing scripts)
for env_file in [PROJECT_ROOT / ".env",
                 PROJECT_ROOT / "masonry-app" / "backend" / ".env"]:
    if env_file.exists():
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip())

from openai import OpenAI
from config_v2.settings import settings, calculate_cost, JOB_MODEL_ASSIGNMENTS

from pipelines.structured_knowledge.chunker import (
    ContextNode, chunk_markdown, chunk_extracted_chapters,
)
from pipelines.structured_knowledge.extractor import (
    ReviewCard, extract_cards_from_node,
)


NAMESPACE_CARDS = uuid.UUID("a3b2c1d0-e4f5-6789-abcd-ef0123456789")

SUPPORTED_EXTENSIONS = {".md", ".epub", ".pdf"}

INPUT_DIR = PROJECT_ROOT / "input" / "structured_knowledge"
OUTPUT_DIR = PROJECT_ROOT / "output" / "processed_cards"


# ---------------------------------------------------------------------------
# File loading & chunking
# ---------------------------------------------------------------------------

def load_and_chunk_file(
    filepath: Path,
    source_type: str,
    base_tag_path: Optional[List[str]] = None,
    min_words: int = 50,
) -> List[ContextNode]:
    """Load a file and produce ContextNodes based on its format."""
    ext = filepath.suffix.lower()

    if ext == ".md":
        text = filepath.read_text(encoding="utf-8")
        return chunk_markdown(
            text=text,
            source_file=filepath.name,
            source_type=source_type,
            base_tag_path=base_tag_path,
            min_words=min_words,
        )

    if ext in (".epub", ".pdf"):
        # Reuse existing book extractors
        from scripts.extract_book_text import extract_text_from_book
        result = extract_text_from_book(str(filepath))
        book_name = base_tag_path[0] if base_tag_path else filepath.stem.replace(
            "_", " "
        ).replace("-", " ").title()
        return chunk_extracted_chapters(
            chapters=result["chapters"],
            book_name=book_name,
            source_file=filepath.name,
            base_tag_path=base_tag_path,
            min_words=min_words,
        )

    raise ValueError(f"Unsupported format: {ext}")


def discover_files(path: Path) -> List[Path]:
    """Find all supported files in a directory (recursively) or single file."""
    if path.is_file():
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            return [path]
        return []
    files = []
    for ext in SUPPORTED_EXTENSIONS:
        files.extend(path.rglob(f"*{ext}"))
    return sorted(files)


# ---------------------------------------------------------------------------
# Embedding generation (reuses project patterns)
# ---------------------------------------------------------------------------

def generate_embeddings(
    items: list,
    text_fn,
    embedding_key: str = "embedding",
    batch_size: int = 20,
) -> dict:
    """
    Generate embeddings for a list of objects in batches.

    Args:
        items: List of objects (ContextNode or ReviewCard, or dicts).
        text_fn: Callable that returns the text to embed for each item.
        embedding_key: Attribute/key name to store the embedding.
        batch_size: Batch size for API calls.

    Returns:
        Dict with total_tokens and total_cost.
    """
    config = settings.get_model_config("embed")
    client = OpenAI(api_key=config["api_key"], base_url=config["base_url"])

    stats = {"total_tokens": 0, "total_cost": 0.0, "embedded": 0}
    total_batches = (len(items) - 1) // batch_size + 1

    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        batch_num = i // batch_size + 1
        texts = [text_fn(item) for item in batch]

        try:
            response = client.embeddings.create(
                model=config["model_id"],
                input=texts,
            )
            for j, emb_data in enumerate(response.data):
                setattr(batch[j], embedding_key, emb_data.embedding)
                stats["embedded"] += 1

            stats["total_tokens"] += response.usage.total_tokens
            stats["total_cost"] += calculate_cost(
                response.usage.total_tokens, 0,
                model_key=config["registry_key"],
            )
        except Exception as e:
            print(f"    Embed batch {batch_num}/{total_batches} failed: {e}")

        if batch_num % 5 == 0 or batch_num == total_batches:
            print(f"    Embed {batch_num}/{total_batches}: "
                  f"{stats['embedded']}/{len(items)} done | "
                  f"${stats['total_cost']:.4f}")
        time.sleep(0.05)

    return stats


def _node_embed_text(node: ContextNode) -> str:
    """Build the text string to embed for a context node."""
    parts = [
        " > ".join(node.tag_path),
        node.heading_title,
        node.content[:2000],
    ]
    return " ".join(p for p in parts if p).strip()


def _card_embed_text(card: ReviewCard) -> str:
    """Build the text string to embed for a review card."""
    parts = [
        card.card_title,
        " > ".join(card.tag_path),
        " ".join(card.prerequisite_keywords),
        card.question,
        card.answer[:500],
    ]
    return " ".join(p for p in parts if p).strip()


# ---------------------------------------------------------------------------
# Supabase upload
# ---------------------------------------------------------------------------

def _map_node_to_row(node: ContextNode) -> dict:
    """Map a ContextNode to a Supabase context_nodes row."""
    row = {
        "node_id": node.node_id,
        "content": node.content,
        "tag_path": node.tag_path,
        "source_file": node.source_file,
        "source_type": node.source_type,
        "heading_level": node.heading_level,
        "heading_title": node.heading_title,
        "parent_node_id": node.parent_node_id,
        "word_count": node.word_count,
    }
    if node.embedding:
        row["embedding"] = node.embedding
    return row


def _map_card_to_row(card: ReviewCard) -> dict:
    """Map a ReviewCard to a Supabase cards table row."""
    content = f"**Q:** {card.question}\n\n**A:** {card.answer}"

    metadata = {
        "source_file": card.source_file,
        "card_number": card.card_number,
        "pipeline": "structured_knowledge",
    }

    row = {
        "id": card.card_id,
        "title": card.card_title,
        "content": content,
        "source": card.source_file,
        "category": card.tag_path[0] if card.tag_path else "",
        "tag_path": card.tag_path,
        "metadata": metadata,
        "token_count": len(content.split()),
        "parent_node_id": card.parent_node_id,
        "prerequisite_keywords": card.prerequisite_keywords,
        "knowledge_gaps": card.knowledge_gaps,
    }

    if card.embedding:
        row["embedding"] = card.embedding
    return row


def upload_context_nodes(nodes: List[ContextNode], batch_size: int = 50):
    """Upsert context nodes to Supabase."""
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_KEY")
    if not url or not key:
        print("  Error: SUPABASE_URL and SUPABASE_KEY must be set")
        return

    from lib.db.table_client import create_client
    client = create_client(url, key)

    rows = [_map_node_to_row(n) for n in nodes]
    uploaded, errors = 0, 0

    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        try:
            client.table("context_nodes").upsert(
                batch, on_conflict="node_id"
            ).execute()
            uploaded += len(batch)
        except Exception as e:
            errors += len(batch)
            print(f"    Node batch {i // batch_size + 1} failed: {e}")

    print(f"    Context nodes: {uploaded} upserted, {errors} failed")


def upload_review_cards(cards: List[ReviewCard], batch_size: int = 50):
    """Upsert review cards to Supabase cards table."""
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_KEY")
    if not url or not key:
        print("  Error: SUPABASE_URL and SUPABASE_KEY must be set")
        return

    from lib.db.table_client import create_client
    client = create_client(url, key)

    rows = [_map_card_to_row(c) for c in cards]
    uploaded, errors = 0, 0

    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        try:
            client.table("cards").upsert(batch, on_conflict="id").execute()
            uploaded += len(batch)
        except Exception as e:
            errors += len(batch)
            print(f"    Card batch {i // batch_size + 1} failed: {e}")

    print(f"    Review cards: {uploaded} upserted, {errors} failed")


# ---------------------------------------------------------------------------
# JSON serialization
# ---------------------------------------------------------------------------

def _serialize_nodes(nodes: List[ContextNode]) -> List[dict]:
    out = []
    for n in nodes:
        d = {
            "node_id": n.node_id,
            "content": n.content,
            "tag_path": n.tag_path,
            "source_file": n.source_file,
            "source_type": n.source_type,
            "heading_level": n.heading_level,
            "heading_title": n.heading_title,
            "parent_node_id": n.parent_node_id,
            "word_count": n.word_count,
        }
        out.append(d)
    return out


def _serialize_cards(cards: List[ReviewCard]) -> List[dict]:
    out = []
    for c in cards:
        d = {
            "card_id": c.card_id,
            "parent_node_id": c.parent_node_id,
            "card_title": c.card_title,
            "question": c.question,
            "answer": c.answer,
            "prerequisite_keywords": c.prerequisite_keywords,
            "knowledge_gaps": c.knowledge_gaps,
            "tag_path": c.tag_path,
            "source_file": c.source_file,
            "card_number": c.card_number,
        }
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    files: List[Path],
    source_type: str = "book",
    base_tag_path: Optional[List[str]] = None,
    model_key: str = "gpt-4o-mini",
    dry_run: bool = False,
    skip_upload: bool = False,
    skip_embeddings: bool = False,
    skip_extraction: bool = False,
    min_words: int = 50,
):
    """
    Execute the full structured knowledge pipeline.

    Steps:
        1. Parse all files into Context Nodes
        2. Generate embeddings for Context Nodes
        3. Upload Context Nodes to Supabase
        4. Extract Review Cards via LLM
        5. Generate embeddings for Review Cards
        6. Save JSON
        7. Upload Review Cards to Supabase
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    total_cost = 0.0

    # ── Step 1: Chunking ────────────────────────────────────────────────
    print("\n[1/6] Parsing files into Context Nodes...")
    all_nodes: List[ContextNode] = []

    for filepath in files:
        try:
            nodes = load_and_chunk_file(
                filepath, source_type, base_tag_path, min_words
            )
            print(f"  {filepath.name}: {len(nodes)} nodes")
            all_nodes.extend(nodes)
        except Exception as e:
            print(f"  {filepath.name}: ERROR - {e}")

    print(f"  Total: {len(all_nodes)} context nodes from {len(files)} files")

    if not all_nodes:
        print("No nodes produced. Exiting.")
        return

    if dry_run:
        print("\n[DRY RUN] Sample context nodes:")
        for n in all_nodes[:15]:
            tp = " > ".join(n.tag_path)
            print(f"  [{n.heading_level}] {tp}  ({n.word_count} words)")
        if len(all_nodes) > 15:
            print(f"  ... and {len(all_nodes) - 15} more")
        return

    # ── Step 2: Embed Context Nodes ─────────────────────────────────────
    if not skip_embeddings:
        print(f"\n[2/6] Generating embeddings for {len(all_nodes)} context nodes...")
        embed_stats = generate_embeddings(all_nodes, _node_embed_text)
        total_cost += embed_stats["total_cost"]
        print(f"    {embed_stats['embedded']}/{len(all_nodes)} embedded | "
              f"${embed_stats['total_cost']:.4f}")
    else:
        print("\n[2/6] Skipping node embeddings (--skip-embeddings)")

    # ── Step 3: Upload Context Nodes ────────────────────────────────────
    if not skip_upload:
        print(f"\n[3/6] Uploading {len(all_nodes)} context nodes to Supabase...")
        upload_context_nodes(all_nodes)
    else:
        print("\n[3/6] Skipping node upload (--skip-upload)")

    # ── Step 4: LLM Card Extraction ────────────────────────────────────
    all_cards: List[ReviewCard] = []

    if not skip_extraction:
        print(f"\n[4/6] Extracting review cards via LLM ({model_key})...")

        model_config = settings.get_model_config("extract_cards")
        llm_client = OpenAI(
            api_key=model_config["api_key"],
            base_url=model_config["base_url"],
        )
        model_id = model_config["model_id"]

        extraction_tokens = {"input": 0, "output": 0}
        card_offset = 0

        for i, node in enumerate(all_nodes):
            tp = " > ".join(node.tag_path)
            print(f"  Node {i + 1}/{len(all_nodes)}: {tp} "
                  f"({node.word_count} words)...", end="")

            cards, usage = extract_cards_from_node(
                client=llm_client,
                model_id=model_id,
                node_content=node.content,
                node_id=node.node_id,
                tag_path=node.tag_path,
                source_file=node.source_file,
                card_number_offset=card_offset,
                temperature=model_config.get("temperature", 0.3),
                max_tokens=model_config.get("max_tokens", 4000),
            )

            all_cards.extend(cards)
            card_offset += len(cards)
            extraction_tokens["input"] += usage["input_tokens"]
            extraction_tokens["output"] += usage["output_tokens"]

            print(f" {len(cards)} cards")
            time.sleep(0.3)

        extract_cost = calculate_cost(
            extraction_tokens["input"],
            extraction_tokens["output"],
            model_key=model_config["registry_key"],
        )
        total_cost += extract_cost
        print(f"  Total: {len(all_cards)} review cards | "
              f"{extraction_tokens['input'] + extraction_tokens['output']} tokens | "
              f"${extract_cost:.4f}")
    else:
        print("\n[4/6] Skipping LLM extraction (--skip-extraction)")

    if not all_cards and not skip_extraction:
        print("No cards extracted. Saving nodes only.")

    # ── Step 5: Embed Review Cards ──────────────────────────────────────
    if all_cards and not skip_embeddings:
        print(f"\n[5/6] Generating embeddings for {len(all_cards)} review cards...")
        card_embed_stats = generate_embeddings(all_cards, _card_embed_text)
        total_cost += card_embed_stats["total_cost"]
        print(f"    {card_embed_stats['embedded']}/{len(all_cards)} embedded | "
              f"${card_embed_stats['total_cost']:.4f}")
    else:
        print(f"\n[5/6] Skipping card embeddings")

    # ── Step 6: Save JSON + Upload ──────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    nodes_file = OUTPUT_DIR / f"sk_nodes_{timestamp}.json"
    with open(nodes_file, "w", encoding="utf-8") as f:
        json.dump(_serialize_nodes(all_nodes), f, indent=2, ensure_ascii=False)
    print(f"\n[6/6] Saved {len(all_nodes)} nodes to {nodes_file.name}")

    if all_cards:
        cards_file = OUTPUT_DIR / f"sk_cards_{timestamp}.json"
        with open(cards_file, "w", encoding="utf-8") as f:
            json.dump(_serialize_cards(all_cards), f, indent=2, ensure_ascii=False)
        print(f"       Saved {len(all_cards)} cards to {cards_file.name}")

    if all_cards and not skip_upload:
        print(f"\n  Uploading {len(all_cards)} review cards to Supabase...")
        upload_review_cards(all_cards)

    # ── Summary ─────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"Pipeline complete")
    print(f"  Files processed:  {len(files)}")
    print(f"  Context nodes:    {len(all_nodes)}")
    print(f"  Review cards:     {len(all_cards)}")
    print(f"  Total cost:       ${total_cost:.4f}")
    print(f"{'=' * 60}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Structured Knowledge Ingestion Pipeline: "
                    "parse docs → context nodes → review cards → Supabase",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  # Process markdown documentation
  python -m pipelines.structured_knowledge.pipeline \\
      --dir input/structured_knowledge/terraform/

  # Process a single EPUB book
  python -m pipelines.structured_knowledge.pipeline \\
      --file input/structured_knowledge/ai_engineering.epub \\
      --source-type book --base-tag "AI Engineering"

  # Preview without API calls
  python -m pipelines.structured_knowledge.pipeline \\
      --dir input/structured_knowledge/terraform/ --dry-run
""",
    )

    # Input
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--file", type=str,
        help="Path to a single .md, .epub, or .pdf file",
    )
    input_group.add_argument(
        "--dir", type=str,
        help="Directory of files to process (recursive)",
    )

    # Source config
    parser.add_argument(
        "--source-type", type=str, default="book",
        choices=["book", "documentation"],
        help="Source type: 'book' or 'documentation' (default: book)",
    )
    parser.add_argument(
        "--base-tag", type=str, default=None,
        help="Root tag for tag_path hierarchy "
             "(e.g., 'AI Engineering', 'Terraform'). "
             "If omitted, inferred from filename.",
    )

    # Processing
    parser.add_argument(
        "--model", type=str, default=None,
        help="Model registry key for card extraction "
             "(default: from JOB_MODEL_ASSIGNMENTS['extract_cards'])",
    )
    parser.add_argument(
        "--min-words", type=int, default=50,
        help="Minimum words for a section to become a context node "
             "(default: 50)",
    )

    # Toggles
    parser.add_argument("--dry-run", action="store_true",
                        help="Parse only — no API calls or uploads")
    parser.add_argument("--skip-upload", action="store_true",
                        help="Skip Supabase upload (save JSON only)")
    parser.add_argument("--skip-embeddings", action="store_true",
                        help="Skip embedding generation")
    parser.add_argument("--skip-extraction", action="store_true",
                        help="Skip LLM card extraction (nodes only)")

    args = parser.parse_args()

    # Resolve input path
    if args.file:
        target = Path(args.file)
    else:
        target = Path(args.dir)

    if not target.exists():
        print(f"Path not found: {target}")
        sys.exit(1)

    files = discover_files(target)
    if not files:
        print(f"No supported files ({', '.join(SUPPORTED_EXTENSIONS)}) "
              f"found in {target}")
        sys.exit(1)

    # Resolve base tag path
    base_tag_path = None
    if args.base_tag:
        base_tag_path = [args.base_tag]

    print("=" * 60)
    print("Structured Knowledge Ingestion Pipeline")
    print("=" * 60)
    print(f"  Source:      {target}")
    print(f"  Files:       {len(files)}")
    print(f"  Source type: {args.source_type}")
    print(f"  Base tag:    {args.base_tag or '(auto)'}")
    print(f"  Model:       {args.model or JOB_MODEL_ASSIGNMENTS.get('extract_cards', 'gpt-4o-mini')}")
    print(f"  Time:        {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if args.dry_run:
        print("  Mode:        DRY RUN")
    if args.skip_upload:
        print("  Upload:      SKIPPED")

    run_pipeline(
        files=files,
        source_type=args.source_type,
        base_tag_path=base_tag_path,
        model_key=args.model or JOB_MODEL_ASSIGNMENTS.get(
            "extract_cards", "gpt-4o-mini"
        ),
        dry_run=args.dry_run,
        skip_upload=args.skip_upload,
        skip_embeddings=args.skip_embeddings,
        skip_extraction=args.skip_extraction,
        min_words=args.min_words,
    )


if __name__ == "__main__":
    main()
