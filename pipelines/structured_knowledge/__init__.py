"""
Structured Knowledge Ingestion & Card Generation Pipeline.

Processes technical books and documentation into hierarchical Context Nodes
and spaced-repetition Review Cards with prerequisite tracking.

Usage:
    python -m pipelines.structured_knowledge.pipeline --dir input/structured_knowledge/my_book/
    python -m pipelines.structured_knowledge.pipeline --file input/structured_knowledge/terraform.md --dry-run
"""

from pipelines.structured_knowledge.chunker import ContextNode, chunk_markdown
from pipelines.structured_knowledge.extractor import ReviewCard, extract_cards_from_node

__all__ = ["ContextNode", "ReviewCard", "chunk_markdown", "extract_cards_from_node"]
