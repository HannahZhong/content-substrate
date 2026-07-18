"""
Hierarchical Chunker: Parse structured documents into Context Nodes.

Splits Markdown, EPUB, or PDF content by heading levels (H1, H2, H3),
preserving the document hierarchy as tag_path arrays.

Each heading section with sufficient content becomes a ContextNode.
Container-only headings (no direct body text) are used for tag_path
construction but don't produce nodes.
"""

import re
import uuid
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

NAMESPACE_NODES = uuid.UUID("b4c3d2e1-f5a6-7890-bcde-fa1234567890")


@dataclass
class ContextNode:
    """A hierarchical chunk of structured document content."""
    node_id: str
    content: str
    tag_path: List[str]
    source_file: str
    source_type: str  # 'book' or 'documentation'
    heading_level: int
    heading_title: str
    parent_node_id: Optional[str] = None
    word_count: int = 0
    embedding: Optional[List[float]] = None

    def __post_init__(self):
        if not self.word_count:
            self.word_count = len(self.content.split())


def generate_node_id(source_file: str, tag_path: List[str], heading_title: str) -> str:
    """Deterministic UUID v5 for a context node."""
    identity = f"{source_file}:{'/'.join(tag_path)}:{heading_title}"
    return str(uuid.uuid5(NAMESPACE_NODES, identity))


def _find_headings(text: str) -> List[dict]:
    """Find all markdown headings with their positions."""
    pattern = re.compile(r'^(#{1,3})\s+(.+)$', re.MULTILINE)
    headings = []
    for m in pattern.finditer(text):
        headings.append({
            "level": len(m.group(1)),
            "title": m.group(2).strip(),
            "start": m.start(),
            "line_end": m.end(),
        })
    return headings


def _extract_direct_content(text: str) -> str:
    """Extract text before the first sub-heading within a section."""
    sub = re.search(r'^#{1,3}\s+', text, re.MULTILINE)
    if sub:
        return text[:sub.start()].strip()
    return text.strip()


def chunk_markdown(
    text: str,
    source_file: str,
    source_type: str = "book",
    base_tag_path: Optional[List[str]] = None,
    min_words: int = 50,
) -> List[ContextNode]:
    """
    Parse Markdown text by heading levels into hierarchical ContextNodes.

    Each heading's *direct* body text (before any sub-heading) becomes a node.
    The tag_path reflects the full heading ancestry. Container headings with
    no body text are used for hierarchy but produce no node.

    Args:
        text: Raw markdown content.
        source_file: Filename for lineage tracking.
        source_type: 'book' or 'documentation'.
        base_tag_path: Optional prefix for all tag_paths (e.g., ["DevOps"]).
        min_words: Minimum word count for a section to become a node.

    Returns:
        List of ContextNode objects, ordered by document position.
    """
    if base_tag_path is None:
        base_tag_path = []

    headings = _find_headings(text)

    if not headings:
        node_id = generate_node_id(source_file, base_tag_path, "Full Document")
        content = text.strip()
        if len(content.split()) < min_words:
            return []
        return [ContextNode(
            node_id=node_id,
            content=content,
            tag_path=base_tag_path + ["Full Document"],
            source_file=source_file,
            source_type=source_type,
            heading_level=1,
            heading_title="Full Document",
        )]

    # Extract content between each heading and the next
    sections = []
    for i, h in enumerate(headings):
        content_start = h["line_end"]
        content_end = headings[i + 1]["start"] if i + 1 < len(headings) else len(text)
        raw_content = text[content_start:content_end]
        direct_content = _extract_direct_content(raw_content)
        sections.append({
            "level": h["level"],
            "title": h["title"],
            "content": direct_content,
        })

    # Handle text before the first heading (preamble)
    preamble = text[:headings[0]["start"]].strip()
    if preamble and len(preamble.split()) >= min_words:
        node_id = generate_node_id(source_file, base_tag_path, "Preamble")
        sections.insert(0, {
            "level": 0,
            "title": "Preamble",
            "content": preamble,
        })

    # Build nodes with hierarchical tag_path
    nodes = []
    # Stack entries: (level, title, node_id_or_None)
    stack: List[tuple] = []

    for section in sections:
        level = section["level"]
        title = section["title"]
        content = section["content"]

        # Pop stack entries at same or deeper level
        while stack and stack[-1][0] >= level:
            stack.pop()

        tag_path = base_tag_path + [t for _, t, _ in stack] + [title]

        if len(content.split()) >= min_words:
            node_id = generate_node_id(source_file, tag_path, title)

            # Find nearest ancestor that has a stored node
            parent_id = None
            for _, _, nid in reversed(stack):
                if nid is not None:
                    parent_id = nid
                    break

            nodes.append(ContextNode(
                node_id=node_id,
                content=content,
                tag_path=tag_path,
                source_file=source_file,
                source_type=source_type,
                heading_level=level,
                heading_title=title,
                parent_node_id=parent_id,
            ))
            stack.append((level, title, node_id))
        else:
            # Container-only heading: track for hierarchy, no node stored
            stack.append((level, title, None))

    return nodes


def chunk_extracted_chapters(
    chapters: List[dict],
    book_name: str,
    source_file: str,
    base_tag_path: Optional[List[str]] = None,
    min_words: int = 50,
) -> List[ContextNode]:
    """
    Convert extracted book chapters (from EPUB/PDF) into ContextNodes.

    Each chapter is either further decomposed by markdown headings (if present)
    or stored as a single node.

    Args:
        chapters: List of dicts with 'title' and 'text' keys
            (output of extract_book_text.py extractors).
        book_name: Human-readable book title.
        source_file: Original file path for lineage.
        base_tag_path: Root tag_path prefix. Defaults to [book_name].
        min_words: Minimum words for a chunk to become a node.
    """
    if base_tag_path is None:
        base_tag_path = [book_name]

    all_nodes = []

    for chapter in chapters:
        title = chapter.get("title", "Unknown Chapter")
        text = chapter.get("text", "")

        if len(text.split()) < min_words:
            continue

        has_headings = bool(re.search(r'^#{1,3}\s+', text, re.MULTILINE))

        if has_headings:
            sub_nodes = chunk_markdown(
                text=text,
                source_file=source_file,
                source_type="book",
                base_tag_path=base_tag_path + [title],
                min_words=min_words,
            )
            all_nodes.extend(sub_nodes)
        else:
            tag_path = base_tag_path + [title]
            node_id = generate_node_id(source_file, tag_path, title)
            all_nodes.append(ContextNode(
                node_id=node_id,
                content=text,
                tag_path=tag_path,
                source_file=source_file,
                source_type="book",
                heading_level=2,
                heading_title=title,
            ))

    return all_nodes
