"""
OneNote Parser — turn fetched OneNote pages into pipeline-compatible chunks.

Reads the output of onenote_fetcher.py (manifest.json + pages/*.html), strips
each page's HTML down to clean text, and produces OneNoteChunk objects.

OneNoteChunk intentionally exposes the SAME properties the refiner/vectorizer
rely on (raw_text, timestamp, chunk_index, prompts_summary, session_topic), so
it is a drop-in replacement for the Gemini ReflectionChunk — the entire
downstream pipeline (refine → vectorize → consolidate → enrich → upload) works
unchanged.

Design choice: one OneNote page == one chunk. Unlike Gemini's prompt/response
turns, a OneNote page is already a self-contained "thought node," and its
createdDateTime is the real historical timestamp we want in `created_at`.
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

logger = logging.getLogger(__name__)

# Block-level tags that should introduce a line break when flattened to text.
_BLOCK_TAGS = {
    "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
    "ul", "ol", "table", "blockquote", "section", "article",
}
_SKIP_TAGS = {"style", "script", "head", "title"}

# Minimum clean-text length for a page to be worth keeping (skips empty stubs).
_MIN_CHARS = 15


class _HTMLTextExtractor(HTMLParser):
    """Flatten OneNote page HTML into readable plain text."""

    def __init__(self):
        super().__init__()
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data):
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        # Collapse runs of blank lines / trailing whitespace.
        lines = [ln.strip() for ln in raw.splitlines()]
        cleaned = "\n".join(ln for ln in lines if ln)
        return cleaned.strip()


def html_to_text(html: str) -> str:
    extractor = _HTMLTextExtractor()
    extractor.feed(html)
    return extractor.get_text()


def _parse_timestamp(raw: str | None) -> datetime:
    """Parse Graph ISO-8601 timestamps (e.g. '2024-03-09T14:22:05Z')."""
    if not raw:
        return datetime.min
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return datetime.min


@dataclass
class OneNoteChunk:
    """
    One OneNote page as a pipeline chunk.

    Duck-types ReflectionChunk: exposes raw_text / timestamp / prompts_summary /
    session_topic / chunk_index so the refiner and vectorizer accept it directly.
    """
    page_id: str
    title: str
    body_text: str
    created: datetime
    modified: datetime
    notebook: str = ""
    section: str = ""
    chunk_index: int = 0
    # Content class assigned by the Apple Notes router (unused by OneNote).
    # 'reflection' (incident/analysis) or 'framework' (reusable SOP/playbook).
    entry_type: str = "reflection"

    @property
    def timestamp(self) -> datetime:
        """Real historical timestamp = page creation time."""
        return self.created

    @property
    def raw_text(self) -> str:
        """Original content, preserved. Title is prepended for context."""
        header = self.title.strip()
        if header and header not in self.body_text[:len(header) + 5]:
            return f"{header}\n\n{self.body_text}".strip()
        return self.body_text.strip()

    @property
    def prompts_summary(self) -> str:
        """Notebook > Section > Title breadcrumb, used as light metadata."""
        crumbs = [c for c in (self.notebook, self.section, self.title) if c]
        return " > ".join(crumbs)

    @property
    def session_topic(self) -> str:
        return (self.title or self.body_text[:80]).strip()[:200]


def parse_onenote_export(
    input_dir: str | Path = "input/onenote",
    min_chars: int = _MIN_CHARS,
) -> list[OneNoteChunk]:
    """
    Load fetched OneNote pages into OneNoteChunk objects (oldest first).

    Args:
        input_dir: directory containing manifest.json and pages/*.html
                   (the output of onenote_fetcher.fetch_all).
        min_chars: skip pages whose clean text is shorter than this.
    """
    input_dir = Path(input_dir)
    manifest_path = input_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No manifest.json in {input_dir}. "
            f"Run onenote_fetcher first: "
            f"python -m pipelines.reflection_sessions.onenote_fetcher"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    logger.info(f"Loaded manifest with {len(manifest)} pages from {manifest_path}")

    chunks: list[OneNoteChunk] = []
    skipped_empty = 0

    for entry in manifest:
        html_path = input_dir / entry["html_file"]
        if not html_path.exists():
            logger.warning(f"Missing HTML file: {html_path}")
            continue

        body_text = html_to_text(html_path.read_text(encoding="utf-8"))
        if len(body_text) < min_chars:
            skipped_empty += 1
            continue

        chunks.append(OneNoteChunk(
            page_id=entry["id"],
            title=entry.get("title", ""),
            body_text=body_text,
            created=_parse_timestamp(entry.get("created")),
            modified=_parse_timestamp(entry.get("modified")),
            notebook=entry.get("notebook", ""),
            section=entry.get("section", ""),
        ))

    chunks.sort(key=lambda c: c.created)
    for i, chunk in enumerate(chunks):
        chunk.chunk_index = i

    logger.info(
        f"Parsed {len(chunks)} OneNote chunks "
        f"({skipped_empty} empty/short pages skipped)"
    )
    return chunks


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "input/onenote"
    chunks = parse_onenote_export(path)

    print(f"Parsed {len(chunks)} chunks")
    if chunks:
        print(f"Date range: {chunks[0].created} — {chunks[-1].created}")
        print()
        for c in chunks[:5]:
            print(f"[{c.chunk_index}] {c.created}  ({c.prompts_summary})")
            print(f"    {c.raw_text[:120]}...")
            print()
