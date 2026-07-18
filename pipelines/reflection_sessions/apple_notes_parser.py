"""
Apple Notes Parser — turn exported Apple Notes (.md files) into pipeline chunks.

Apple Notes export as one Markdown file per note, with the note title as the
filename. Unlike OneNote there is no reliable per-note creation timestamp inside
the export, so we fall back to the file's modification time (the export date)
and treat Apple Notes dates as non-authoritative.

Reuses OneNoteChunk (it already duck-types ReflectionChunk with
raw_text / timestamp / prompts_summary / session_topic / chunk_index), so the
whole downstream pipeline works unchanged. The note title is prepended to the
body via OneNoteChunk.raw_text just like a OneNote page title.
"""

import logging
from datetime import datetime, timezone
from pathlib import Path

from .onenote_parser import OneNoteChunk

logger = logging.getLogger(__name__)

_MIN_CHARS = 15


def parse_apple_notes_export(
    input_dir: str | Path = "input/apple_notes",
    min_chars: int = _MIN_CHARS,
) -> list[OneNoteChunk]:
    """
    Load exported Apple Notes (.md) into OneNoteChunk objects.

    Args:
        input_dir: directory containing exported *.md notes.
        min_chars: skip notes whose text is shorter than this (scraps/stubs).

    De-duplicates by note title (filename stem): if the same note exists in
    multiple export folders that were merged here, only the first is kept.
    """
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(
            f"Apple Notes directory not found: {input_dir}. "
            f"Copy your exported .md notes there first."
        )

    md_files = sorted(input_dir.glob("*.md"))
    logger.info(f"Found {len(md_files)} .md notes in {input_dir}")

    chunks: list[OneNoteChunk] = []
    seen_titles: set[str] = set()
    skipped_empty = skipped_dupe = 0

    for md in md_files:
        title = md.stem.strip()
        if title in seen_titles:
            skipped_dupe += 1
            continue

        body_text = md.read_text(encoding="utf-8", errors="replace").strip()
        if len(body_text) < min_chars:
            skipped_empty += 1
            continue

        seen_titles.add(title)
        mtime = datetime.fromtimestamp(md.stat().st_mtime, tz=timezone.utc)

        chunks.append(OneNoteChunk(
            page_id=f"applenote::{title}",
            title=title,
            body_text=body_text,
            created=mtime,
            modified=mtime,
            notebook="Apple Notes",
            section="",
        ))

    # Stable order (by title) → deterministic chunk_index.
    chunks.sort(key=lambda c: c.title)
    for i, chunk in enumerate(chunks):
        chunk.chunk_index = i

    logger.info(
        f"Parsed {len(chunks)} Apple Notes "
        f"({skipped_empty} empty/short skipped, {skipped_dupe} duplicate titles skipped)"
    )
    return chunks


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "input/apple_notes"
    chunks = parse_apple_notes_export(path)
    print(f"Parsed {len(chunks)} chunks")
    for c in chunks[:8]:
        print(f"[{c.chunk_index}] {c.title[:60]}  ({len(c.body_text)} chars)")
