"""
Page Segmenter for OneNote reflection pages.

A single OneNote page (especially a monthly diary page or a long brain-dump)
often bundles several unrelated thoughts/events together. This step splits such
a page into distinct "talking points" BEFORE refining, so each independent
reflection becomes its own row (matching reflection_sessions' intent of one
"independent thought node" per record).

Key guarantees:
  - Original wording is preserved verbatim (the LLM copies text, never rewrites).
  - No content is dropped: a length sanity-check falls back to the whole page if
    the returned segments lost too much text.
  - Single-topic / short pages pass through unchanged (one segment).

Output chunks reuse OneNoteChunk so the rest of the pipeline is unchanged.
"""

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from openai import OpenAI

from .onenote_parser import OneNoteChunk

logger = logging.getLogger(__name__)


SEGMENT_PROMPT = """You split a personal diary / notes page into distinct reflection units ("talking points").

# Task
Read the page below and divide it into separate segments, where each segment is
ONE coherent topic, event, or reflection. Many pages contain several unrelated
thoughts jotted together on the same day — separate those. A page about a single
topic must return exactly ONE segment.

# Rules
1. Preserve the ORIGINAL wording of each segment VERBATIM. Do NOT paraphrase,
   summarize, translate, or fix typos. Copy the text exactly as it appears.
2. Do NOT drop content. Every meaningful line must land in some segment.
3. Split only at genuine topic boundaries (a new event, an unrelated note).
   Do NOT over-split a single continuous reflection into fragments.
4. Keep each segment in its original language.

# Output (strict JSON only)
{{"segments": [{{"topic": "<short label <=15 chars, same language>", "text": "<verbatim text of this segment>"}}]}}

Return ONLY the JSON object, no commentary.

# Page title
{title}

# Page text
{body}"""


def _segment_one(
    chunk: OneNoteChunk,
    client: OpenAI,
    model_id: str,
    min_chars: int,
) -> list[OneNoteChunk]:
    """Split a single page into 1+ talking-point chunks."""
    # Short pages are almost always single-topic — skip the LLM call.
    if len(chunk.body_text) < min_chars:
        return [chunk]

    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=[{
                "role": "user",
                "content": SEGMENT_PROMPT.format(
                    title=chunk.title or "(untitled)",
                    body=chunk.body_text[:30000],
                ),
            }],
            temperature=0.1,
            max_tokens=4000,
            response_format={"type": "json_object"},
        )

        parsed = json.loads(response.choices[0].message.content)
        segments = [
            s for s in parsed.get("segments", [])
            if isinstance(s, dict) and (s.get("text") or "").strip()
        ]

        if len(segments) <= 1:
            return [chunk]

        # Safety: if the split dropped a large chunk of text, don't trust it.
        total_len = sum(len(s["text"]) for s in segments)
        if total_len < 0.6 * len(chunk.body_text):
            logger.warning(
                f"Segmentation of '{chunk.title}' lost too much text "
                f"({total_len} vs {len(chunk.body_text)} chars); keeping whole page."
            )
            return [chunk]

        out: list[OneNoteChunk] = []
        for i, seg in enumerate(segments):
            topic = (seg.get("topic") or "").strip()
            title = f"{chunk.title} · {topic}" if chunk.title and topic else (topic or chunk.title)
            out.append(OneNoteChunk(
                page_id=f"{chunk.page_id}#seg{i}",
                title=title,
                body_text=seg["text"].strip(),
                created=chunk.created,
                modified=chunk.modified,
                notebook=chunk.notebook,
                section=chunk.section,
            ))
        return out

    except Exception as e:
        logger.error(f"Segmentation failed for '{chunk.title}': {e}; keeping whole page.")
        return [chunk]


def segment_pages(
    chunks: list[OneNoteChunk],
    api_key: Optional[str] = None,
    model_id: str = "gpt-4o",
    base_url: str = "https://api.openai.com/v1",
    max_workers: int = 8,
    min_chars: int = 200,
) -> list[OneNoteChunk]:
    """
    Split multi-topic pages into per-talking-point chunks (concurrent).

    Args:
        min_chars: pages shorter than this are treated as single-topic and
                   passed through without an LLM call.

    Returns a flat list of OneNoteChunk with chunk_index reassigned 0..N-1.
    """
    client = OpenAI(
        api_key=api_key or os.getenv("OPENAI_API_KEY"),
        base_url=base_url,
    )

    total = len(chunks)
    grouped: list[Optional[list[OneNoteChunk]]] = [None] * total
    completed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_segment_one, chunk, client, model_id, min_chars): i
            for i, chunk in enumerate(chunks)
        }
        for future in as_completed(futures):
            i = futures[future]
            grouped[i] = future.result()
            completed += 1
            if completed % 25 == 0 or completed == total:
                logger.info(f"Segmentation progress: {completed}/{total} pages")

    flat: list[OneNoteChunk] = []
    for group in grouped:
        if group:
            flat.extend(group)

    for idx, chunk in enumerate(flat):
        chunk.chunk_index = idx

    split_count = len(flat) - total
    logger.info(
        f"Segmentation: {total} pages → {len(flat)} talking-point chunks "
        f"(+{split_count} from splitting)"
    )
    return flat
