"""
Semantic Chunker for Gemini conversation entries.

Groups related conversation turns into coherent semantic chunks based on:
1. Temporal proximity (conversations within a short time window)
2. Topic continuity (follow-up questions on the same subject)

Pre-filters out noise:
- Pure utility prompts (rephrase, translate, grammar check)
- Pure informational lookups (what is X, how to install Y)

Each chunk represents one "independent event" or "independent thought node"
with its real historical timestamp preserved.
"""

import re
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .parser import GeminiEntry

logger = logging.getLogger(__name__)


@dataclass
class ReflectionChunk:
    """A semantically coherent chunk of one or more conversation turns."""
    entries: list[GeminiEntry] = field(default_factory=list)
    chunk_index: int = 0

    @property
    def timestamp(self) -> datetime:
        """Real historical timestamp = earliest entry in the chunk."""
        return min(e.timestamp for e in self.entries)

    @property
    def raw_text(self) -> str:
        """Full concatenated text preserving all original content."""
        parts = []
        for e in self.entries:
            parts.append(f"[User Prompt]: {e.prompt}")
            if e.response_text:
                parts.append(f"[Gemini Response]: {e.response_text}")
            parts.append("")
        return "\n".join(parts).strip()

    @property
    def prompts_summary(self) -> str:
        """Concatenation of all user prompts in this chunk."""
        return " | ".join(e.prompt for e in self.entries)

    @property
    def session_topic(self) -> str:
        """First prompt as a topic label for the session."""
        return self.entries[0].prompt[:200] if self.entries else ""


# ─── Follow-up Detection ──────────────────────────────────────────────────────

_FOLLOWUP_INDICATORS = re.compile(
    r'^(用中文|rephrase|you misread|'
    r'那|那么|还有|另外|如果|所以|'
    r'what about|and |also |but |so |how about|'
    r'can you|could you|please )',
    re.IGNORECASE,
)

_SHORT_FOLLOWUP_MAX_LEN = 30


def _is_followup(current: GeminiEntry, previous: GeminiEntry,
                 time_gap: timedelta) -> bool:
    """Determine if current entry is a follow-up to previous."""
    if time_gap > timedelta(minutes=30):
        return False

    prompt = current.prompt.strip()

    if _FOLLOWUP_INDICATORS.match(prompt):
        return True

    if len(prompt) < _SHORT_FOLLOWUP_MAX_LEN and time_gap < timedelta(minutes=10):
        return True

    return False


# ─── Noise Filter ─────────────────────────────────────────────────────────────
# Two tiers:
#   1. PURE_UTILITY: rephrase / translate / grammar — zero reflective value,
#      dropped entirely (saves LLM tokens).
#   2. PURE_LOOKUP: "what is X" / "how to install Y" — informational queries
#      with no self-awareness signal, also dropped.
#
# Chunks where the FIRST prompt (the topic-setter) matches these patterns
# are filtered. If a reflective prompt happens to contain "translate" mid-
# sentence (e.g., "I always translate my emotions into logic"), the ^anchor
# ensures it is NOT filtered.

_PURE_UTILITY_PATTERNS = re.compile(
    r'^('
    # English utility verbs at start
    r'rephrase\b|rewrite\b|proofread\b|paraphrase\b|polish\b|'
    r'spell check\b|grammar check\b|fix the grammar\b|correct my\b|'
    r'make it (more|less|shorter|longer|formal|casual|concise)\b|'
    r'shorter version\b|longer version\b|'
    r'translate (to|this|into)\b|'
    r'write me a (letter|email|note|message|reply|response) to\b|'
    r'write a (gift note|thank you|recommendation)\b|'
    r'draft (a |an )?(email|letter|message|reply)\b|'
    # Chinese utility
    r'翻译成|翻成|用中文$|用英文$|'
    r'改写|润色|纠正语法'
    r')',
    re.IGNORECASE,
)

_PURE_LOOKUP_PATTERNS = re.compile(
    r'^('
    # English lookups
    r'what is (a |an |the )?(?!wrong|happening|going on|my problem|bothering)'
    r'[A-Za-z0-9\s\-_./]+\??$|'
    r'what are (the )?(common |main |different )?[A-Za-z0-9\s\-_./]+\??$|'
    r'define [A-Za-z0-9\s\-_./]+$|'
    r'explain (briefly )?(what is|this code|this error)\b|'
    r'how to (install|setup|set up|configure|enable|download)\b|'
    r'how do i (install|setup|set up|configure|enable|download)\b|'
    # Chinese lookups
    r'什么是[A-Za-z0-9\s\-_./，、]+$|'
    r'(直观)?解释(一下)?(什么是|PySpark|AWS|oauth|enforce|swagger|'
    r'symantec|encoder|cryptic|kerberos|vpc|cidr|edm|postman|docker|'
    r'kubernetes|terraform|helm|nginx|redis|kafka|spark|grafana|'
    r'prometheus|airflow|dbt|glue|databricks|lambda)\b'
    r')',
    re.IGNORECASE,
)


def _is_noise_chunk(chunk: "ReflectionChunk") -> str | None:
    """
    Check if a chunk is pure noise.
    Returns the noise category string if filtered, None if it should be kept.
    """
    first_prompt = chunk.entries[0].prompt.strip()

    if _PURE_UTILITY_PATTERNS.match(first_prompt):
        return "utility"

    if _PURE_LOOKUP_PATTERNS.match(first_prompt):
        return "lookup"

    return None


def chunk_entries(entries: list[GeminiEntry],
                  max_gap_minutes: int = 30,
                  filter_noise: bool = True) -> list[ReflectionChunk]:
    """
    Group conversation entries into semantic chunks, then filter noise.

    Grouping rules:
    - Entries within max_gap_minutes of each other AND on the same topic
      are merged into one chunk.
    - Follow-up indicators (short replies, "用中文", "rephrase", etc.)
      always merge with the previous entry.
    - Otherwise, each entry becomes its own chunk.

    Noise filtering (when filter_noise=True):
    - Removes pure utility chunks (rephrase, translate, grammar)
    - Removes pure lookup chunks (what is X, how to install Y)

    Returns chunks sorted chronologically with 0-based chunk_index.
    """
    if not entries:
        return []

    sorted_entries = sorted(entries, key=lambda e: e.timestamp)

    raw_chunks: list[ReflectionChunk] = []
    current_chunk = ReflectionChunk(entries=[sorted_entries[0]])

    for i in range(1, len(sorted_entries)):
        prev = sorted_entries[i - 1]
        curr = sorted_entries[i]
        gap = curr.timestamp - prev.timestamp

        if _is_followup(curr, prev, gap):
            current_chunk.entries.append(curr)
        else:
            raw_chunks.append(current_chunk)
            current_chunk = ReflectionChunk(entries=[curr])

    raw_chunks.append(current_chunk)

    if filter_noise:
        chunks = []
        filtered = {"utility": 0, "lookup": 0}
        for chunk in raw_chunks:
            noise_type = _is_noise_chunk(chunk)
            if noise_type:
                filtered[noise_type] += 1
            else:
                chunks.append(chunk)
        logger.info(
            f"Noise filter: dropped {filtered['utility']} utility + "
            f"{filtered['lookup']} lookup chunks "
            f"({sum(filtered.values())} total, "
            f"{len(raw_chunks)} → {len(chunks)})"
        )
    else:
        chunks = raw_chunks

    for i, chunk in enumerate(chunks):
        chunk.chunk_index = i

    return chunks


if __name__ == "__main__":
    import sys
    from .parser import parse_gemini_html

    path = sys.argv[1] if len(sys.argv) > 1 else "input/gemini_chats/MyActivity.html"
    entries = parse_gemini_html(path)
    chunks = chunk_entries(entries)

    print(f"Entries: {len(entries)} → Chunks: {len(chunks)}")
    print()
    for c in chunks[:10]:
        turns = len(c.entries)
        print(f"[Chunk {c.chunk_index}] {c.timestamp} ({turns} turn{'s' if turns > 1 else ''})")
        print(f"    Topic: {c.session_topic[:80]}")
        print(f"    Raw text: {len(c.raw_text)} chars")
        print()
