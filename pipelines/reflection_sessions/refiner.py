"""
Refining Agent for reflection session chunks.

Processes raw diary/chat chunks through a strong LLM to extract structured
fields: refined_insight, pattern_type, trigger_event, domain.

Supports two modes:
  1. Synchronous (default): sequential API calls, good for small batches
  2. Batch API: creates an OpenAI Batch for async processing of large sets
"""

import json
import time
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from openai import OpenAI

from .chunker import ReflectionChunk

logger = logging.getLogger(__name__)


# ─── Personal Pattern Dictionary ───────────────────────────────────────────────
# These are candidate labels the LLM can choose from (or propose new ones).
PATTERN_DICTIONARY = [
    "讨好型妥协",
    "智力优越感防御",
    "匮乏感应激",
    "完美主义拖延",
    "回避型情感隔离",
    "过度责任化",
    "创伤性自我批判",
    "比较焦虑",
    "控制欲补偿",
    "边界模糊",
    "冒名顶替综合征",
    "情绪化决策",
    "过度规划逃避行动",
    "外部验证依赖",
    "身份认同焦虑",
    # ── Workplace / professional anti-patterns (Personal Codex taxonomy) ──
    # Added for Apple Notes ingestion. Bilingual label = Chinese canonical name
    # so cross-source recurrence counting groups the same trap together.
    "预言者困境",        # Cassandra Complex — right about a disaster, no political capital to prevent it
    "技术精英傲慢",      # Technical Aristocracy — dismissing non-technical concerns as "stupid"
    "殉道式过度承担",    # Martyrdom — silently absorbing all the work, then resentment
    "真话优越感",        # Truth-Telling Intoxication — confusing brutal honesty with moral superiority
    "向上管理缺失",      # Failure to manage upward visibility / info vacuum
]

DOMAIN_OPTIONS = [
    "职场", "原生家庭", "亲密关系", "自我实现",
    "财务", "健康", "学习成长", "社交", "其他",
]


# ─── Refining Prompt ───────────────────────────────────────────────────────────

REFINE_PROMPT = """# Role
You are a Trauma-Informed Self-Awareness Analyst. You specialize in
distilling raw, emotionally-charged personal diary entries and AI chat
logs into structured psychological insight records.

# Task
Analyze the following raw diary/chat chunk and extract structured fields.
This is a real person's private reflection — treat it with clinical
precision and radical empathy.

# Output Format (strict JSON)
Return ONLY a JSON object with these fields:

{{
  "refined_insight": "<High-signal summary: 1) What is the core pain point? 2) What is the subconscious/trauma logic at play? 3) How would the ideal future self reframe this? Strip all emotional noise. Write in the same language as the input. This will be embedded as a vector — make it semantically rich and precise.>",

  "pattern_type": "<Match ONE label from the pattern dictionary below, or propose a new one in the same style if none fits. Must be a concise Chinese label.>",

  "trigger_event": "<Objective trigger event. Strip all subjective emotional modifiers. State only what happened factually. Example: 'Manager interrupted my technical presentation in the team meeting'. If no clear trigger, write 'N/A'.>",

  "domain": "<One of: 职场 / 原生家庭 / 亲密关系 / 自我实现 / 财务 / 健康 / 学习成长 / 社交 / 其他>"
}}

# Pattern Dictionary (reference — pick the best match or propose new)
{pattern_dict}

# Domain Options
{domain_options}

# Rules
1. Write refined_insight in the SAME LANGUAGE as the input text.
2. refined_insight should be 2-5 sentences, dense with meaning. No filler.
3. pattern_type must be a short Chinese label (2-6 characters).
4. trigger_event must be purely factual — no "I felt", "it made me", etc.
5. If the content is a technical question with no emotional/reflective content
   (e.g., "explain PySpark", "how to do X in Python"), set all fields to
   indicate this is an informational query:
   - refined_insight: brief description of what was asked
   - pattern_type: "信息查询"
   - trigger_event: "N/A"
   - domain: "学习成长" or "其他"
6. Return ONLY valid JSON. No markdown fences, no commentary.

# Raw Input
{raw_input}
"""


@dataclass
class RefinedResult:
    """Structured output from the refining agent."""
    chunk_index: int
    raw_input: str
    refined_insight: str
    pattern_type: str
    trigger_event: str
    domain: str
    prompt_text: str
    session_topic: str
    timestamp: str  # ISO format
    # ── Apple Notes extensions (default-safe for the OneNote/Gemini paths) ──
    entry_type: str = "reflection"            # 'reflection' | 'framework'
    resolution: Optional[dict] = None          # {"recommendation": str, "concept": str}
    strategic_analysis: str = ""               # parallel strategic-lens read (dual voice)


def _build_prompt(chunk: ReflectionChunk) -> str:
    return REFINE_PROMPT.format(
        pattern_dict="\n".join(f"- {p}" for p in PATTERN_DICTIONARY),
        domain_options=" / ".join(DOMAIN_OPTIONS),
        raw_input=chunk.raw_text[:30000],
    )


def _parse_llm_response(text: str) -> dict:
    """Extract JSON from LLM response, handling markdown fences and arrays."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    if text.startswith("json"):
        text = text[4:].strip()

    parsed = json.loads(text)

    if isinstance(parsed, list):
        parsed = parsed[0] if parsed else {}
    if not isinstance(parsed, dict):
        parsed = {"refined_insight": str(parsed)}

    return parsed


def _refine_one_chunk(
    chunk: ReflectionChunk,
    client: OpenAI,
    model_id: str,
    temperature: float,
    max_tokens: int,
) -> RefinedResult:
    """Process a single chunk. Used by both sync and concurrent modes."""
    prompt = _build_prompt(chunk)

    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )

        parsed = _parse_llm_response(response.choices[0].message.content)

        return RefinedResult(
            chunk_index=chunk.chunk_index,
            raw_input=chunk.raw_text,
            refined_insight=parsed.get("refined_insight", ""),
            pattern_type=parsed.get("pattern_type", ""),
            trigger_event=parsed.get("trigger_event", "N/A"),
            domain=parsed.get("domain", "其他"),
            prompt_text=chunk.prompts_summary,
            session_topic=chunk.session_topic,
            timestamp=chunk.timestamp.isoformat(),
        )

    except Exception as e:
        logger.error(f"Failed to refine chunk {chunk.chunk_index}: {e}")
        return RefinedResult(
            chunk_index=chunk.chunk_index,
            raw_input=chunk.raw_text,
            refined_insight=f"[REFINE_ERROR: {e}]",
            pattern_type="处理失败",
            trigger_event="N/A",
            domain="其他",
            prompt_text=chunk.prompts_summary,
            session_topic=chunk.session_topic,
            timestamp=chunk.timestamp.isoformat(),
        )


def refine_sync(
    chunks: list[ReflectionChunk],
    model_id: str = "gpt-4o",
    api_key: Optional[str] = None,
    base_url: str = "https://api.openai.com/v1",
    temperature: float = 0.3,
    max_tokens: int = 2000,
) -> list[RefinedResult]:
    """
    Process chunks sequentially via chat completions.
    Good for ≤50 chunks or debugging.
    """
    import os
    client = OpenAI(
        api_key=api_key or os.getenv("OPENAI_API_KEY"),
        base_url=base_url,
    )

    results = []
    total = len(chunks)

    for i, chunk in enumerate(chunks):
        logger.info(f"Refining chunk {i+1}/{total} (index={chunk.chunk_index})")
        result = _refine_one_chunk(chunk, client, model_id, temperature, max_tokens)
        results.append(result)

    return results


def refine_concurrent(
    chunks: list[ReflectionChunk],
    model_id: str = "gpt-4o",
    api_key: Optional[str] = None,
    base_url: str = "https://api.openai.com/v1",
    temperature: float = 0.3,
    max_tokens: int = 2000,
    max_workers: int = 8,
) -> list[RefinedResult]:
    """
    Process chunks concurrently with a thread pool.
    8 workers ≈ 8x throughput vs sequential.
    """
    import os
    from concurrent.futures import ThreadPoolExecutor, as_completed

    client = OpenAI(
        api_key=api_key or os.getenv("OPENAI_API_KEY"),
        base_url=base_url,
    )

    total = len(chunks)
    results: list[Optional[RefinedResult]] = [None] * total
    completed = 0

    def _worker(idx: int, chunk: ReflectionChunk) -> tuple[int, RefinedResult]:
        return idx, _refine_one_chunk(chunk, client, model_id, temperature, max_tokens)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_worker, i, chunk): i
            for i, chunk in enumerate(chunks)
        }

        for future in as_completed(futures):
            idx, result = future.result()
            results[idx] = result
            completed += 1
            if completed % 50 == 0 or completed == total:
                logger.info(f"Progress: {completed}/{total} chunks refined")

    return [r for r in results if r is not None]


# ─── Batch API Mode ────────────────────────────────────────────────────────────

def create_batch_file(
    chunks: list[ReflectionChunk],
    output_path: str | Path,
    model_id: str = "gpt-4o",
    temperature: float = 0.3,
    max_tokens: int = 2000,
) -> Path:
    """
    Create a JSONL file for OpenAI Batch API.
    Each line is one request for one chunk.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            request = {
                "custom_id": f"chunk-{chunk.chunk_index}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model_id,
                    "messages": [{"role": "user", "content": _build_prompt(chunk)}],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "response_format": {"type": "json_object"},
                },
            }
            f.write(json.dumps(request, ensure_ascii=False) + "\n")

    logger.info(f"Wrote {len(chunks)} batch requests to {output_path}")
    return output_path


def submit_batch(
    jsonl_path: str | Path,
    api_key: Optional[str] = None,
) -> str:
    """
    Upload JSONL and submit an OpenAI Batch job.
    Returns the batch ID for polling.
    """
    import os
    client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

    jsonl_path = Path(jsonl_path)
    with open(jsonl_path, "rb") as f:
        uploaded = client.files.create(file=f, purpose="batch")

    batch = client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={"pipeline": "reflection_sessions"},
    )

    logger.info(f"Batch submitted: id={batch.id}, status={batch.status}")
    return batch.id


def poll_batch(
    batch_id: str,
    api_key: Optional[str] = None,
    poll_interval: int = 30,
    max_wait: int = 3600,
) -> Optional[str]:
    """
    Poll a batch job until completion. Returns output file ID or None.
    """
    import os
    client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

    elapsed = 0
    while elapsed < max_wait:
        batch = client.batches.retrieve(batch_id)
        logger.info(f"Batch {batch_id}: status={batch.status}, "
                     f"completed={batch.request_counts.completed}/"
                     f"{batch.request_counts.total}")

        if batch.status == "completed":
            return batch.output_file_id
        if batch.status in ("failed", "expired", "cancelled"):
            logger.error(f"Batch {batch_id} ended with status: {batch.status}")
            if batch.errors:
                for err in batch.errors.data:
                    logger.error(f"  Error: {err.message}")
            return None

        time.sleep(poll_interval)
        elapsed += poll_interval

    logger.error(f"Batch {batch_id} timed out after {max_wait}s")
    return None


def download_batch_results(
    output_file_id: str,
    chunks: list[ReflectionChunk],
    api_key: Optional[str] = None,
) -> list[RefinedResult]:
    """
    Download and parse batch results into RefinedResult objects.
    """
    import os
    client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

    content = client.files.content(output_file_id)
    lines = content.text.strip().split("\n")

    chunk_map = {f"chunk-{c.chunk_index}": c for c in chunks}
    results = []

    for line in lines:
        record = json.loads(line)
        custom_id = record["custom_id"]
        chunk = chunk_map.get(custom_id)
        if not chunk:
            logger.warning(f"Unknown custom_id in batch results: {custom_id}")
            continue

        try:
            body = record["response"]["body"]
            text = body["choices"][0]["message"]["content"]
            parsed = _parse_llm_response(text)

            results.append(RefinedResult(
                chunk_index=chunk.chunk_index,
                raw_input=chunk.raw_text,
                refined_insight=parsed.get("refined_insight", ""),
                pattern_type=parsed.get("pattern_type", ""),
                trigger_event=parsed.get("trigger_event", "N/A"),
                domain=parsed.get("domain", "其他"),
                prompt_text=chunk.prompts_summary,
                session_topic=chunk.session_topic,
                timestamp=chunk.timestamp.isoformat(),
            ))
        except Exception as e:
            logger.error(f"Failed to parse batch result for {custom_id}: {e}")
            results.append(RefinedResult(
                chunk_index=chunk.chunk_index,
                raw_input=chunk.raw_text,
                refined_insight=f"[BATCH_PARSE_ERROR: {e}]",
                pattern_type="处理失败",
                trigger_event="N/A",
                domain="其他",
                prompt_text=chunk.prompts_summary,
                session_topic=chunk.session_topic,
                timestamp=chunk.timestamp.isoformat(),
            ))

    results.sort(key=lambda r: r.chunk_index)
    return results
