"""
Second-pass enrichment for PRD-required fields.

Extracts from saved intermediate data:
  - emotional_markers (jsonb): quantified emotion scores
  - cognitive_distortions (text[]): labeled distortion types
  - deep_tags (text[]): hierarchical pattern tags
  - severity_level (int 1-10): for emergency interception

Runs on already-refined results, so only needs the raw_input text.
Uses a lightweight model (gpt-4o-mini) since this is classification, not synthesis.
"""

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Optional

from openai import OpenAI

logger = logging.getLogger(__name__)


ENRICH_PROMPT = """Analyze this personal reflection/diary entry and extract psychological metadata.

# Output (strict JSON only)
{{
  "emotional_markers": {{
    // Score each detected emotion 0.0-1.0. Only include emotions actually present.
    // Common keys: anxiety, frustration, sadness, anger, shame, guilt, fear,
    // helplessness, loneliness, excitement, relief, pride, gratitude, hope
    // Example: {{"anxiety": 0.8, "frustration": 0.4}}
  }},

  "cognitive_distortions": [
    // List any cognitive distortions present. Use standard CBT labels in Chinese:
    // "非黑即白思维", "灾难化", "过度概括", "心理过滤", "否定正面",
    // "读心术", "算命", "放大/缩小", "情绪化推理", "应该式思维",
    // "贴标签", "个人化"
    // Empty array if none detected or if this is a pure informational query.
  ],

  "deep_tags": [
    // Hierarchical tags using ">" separator. 2-4 tags per entry.
    // Level 1: Pattern category (e.g., "认知模式", "关系动力", "身份认同", "情绪调节", "行为模式")
    // Level 2: Specific pattern
    // Level 3 (optional): Manifestation
    // Examples: "关系动力 > 讨好型依附 > 职场上下级",
    //           "认知模式 > 完美主义 > 技术学习"
  ],

  "severity_level": 0
  // 1-10 scale:
  // 1-3: Neutral / informational / mild reflection
  // 4-6: Moderate emotional activation, clear pattern but manageable
  // 7-8: Significant distress, strong trauma activation, needs attention
  // 9-10: Crisis-level, self-harm ideation, requires immediate intervention
  // Use 1-2 for pure technical/informational queries.
}}

# Rules
1. Return ONLY valid JSON. No commentary.
2. For pure informational queries (e.g., "what is OAuth"), return minimal:
   {{"emotional_markers": {{}}, "cognitive_distortions": [], "deep_tags": ["学习成长 > 技术查询"], "severity_level": 1}}
3. Be clinically precise with emotion scoring — don't inflate.
4. deep_tags MUST use the ">" hierarchy separator.

# Entry
{raw_input}"""


@dataclass
class EnrichmentResult:
    """Fields extracted in the enrichment pass."""
    chunk_index: int
    emotional_markers: dict
    cognitive_distortions: list[str]
    deep_tags: list[str]
    severity_level: int


def _parse_response(text: str) -> dict:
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
    return parsed if isinstance(parsed, dict) else {}


def _enrich_one(
    chunk_index: int,
    raw_input: str,
    client: OpenAI,
    model_id: str,
) -> EnrichmentResult:
    try:
        response = client.chat.completions.create(
            model=model_id,
            messages=[{
                "role": "user",
                "content": ENRICH_PROMPT.format(raw_input=raw_input[:15000]),
            }],
            temperature=0.2,
            max_tokens=500,
            response_format={"type": "json_object"},
        )

        parsed = _parse_response(response.choices[0].message.content)

        return EnrichmentResult(
            chunk_index=chunk_index,
            emotional_markers=parsed.get("emotional_markers", {}),
            cognitive_distortions=parsed.get("cognitive_distortions", []),
            deep_tags=parsed.get("deep_tags", []),
            severity_level=int(parsed.get("severity_level", 1)),
        )

    except Exception as e:
        logger.error(f"Enrichment failed for chunk {chunk_index}: {e}")
        return EnrichmentResult(
            chunk_index=chunk_index,
            emotional_markers={},
            cognitive_distortions=[],
            deep_tags=[],
            severity_level=1,
        )


def enrich_concurrent(
    records: list[dict],
    api_key: Optional[str] = None,
    model_id: str = "gpt-4o-mini",
    base_url: str = "https://api.openai.com/v1",
    max_workers: int = 8,
) -> list[EnrichmentResult]:
    """
    Run enrichment pass on saved intermediate results.

    Args:
        records: list of dicts from the saved intermediate JSON,
                 each must have 'chunk_index' and 'raw_input'.
        model_id: use gpt-4o-mini (cheap, fast, sufficient for classification).
    """
    client = OpenAI(
        api_key=api_key or os.getenv("OPENAI_API_KEY"),
        base_url=base_url,
    )

    total = len(records)
    results: list[Optional[EnrichmentResult]] = [None] * total
    completed = 0

    def _worker(idx: int, rec: dict) -> tuple[int, EnrichmentResult]:
        return idx, _enrich_one(
            rec["chunk_index"], rec["raw_input"], client, model_id
        )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_worker, i, rec): i
            for i, rec in enumerate(records)
        }

        for future in as_completed(futures):
            idx, result = future.result()
            results[idx] = result
            completed += 1
            if completed % 100 == 0 or completed == total:
                logger.info(f"Enrichment progress: {completed}/{total}")

    return [r for r in results if r is not None]
