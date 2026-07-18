"""
Apple Notes router + refiner.

Two stages, both concurrent:

  1. classify_concurrent — route each note into one of:
        incident   : a specific personal frustration/event  -> reflection
        analysis   : diagnostic text about the author's own patterns
                     (often AI-written) or tailored advice     -> reflection
        framework  : a reusable, generalized method/SOP/model  -> framework
        scrap      : todo/stub/bookmark, no reflective signal   -> DROP
     The result is written onto chunk.entry_type ('reflection' | 'framework');
     scrap chunks are dropped by the caller.

  2. refine_apple_concurrent — produce a RefinedResult per chunk using a prompt
     tailored to entry_type:
        reflection -> dual voice: a trauma-informed `refined_insight` PLUS a
                      parallel `strategic_analysis` (Machiavellian lens) for
                      workplace/professional entries; extracts `resolution`
                      ONLY when the note actually contains advice/a fix.
        framework  -> `refined_insight` describes what the playbook is + when to
                      use it; `resolution` holds the core steps + concept.

Reuses RefinedResult and the shared PATTERN_DICTIONARY / DOMAIN_OPTIONS.
"""

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from openai import OpenAI

from .refiner import RefinedResult, PATTERN_DICTIONARY, DOMAIN_OPTIONS, _parse_llm_response

logger = logging.getLogger(__name__)


# ─── Stage 1: Classifier ────────────────────────────────────────────────────

CLASSIFY_PROMPT = """You are triaging a personal Apple Note. Classify it into ONE type.

Types:
- "incident": a specific first-person event/frustration the author experienced
  (e.g. "my manager interrupted me in a meeting and I cried on the way home").
- "analysis": an analytical/diagnostic text ABOUT the author's own psychology,
  patterns, or limitations — often written by an AI assistant analyzing them,
  or tailored advice for their specific situation.
- "framework": a reusable, GENERALIZED method / SOP / playbook / mental model
  that is NOT tied to one specific incident (e.g. a "Low-Consumption
  Communication Model", a "Work Task Handling Framework", steps for a technique).
- "scrap": a to-do list, a one-line stub, a bookmark/"to be researched", or
  anything too short or meaningless to carry reflective signal.

# Note title
{title}

# Note body (truncated)
{body}

Return ONLY strict JSON: {{"type": "incident|analysis|framework|scrap"}}"""


def _classify_one(chunk, client: OpenAI, model_id: str) -> str:
    """Return one of incident|analysis|framework|scrap for a chunk."""
    try:
        resp = client.chat.completions.create(
            model=model_id,
            messages=[{
                "role": "user",
                "content": CLASSIFY_PROMPT.format(
                    title=chunk.title or "(untitled)",
                    body=chunk.body_text[:4000],
                ),
            }],
            temperature=0.0,
            max_tokens=50,
            response_format={"type": "json_object"},
        )
        parsed = _parse_llm_response(resp.choices[0].message.content)
        t = str(parsed.get("type", "")).strip().lower()
        return t if t in {"incident", "analysis", "framework", "scrap"} else "incident"
    except Exception as e:
        logger.error(f"Classify failed for '{chunk.title}': {e}; defaulting to incident.")
        return "incident"


def classify_concurrent(
    chunks: list,
    api_key: Optional[str] = None,
    model_id: str = "gpt-4o-mini",
    base_url: str = "https://api.openai.com/v1",
    max_workers: int = 8,
) -> tuple[list, dict]:
    """
    Classify chunks, set chunk.entry_type, drop scraps.

    Returns (kept_chunks, stats_dict). incident/analysis -> entry_type
    'reflection'; framework -> 'framework'; scrap -> dropped.
    """
    client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"), base_url=base_url)

    types: list[Optional[str]] = [None] * len(chunks)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_classify_one, c, client, model_id): i
                   for i, c in enumerate(chunks)}
        for f in as_completed(futures):
            types[futures[f]] = f.result()

    kept = []
    stats = {"incident": 0, "analysis": 0, "framework": 0, "scrap": 0}
    for chunk, t in zip(chunks, types):
        stats[t] = stats.get(t, 0) + 1
        if t == "scrap":
            continue
        chunk.entry_type = "framework" if t == "framework" else "reflection"
        kept.append(chunk)

    # Reindex kept chunks for a clean 0..N-1 chunk_index.
    for i, c in enumerate(kept):
        c.chunk_index = i

    logger.info(
        f"Classification: {stats} → kept {len(kept)} "
        f"({stats['scrap']} scraps dropped)"
    )
    return kept, stats


# ─── Stage 2: Refiner (dual voice + resolution) ─────────────────────────────

REFINE_REFLECTION_PROMPT = """# Role
You are a dual-lens self-awareness analyst working from a real person's private
Apple Note (a frustration, or an analysis of their own limitations).

You produce TWO complementary readings of the SAME material:
  A. A **trauma-informed, compassionate** insight (de-shaming, adaptive-survival
     framing).
  B. A **strategic / political** read (blindspots, power dynamics, leverage,
     "manage-up" moves) — ONLY when the content is workplace/professional.

# Output Format (strict JSON)
{{
  "refined_insight": "<Lens A. High-signal, compassionate: 1) core pain point, 2) the subconscious/trauma logic at play, 3) how the ideal future self reframes it. Same language as the input. This is embedded as a vector — semantically rich, no filler.>",

  "strategic_analysis": "<Lens B. A blunt strategic read: the flawed instinct, the political/organizational blindspot, and the leverage move that a shrewd operator would make. Same language as input. If the note is NOT workplace/professional (e.g. family, intimate relationship, health), return an empty string "".>",

  "pattern_type": "<ONE label from the dictionary below, or a new concise label in the same style if none fits.>",

  "trigger_event": "<Objective trigger, stripped of emotion. Factual only. 'N/A' if none.>",

  "domain": "<One of: {domain_options}>",

  "resolution": <If — and only if — the note ALREADY contains a fix / advice / recommendation (many AI-analysis notes do), return {{"recommendation": "<the concrete action/fix stated in the note>", "concept": "<the underlying model/principle, e.g. 'Information Asymmetry', 'Grey Rock Method'>"}}. If the note contains NO resolution, return null. Do NOT invent a resolution that isn't in the text.>
}}

# Pattern Dictionary (pick best match or propose new)
{pattern_dict}

# Rules
1. Write in the SAME LANGUAGE as the input.
2. refined_insight: 2-5 dense sentences. pattern_type: short label (2-8 chars).
3. Never fabricate a resolution. Null is correct when there is no advice/fix.
4. strategic_analysis is empty "" for non-professional domains.
5. Return ONLY valid JSON. No markdown fences.

# Raw Note
{raw_input}
"""

REFINE_FRAMEWORK_PROMPT = """# Role
You are cataloguing a reusable personal PLAYBOOK / method / mental model from an
Apple Note. This is NOT a specific incident — it is a generalized strategy the
author saved to reuse.

# Output Format (strict JSON)
{{
  "refined_insight": "<Concise description of WHAT this framework/method is and WHEN to apply it. Same language as input. Semantically rich (embedded as a vector).>",

  "domain": "<One of: {domain_options}>",

  "resolution": {{"recommendation": "<the core steps / how to apply it, summarized>", "concept": "<the model's name or governing principle, e.g. 'Low-Consumption Model', 'Treating Interactions as APIs'>"}}
}}

# Rules
1. Write in the SAME LANGUAGE as the input.
2. This is a framework, not an incident: there is no trigger and no pattern_type.
3. Return ONLY valid JSON. No markdown fences.

# Raw Note
{raw_input}
"""


def _refine_one(chunk, client: OpenAI, model_id: str, temperature: float, max_tokens: int) -> RefinedResult:
    is_framework = getattr(chunk, "entry_type", "reflection") == "framework"

    if is_framework:
        prompt = REFINE_FRAMEWORK_PROMPT.format(
            domain_options=" / ".join(DOMAIN_OPTIONS),
            raw_input=chunk.raw_text[:30000],
        )
    else:
        prompt = REFINE_REFLECTION_PROMPT.format(
            pattern_dict="\n".join(f"- {p}" for p in PATTERN_DICTIONARY),
            domain_options=" / ".join(DOMAIN_OPTIONS),
            raw_input=chunk.raw_text[:30000],
        )

    try:
        resp = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        parsed = _parse_llm_response(resp.choices[0].message.content)

        resolution = parsed.get("resolution")
        if not isinstance(resolution, dict):
            resolution = None

        if is_framework:
            return RefinedResult(
                chunk_index=chunk.chunk_index,
                raw_input=chunk.raw_text,
                refined_insight=parsed.get("refined_insight", ""),
                pattern_type="框架",
                trigger_event="N/A",
                domain=parsed.get("domain", "其他"),
                prompt_text=chunk.prompts_summary,
                session_topic=chunk.session_topic,
                timestamp=chunk.timestamp.isoformat(),
                entry_type="framework",
                resolution=resolution,
                strategic_analysis="",
            )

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
            entry_type="reflection",
            resolution=resolution,
            strategic_analysis=parsed.get("strategic_analysis", "") or "",
        )

    except Exception as e:
        logger.error(f"Apple refine failed for chunk {chunk.chunk_index}: {e}")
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
            entry_type=getattr(chunk, "entry_type", "reflection"),
        )


def refine_apple_concurrent(
    chunks: list,
    model_id: str = "gpt-4o",
    api_key: Optional[str] = None,
    base_url: str = "https://api.openai.com/v1",
    temperature: float = 0.3,
    max_tokens: int = 2500,
    max_workers: int = 8,
) -> list[RefinedResult]:
    """Refine Apple Notes chunks (dual voice + resolution) concurrently."""
    client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"), base_url=base_url)

    total = len(chunks)
    results: list[Optional[RefinedResult]] = [None] * total
    completed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_refine_one, c, client, model_id, temperature, max_tokens): i
            for i, c in enumerate(chunks)
        }
        for future in as_completed(futures):
            i = futures[future]
            results[i] = future.result()
            completed += 1
            if completed % 20 == 0 or completed == total:
                logger.info(f"Apple refine progress: {completed}/{total}")

    return [r for r in results if r is not None]
