"""
Vectorizer for refined reflection insights.

CRITICAL DESIGN RULE:
  Only embed refined_insight (optionally concatenated with trigger_event).
  NEVER embed raw_input — emotionally-charged vocabulary causes cross-event
  false clustering in the vector space (e.g., searching for a workplace issue
  surfaces unrelated family trauma entries sharing words like "崩溃", "太烦了").
"""

import logging
import os
from typing import Optional

from openai import OpenAI

from .refiner import RefinedResult

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536
MAX_BATCH_SIZE = 100


def _build_embedding_text(result: RefinedResult) -> str:
    """
    Construct the text to embed.
    Combines refined_insight + trigger_event for richer semantic signal,
    while keeping emotional noise from raw_input out of the vector space.
    """
    parts = [result.refined_insight]
    if result.trigger_event and result.trigger_event != "N/A":
        parts.append(result.trigger_event)
    return " | ".join(parts)


def vectorize(
    results: list[RefinedResult],
    api_key: Optional[str] = None,
    model: str = EMBEDDING_MODEL,
) -> list[tuple[RefinedResult, list[float]]]:
    """
    Generate embeddings for refined results.

    Returns list of (RefinedResult, embedding_vector) tuples.
    Skips results with empty text; assigns zero-vectors to them.
    Processes in batches of MAX_BATCH_SIZE.
    """
    client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

    zero_vec = [0.0] * EMBEDDING_DIM
    texts = [_build_embedding_text(r) for r in results]

    # Separate non-empty from empty
    valid_indices = [i for i, t in enumerate(texts) if t.strip()]
    empty_indices = [i for i, t in enumerate(texts) if not t.strip()]

    if empty_indices:
        logger.warning(
            f"Skipping {len(empty_indices)} results with empty embedding text "
            f"(indices: {empty_indices[:10]}{'...' if len(empty_indices) > 10 else ''})"
        )

    all_embeddings: list[list[float]] = [zero_vec[:] for _ in results]

    valid_texts = [texts[i] for i in valid_indices]

    for batch_start in range(0, len(valid_texts), MAX_BATCH_SIZE):
        batch_end = min(batch_start + MAX_BATCH_SIZE, len(valid_texts))
        batch_texts = valid_texts[batch_start:batch_end]

        logger.info(f"Embedding batch {batch_start//MAX_BATCH_SIZE + 1}: "
                     f"items {batch_start+1}-{batch_end}/{len(valid_texts)}")

        response = client.embeddings.create(
            model=model,
            input=batch_texts,
        )

        for i, emb_data in enumerate(response.data):
            original_idx = valid_indices[batch_start + i]
            all_embeddings[original_idx] = emb_data.embedding

    paired = list(zip(results, all_embeddings))
    logger.info(f"Generated {len(paired)} embeddings "
                f"({len(valid_indices)} real + {len(empty_indices)} zero-vec, "
                f"{model}, {EMBEDDING_DIM}d)")
    return paired
