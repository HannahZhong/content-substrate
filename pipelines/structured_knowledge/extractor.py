"""
LLM Reverse Extraction: Generate Review Cards from Context Nodes.

Calls the LLM with each Context_Node's content and tag_path to produce
structured review cards with prerequisite keywords and knowledge gap
predictions for the downstream spaced-repetition system.
"""

import json
import re
import time
import uuid
from typing import List, Optional
from dataclasses import dataclass
from openai import OpenAI

NAMESPACE_CARDS = uuid.UUID("a3b2c1d0-e4f5-6789-abcd-ef0123456789")

EXTRACTION_SYSTEM_PROMPT = """\
You are an expert Technical Content Engineer and Educational Architect. \
Your task is to process a section of a technical book or documentation \
(the "Context Node") and extract highly effective, atomic spaced-repetition \
flashcards.

### OBJECTIVE
Generate assessment cards that test understanding, not rote memorization. \
The cards must focus on architecture, workflows, "why" questions, and \
troubleshooting scenarios.

### CRITICAL RULES
1. ATOMICITY: Each card must test ONE specific concept. Do not cram \
multiple questions into one card.
2. CONCISENESS: The `answer` must be brief and direct. DO NOT copy \
large chunks of the source text. The system already stores the full text \
elsewhere.
3. PREREQUISITES: For each card, identify 1-3 critical underlying \
concepts the user must know to even understand the question.
4. DIAGNOSIS: Predict common misconceptions or knowledge gaps related \
to this specific card.

### OUTPUT FORMAT
You must respond ONLY with a valid JSON array of objects. Do not include \
markdown formatting like ```json or any conversational text. Use the \
following schema strictly:

[
  {
    "card_title": "A short, descriptive title (max 5 words)",
    "question": "The specific scenario or assessment question.",
    "answer": "The concise, direct answer.",
    "prerequisite_keywords": ["Keyword 1", "Keyword 2"],
    "knowledge_gaps": [
      "If the user says [Common Mistake], they lack understanding of [Concept]."
    ]
  }
]\
"""


@dataclass
class ReviewCard:
    """A review card extracted from a Context Node."""
    card_id: str
    parent_node_id: str
    card_title: str
    question: str
    answer: str
    prerequisite_keywords: List[str]
    knowledge_gaps: List[str]
    tag_path: List[str]
    source_file: str
    card_number: int
    embedding: Optional[List[float]] = None


def generate_review_card_id(parent_node_id: str, card_title: str, card_number: int) -> str:
    """Deterministic UUID v5 for a review card."""
    identity = f"sk:{parent_node_id}:{card_title}:{card_number}"
    return str(uuid.uuid5(NAMESPACE_CARDS, identity))


def extract_cards_from_node(
    client: OpenAI,
    model_id: str,
    node_content: str,
    node_id: str,
    tag_path: List[str],
    source_file: str,
    card_number_offset: int = 0,
    temperature: float = 0.3,
    max_tokens: int = 4000,
    max_retries: int = 2,
) -> tuple:
    """
    Call LLM to extract review cards from a single context node.

    Args:
        client: Configured OpenAI-compatible client.
        model_id: Model identifier (e.g., "gpt-4o-mini").
        node_content: Text content of the context node.
        node_id: UUID of the parent context node.
        tag_path: Hierarchical tag path of the node.
        source_file: Source filename.
        card_number_offset: Starting card number (for global numbering).
        temperature: Sampling temperature.
        max_tokens: Max output tokens.
        max_retries: Number of retry attempts on failure.

    Returns:
        Tuple of (list[ReviewCard], usage_dict).
    """
    tag_path_str = " > ".join(tag_path)

    user_message = (
        f"### INPUT DATA\n"
        f"Document Section:\n{node_content[:8000]}\n\n"
        f"Document Tag Path:\n{tag_path_str}"
    )

    cards: List[ReviewCard] = []
    usage = {"input_tokens": 0, "output_tokens": 0}

    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )

            raw = response.choices[0].message.content.strip()
            raw = re.sub(r'^```(?:json)?\s*', '', raw)
            raw = re.sub(r'\s*```$', '', raw)

            if response.usage:
                usage["input_tokens"] += response.usage.prompt_tokens
                usage["output_tokens"] += response.usage.completion_tokens

            card_dicts = json.loads(raw)

            if not isinstance(card_dicts, list):
                card_dicts = [card_dicts]

            for i, cd in enumerate(card_dicts):
                card_num = card_number_offset + i + 1
                card_id = generate_review_card_id(
                    node_id, cd.get("card_title", ""), card_num
                )

                cards.append(ReviewCard(
                    card_id=card_id,
                    parent_node_id=node_id,
                    card_title=cd.get("card_title", "Untitled"),
                    question=cd.get("question", ""),
                    answer=cd.get("answer", ""),
                    prerequisite_keywords=cd.get("prerequisite_keywords", []),
                    knowledge_gaps=cd.get("knowledge_gaps", []),
                    tag_path=tag_path,
                    source_file=source_file,
                    card_number=card_num,
                ))

            break  # success

        except json.JSONDecodeError as e:
            if attempt < max_retries:
                print(f"    JSON parse error (attempt {attempt + 1}), retrying...")
                time.sleep(1)
            else:
                print(f"    Failed to parse LLM output after {max_retries + 1} "
                      f"attempts: {e}")
        except Exception as e:
            if attempt < max_retries:
                print(f"    LLM call error (attempt {attempt + 1}): {e}, retrying...")
                time.sleep(2)
            else:
                print(f"    LLM extraction failed after {max_retries + 1} "
                      f"attempts: {e}")

    return cards, usage
