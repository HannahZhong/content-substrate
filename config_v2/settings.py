"""
Application Settings — content-substrate

Pydantic Settings for configuration management with .env support.
A single, unified Model Registry across providers (OpenAI, OpenRouter, local
LM Studio). Every pipeline in this repo resolves its model + API key through
this one registry so that:

  * the embedding model is guaranteed identical across every table (the whole
    cross-table vector-join contract depends on this — see docs/system-design.md), and
  * routing a job to a cheaper/local model is a one-line change here, not a
    code change scattered across pipelines.

NOTE: This is the trimmed, showcase version of the registry. The production
project carried extra job types, prompt templates, and feed catalogs that are
specific to the downstream apps and are intentionally omitted here.
"""

from pydantic_settings import BaseSettings
from typing import Optional


# =============================================================================
# Model Registry
# =============================================================================
# Unified registry of all available models across providers. Each entry is
# self-contained: base_url, api_key_field, pricing, and limits. To add a model,
# add an entry here — no other code changes needed.
# =============================================================================
MODEL_REGISTRY: dict = {
    # --- OpenRouter (OpenAI SDK compatible) ---
    "qwen3-32b": {
        "name": "Qwen 3 (32B) via OpenRouter",
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_field": "openrouter_api_key",
        "model_id": "qwen/qwen3-32b",
        "max_tokens": 16384,
        "context_window": 32768,
        "temperature": 0.7,
        "input_cost_per_1m": 0.70,
        "output_cost_per_1m": 2.80,
    },
    # --- OpenAI ---
    "gpt-4o": {
        "name": "GPT-4o",
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "api_key_field": "openai_api_key",
        "model_id": "gpt-4o",
        "max_tokens": 16000,
        "context_window": 128000,
        "temperature": 0.3,
        "input_cost_per_1m": 5.00,
        "output_cost_per_1m": 15.00,
    },
    "gpt-4o-mini": {
        "name": "GPT-4o Mini",
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "api_key_field": "openai_api_key",
        "model_id": "gpt-4o-mini",
        "max_tokens": 16384,
        "context_window": 128000,
        "temperature": 0.3,
        "input_cost_per_1m": 0.15,
        "output_cost_per_1m": 0.60,
    },
    "text-embedding-3-small": {
        "name": "Text Embedding 3 Small",
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "api_key_field": "openai_api_key",
        "model_id": "text-embedding-3-small",
        "max_tokens": 8191,
        "context_window": 8191,
        "input_cost_per_1m": 0.02,
        "output_cost_per_1m": 0.0,
    },
    # --- Local LM Studio (no API key) ---
    "local-llama-3": {
        "name": "Llama 3 (8B) — local",
        "provider": "local",
        "base_url": "http://localhost:1234/v1",
        "api_key_field": None,
        "model_id": "llama-3-8b",
        "max_tokens": 8192,
        "context_window": 32768,
        "temperature": 0.7,
        "input_cost_per_1m": 0.0,
        "output_cost_per_1m": 0.0,
    },
}


# =============================================================================
# Job-to-Model Assignments
# =============================================================================
# Maps each job type to a model key from MODEL_REGISTRY. Change assignments here
# to route jobs to different models. Override via env vars, e.g.
# JOB_MODEL_SUMMARIZE=gpt-4o.
# =============================================================================
JOB_MODEL_ASSIGNMENTS: dict = {
    "summarize": "qwen3-32b",       # refine / segment / normalize passes
    "classify": "gpt-4o-mini",      # cheap content classification
    "extract_cards": "gpt-4o-mini", # structured Q&A extraction
    "embed": "text-embedding-3-small",  # vector embeddings (must be stable!)
}


class Settings(BaseSettings):
    """Application configuration settings."""

    # --- API Keys ---
    openai_api_key: Optional[str] = None
    openrouter_api_key: Optional[str] = None

    # --- Default model (fallback for jobs not in JOB_MODEL_ASSIGNMENTS) ---
    default_model: str = "qwen3-32b"

    # --- Database ---
    # Postgres + pgvector. The pipelines read DATABASE_URL directly.
    database_url: Optional[str] = None

    # --- Concurrency ---
    max_workers: int = 8

    # --- Logging ---
    log_level: str = "INFO"

    # =========================================================================
    # Global vector contract (THE most important constraint in this repo)
    # =========================================================================
    # Every table that participates in cross-table similarity search MUST be
    # embedded with this exact model + dimension, or cosine distance across
    # tables is meaningless noise. See docs/system-design.md §"The one
    # invariant".
    subtext_embedding_model: str = "text-embedding-3-small"
    subtext_embedding_dim: int = 1536

    def get_model_config(self, job: str) -> dict:
        """Return the fully resolved model config for a job type.

        Example:
            config = settings.get_model_config("summarize")
            client = OpenAI(api_key=config["api_key"], base_url=config["base_url"])
        """
        model_key = JOB_MODEL_ASSIGNMENTS.get(job, self.default_model)
        if model_key not in MODEL_REGISTRY:
            model_key = self.default_model

        config = dict(MODEL_REGISTRY[model_key])
        config["registry_key"] = model_key

        api_key_field = config.pop("api_key_field", None)
        if api_key_field:
            config["api_key"] = getattr(self, api_key_field, None)
        else:
            config["api_key"] = "lm-studio"  # placeholder for local models

        return config

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"


# Global settings instance
settings = Settings()


def calculate_cost(
    input_tokens: int,
    output_tokens: int,
    model_key: str = None,
    job: str = None,
) -> float:
    """Calculate API cost (USD) from token usage. 0.0 for local/unpriced models."""
    if model_key is None and job is not None:
        model_key = JOB_MODEL_ASSIGNMENTS.get(job, settings.default_model)
    if model_key is None:
        model_key = settings.default_model

    model = MODEL_REGISTRY.get(model_key, {})
    input_rate = model.get("input_cost_per_1m", 0.0)
    output_rate = model.get("output_cost_per_1m", 0.0)

    return (input_tokens * input_rate / 1_000_000) + (output_tokens * output_rate / 1_000_000)
