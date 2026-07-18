import os
import sys
from pathlib import Path
from typing import List

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from openai import OpenAI
from config_v2.settings import settings

def get_embedding_client() -> OpenAI:
    """Get OpenAI client configured for embeddings."""
    # We use the model config helper to get the API key
    # Even though we hardcode the model name, we still need the API key
    config = settings.get_model_config("embed")
    return OpenAI(api_key=config["api_key"], base_url=config.get("base_url", "https://api.openai.com/v1"))

def get_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Get embeddings for a list of texts using the globally defined model.
    This ensures consistency with the reflection_sessions table.
    """
    if not texts:
        return []
        
    client = get_embedding_client()
    
    # Use the model defined in settings to ensure consistency with reflection_sessions
    model = settings.subtext_embedding_model
    
    response = client.embeddings.create(
        input=texts,
        model=model
    )
    
    # Return embeddings in the same order as the input texts
    return [data.embedding for data in response.data]

def get_embedding(text: str) -> List[float]:
    """Get embedding for a single text."""
    return get_embeddings([text])[0]

def verify_embedding_dimension(embedding: List[float]) -> bool:
    """Verify that the embedding dimension matches the required dimension."""
    return len(embedding) == settings.subtext_embedding_dim
