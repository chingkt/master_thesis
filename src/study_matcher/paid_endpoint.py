"""Paid model gateway, separate from the chair-hosted Gemma endpoint.

Legacy 'openai' provider/model names describe the model vendor. They do not
select a direct OpenAI transport. No fallback to the retired key is allowed.
"""
import os

OPENROUTER_BASE_URL = 'https://openrouter.ai/api/v1'
OPENROUTER_KEY_ENV = 'OPENROUTER_API_KEY'


def openrouter_key() -> str:
    key = os.environ.get(OPENROUTER_KEY_ENV, '').strip()
    if not key:
        raise ValueError('OPENROUTER_API_KEY is required; direct OpenAI fallback is disabled')
    return key


def openrouter_model(model: str) -> str:
    """Namespace an OpenAI vendor model once, without changing cache identity."""
    return model if model.startswith('openai/') else 'openai/' + model
