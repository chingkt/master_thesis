"""Analyst-specific thinking configuration and compatible-server usage tracking."""
from __future__ import annotations

import os
import time

from .config import MatcherConfig


class CompatibleAnalystLM:
    """Use the SDK directly so reasoning_effort cannot be dropped by LiteLLM.

    This transport is for the configured OpenAI-compatible Gemma endpoint only.
    Exposes GEPA-style usage properties plus per-call reasoning-token metadata.
    """
    def __init__(self, config: MatcherConfig, *, client=None, timeout_seconds=180):
        settings = config.prompt_optimization
        self.model = config.agent.model
        self.effort = settings.analyst_reasoning_effort
        self.max_tokens = settings.analyst_max_output_tokens
        self.total_tokens_in = self.total_tokens_out = 0
        self.total_reasoning_tokens = 0
        self.total_cached_input_tokens = 0
        self.cached_usage_calls = 0
        self.reasoning_usage_calls = 0
        self.total_cost = 0.0  # Configured local Gemma; not a paid-provider price calculation.
        self.call_usage = []
        self.provenance = {
            'provider': 'openai_compatible', 'model': self.model,
            'base_url': config.agent.base_url, 'reasoning_effort': self.effort,
            'max_output_tokens': self.max_tokens, 'transport': 'chat_completions',
            'timeout_seconds': timeout_seconds, 'sdk_retries': 0,
        }
        if client is None:
            from openai import OpenAI
            key = os.environ.get(config.agent.api_key_env, '').strip()
            if not key:
                raise ValueError(f'{config.agent.api_key_env} is required')
            client = OpenAI(base_url=config.agent.base_url, api_key=key, timeout=timeout_seconds, max_retries=0)
        self.client = client

    def __call__(self, prompt):
        if isinstance(prompt, str):
            messages = [{'role': 'user', 'content': prompt}]
        elif isinstance(prompt, list) and prompt and all(
            isinstance(message, dict) and message.get('role') in {'system', 'user', 'assistant', 'developer'}
            and isinstance(message.get('content'), str) for message in prompt
        ):
            messages = [dict(message) for message in prompt]
        else:
            raise ValueError('Expected a text prompt or a nonempty list of text chat messages')
        kwargs = {'model': self.model, 'messages': messages, 'max_tokens': self.max_tokens}
        if self.effort is not None:
            kwargs['reasoning_effort'] = self.effort
        started = time.monotonic()
        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            self.call_usage.append({'reasoning_effort': self.effort,
                'latency_seconds': time.monotonic()-started, 'finish_reason': None,
                'usage': None, 'error_type': type(exc).__name__,
                'http_status': getattr(exc, 'status_code', None)})
            raise
        usage = response.usage.model_dump() if response.usage else {}
        reasoning = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
        cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
        if cached is not None:
            self.total_cached_input_tokens += cached
            self.cached_usage_calls += 1
        self.total_tokens_in += usage.get('prompt_tokens') or 0
        self.total_tokens_out += usage.get('completion_tokens') or 0
        if reasoning is not None:
            self.total_reasoning_tokens += reasoning
            self.reasoning_usage_calls += 1
        choice = response.choices[0]
        self.call_usage.append({'reasoning_effort':self.effort, 'latency_seconds':time.monotonic()-started,
                               'finish_reason':choice.finish_reason, 'usage':usage})
        if choice.finish_reason == 'length':
            raise ValueError('Analyst completion exhausted output allowance; reasoning and final answer share max_tokens')
        content = choice.message.content
        if not isinstance(content, str) or not content.strip():
            raise ValueError('Analyst returned no final answer')
        return content


def create_analyst_lm(config, *, fallback=None):
    settings = config.prompt_optimization
    if settings.analyst_reasoning_effort is None and fallback is not None:
        return fallback
    if (config.agent.provider == 'openai_compatible' and
        settings.reflection_model == f'openai/{config.agent.model}'):
        return CompatibleAnalystLM(config)
    from gepa.lm import LM
    kwargs = {'max_tokens':settings.analyst_max_output_tokens}
    if settings.analyst_reasoning_effort is not None:
        kwargs['reasoning_effort'] = settings.analyst_reasoning_effort
    model = settings.reflection_model
    if model.startswith('openai/') and not kwargs.get('api_base'):
        from .paid_endpoint import OPENROUTER_BASE_URL, openrouter_key
        model = 'openrouter/' + model
        kwargs.update(api_key=openrouter_key(), api_base=OPENROUTER_BASE_URL)
    return LM(model, **kwargs)


def create_reflection_lm(config):
    """Explicit writer thinking, with direct compatible transport and usage receipts."""
    from dataclasses import replace
    from .prompt_optimization import _reflection_lm_kwargs
    settings = config.prompt_optimization
    if (settings.reflection_reasoning_effort is not None and
        config.agent.provider == 'openai_compatible' and
        settings.reflection_model == f'openai/{config.agent.model}'):
        writer_config = replace(config, prompt_optimization=replace(settings,
            analyst_reasoning_effort=settings.reflection_reasoning_effort,
            analyst_max_output_tokens=settings.reflection_max_output_tokens))
        return CompatibleAnalystLM(writer_config)
    from gepa.lm import LM
    kwargs = _reflection_lm_kwargs(config)
    if settings.reflection_reasoning_effort is not None:
        kwargs.update(reasoning_effort=settings.reflection_reasoning_effort,
                      max_tokens=settings.reflection_max_output_tokens)
    model = settings.reflection_model
    if model.startswith('openai/') and not kwargs.get('api_base'):
        from .paid_endpoint import OPENROUTER_BASE_URL, openrouter_key
        model = 'openrouter/' + model
        kwargs.update(api_key=openrouter_key(), api_base=OPENROUTER_BASE_URL)
    return LM(model, **kwargs)
