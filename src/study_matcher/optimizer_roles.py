"""Independent optimizer-role configuration and budgeted OpenAI Responses transport."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import os
import time

from .comparison_analyst_model import CompatibleAnalystLM
from .io import canonical_json, sha256_text
from .optimizer_budget import BudgetLedger, BudgetStop, model_cost, PAID_PRICES
from .optimizer_budget import money
from .paid_endpoint import OPENROUTER_BASE_URL, OPENROUTER_KEY_ENV, openrouter_key, openrouter_model


@dataclass(frozen=True)
class RoleSettings:
    provider: str
    model: str
    reasoning_effort: str = 'high'
    max_output_tokens: int = 16384
    timeout_seconds: int = 300
    api_key_env: str = OPENROUTER_KEY_ENV

    def __post_init__(self):
        if self.provider not in {'gemma', 'openai'} or self.reasoning_effort not in {'low', 'medium', 'high'}:
            raise ValueError('Unsupported optimizer provider or effort')
        if not self.model or not 16 <= self.max_output_tokens <= 32768 or not 1 <= self.timeout_seconds <= 600:
            raise ValueError('Invalid model, output bound or timeout')
        if self.provider == 'openai' and self.model not in PAID_PRICES:
            raise ValueError('No approved pricing policy for this paid model')


class BudgetedOpenAILM:
    """Budgeted OpenRouter Responses calls; no retries, hosted tools or model fallback."""
    def __init__(self, settings: RoleSettings, *, ledger: BudgetLedger, arm: str, role: str, client=None):
        if settings.provider != 'openai' or arm not in ledger.settings['arms'] or role not in {'analyst', 'reflection'}:
            raise ValueError('Invalid paid optimizer role')
        self.settings, self.ledger, self.arm, self.role = settings, ledger, arm, role
        self.total_tokens_in = self.total_tokens_out = self.total_reasoning_tokens = 0
        self.total_cached_input_tokens = self.cached_usage_calls = 0
        self.total_cost = 0.0
        self.call_usage = []
        if client is None:
            from openai import OpenAI
            # Ignore legacy serialized OPENAI_API_KEY slots, never the gateway key.
            key = openrouter_key()
            client = OpenAI(api_key=key, base_url=OPENROUTER_BASE_URL,
                            timeout=settings.timeout_seconds, max_retries=0)
        self.client = client
        self.provenance = {'provider': 'openrouter', 'model_vendor': 'openai',
                           'base_url': OPENROUTER_BASE_URL, 'api_model': openrouter_model(settings.model),
                           'model': settings.model, 'role': role,
                           'reasoning_effort': settings.reasoning_effort, 'transport': 'responses',
                           'pricing_policy': 'reported_gateway_cost_or_conservative_token_rates_v1',
                           'max_output_tokens': settings.max_output_tokens, 'sdk_retries': 0,
                           'timeout_seconds': settings.timeout_seconds,
                           'budget_ledger': str(ledger.path), 'arm': arm}

    def __call__(self, prompt):
        if isinstance(prompt, str):
            messages = [{'role': 'user', 'content': prompt}]
        elif isinstance(prompt, list) and prompt and all(
            isinstance(m, dict) and m.get('role') in {'system', 'developer', 'user', 'assistant'}
            and isinstance(m.get('content'), str) for m in prompt
        ):
            messages = [{'role': m['role'], 'content': m['content']} for m in prompt]
        else:
            raise ValueError('Expected text or text chat messages')
        payload = canonical_json(messages)
        # Token bytes provide a deliberately loose bound, avoiding an unverified
        # GPT-6 tokenizer mapping. Add wrapper allowance; never silently truncate.
        input_bound = len(payload.encode('utf-8')) + 4096
        if input_bound + self.settings.max_output_tokens > 1_000_000:
            raise BudgetStop('Request exceeds the conservative admitted context bound; no paid call sent')
        reserve = model_cost(self.settings.model, input_bound, self.settings.max_output_tokens, cache_write_tokens=input_bound)
        try:
            identifier = self.ledger.reserve(self.arm, self.role, reserve,
                {**self.provenance, 'request_sha256': sha256_text(payload),
                 'created_at_utc': datetime.now(timezone.utc).isoformat(),
                 'input_token_upper_estimate': input_bound, 'reserved_nanodollars': reserve})
        except Exception as exc:
            raise BudgetStop('Budget ledger unavailable; no paid request sent') from exc
        started = time.monotonic()
        try:
            response = self.client.responses.create(
                model=openrouter_model(self.settings.model), input=messages,
                reasoning={'effort': self.settings.reasoning_effort},
                max_output_tokens=self.settings.max_output_tokens, store=False,
                extra_body={'provider': {'allow_fallbacks': False, 'require_parameters': True}},
            )
        except BaseException as exc:
            self.ledger.unknown(identifier, type(exc).__name__)
            self.call_usage.append({'usage': None, 'reservation_id': identifier,
                'request_id': getattr(exc, 'request_id', None),
                'error_type': type(exc).__name__, 'latency_seconds': time.monotonic() - started})
            raise BudgetStop('Paid request has an unknown charge; reservation retained and further calls halted') from exc
        raw = response.usage.model_dump() if response.usage is not None else {}
        try:
            inp, out = raw['input_tokens'], raw['output_tokens']
            detail = raw.get('input_tokens_details') or {}
            writes = detail.get('cache_write_tokens', 0) or 0
            charge = model_cost(self.settings.model, inp, out, cache_write_tokens=writes)
            # OpenRouter returns its actual gateway charge in usage.cost. Keep a
            # conservative token-rate estimate only for compatible legacy receipts.
            if raw.get('cost') is not None:
                charge = money(raw['cost'])
            reasoning = (raw.get('output_tokens_details') or {}).get('reasoning_tokens', 0) or 0
            cached = detail.get('cached_tokens', 0) or 0
            if type(reasoning) is not int or not 0 <= reasoning <= out or type(cached) is not int or not 0 <= cached <= inp:
                raise ValueError('Invalid usage details')
            if getattr(response, 'service_tier', 'default') not in {None, 'default', 'auto'}:
                raise ValueError('Unexpected paid service tier')
        except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError) as exc:
            self.ledger.unknown(identifier, 'missing or unpriced response usage')
            self.call_usage.append({'provider_usage': raw, 'response_id': getattr(response, 'id', None),
                'service_tier': getattr(response, 'service_tier', None),
                'error_type': type(exc).__name__, 'error_message': str(exc),
                'reservation_id': identifier, 'latency_seconds': time.monotonic() - started})
            raise BudgetStop('Cannot reconcile paid usage safely; reservation retained') from exc
        try:
            self.ledger.settle(identifier, charge, {**raw, 'response_id': getattr(response, 'id', None),
                                                  'request_id': getattr(response, '_request_id', None)})
        except Exception as exc:
            raise BudgetStop('Cannot persist paid settlement; reservation retained; stop before another call') from exc
        self.total_tokens_in += inp
        self.total_tokens_out += out
        self.total_reasoning_tokens += reasoning
        self.total_cached_input_tokens += cached
        self.cached_usage_calls += 1
        self.total_cost += charge / 1e9
        usage = {'prompt_tokens': inp, 'completion_tokens': out, 'total_tokens': inp + out,
                 'completion_tokens_details': {'reasoning_tokens': reasoning},
                 'prompt_tokens_details': {'cached_tokens': cached}}
        self.call_usage.append({'usage': usage, 'provider_usage': raw, 'reasoning_effort': self.settings.reasoning_effort,
            'latency_seconds': time.monotonic() - started, 'finish_reason': response.status,
            'reservation_id': identifier, 'accounted_cost_usd': charge / 1e9})
        if response.status != 'completed' or not isinstance(response.output_text, str) or not response.output_text.strip():
            raise ValueError('Paid response incomplete or empty; usage charged, never treated as a successful analysis')
        return response.output_text


def create_optimizer_role(config, settings: RoleSettings, *, role: str, arm: str, ledger: BudgetLedger, client=None):
    if role not in {'analyst', 'reflection'}:
        raise ValueError('Unknown optimizer role')
    if settings.provider == 'openai':
        return BudgetedOpenAILM(settings, ledger=ledger, arm=arm, role=role, client=client)
    if settings.model != config.agent.model or config.agent.provider != 'openai_compatible':
        raise ValueError('Gemma role must use the frozen configured task endpoint/model')
    # The compatible transport's settings slot is named analyst; each instance
    # still has its own role/model/effort/output/timeout configuration.
    updates = {'analyst_reasoning_effort': settings.reasoning_effort,
               'analyst_max_output_tokens': settings.max_output_tokens}
    cfg = replace(config, prompt_optimization=replace(config.prompt_optimization, **updates))
    result = CompatibleAnalystLM(cfg, client=client, timeout_seconds=settings.timeout_seconds)
    result.provenance = {'provider': 'gemma', 'model': settings.model, 'role': role,
                         'reasoning_effort': settings.reasoning_effort,
                         'max_output_tokens': settings.max_output_tokens, 'timeout_seconds': settings.timeout_seconds, 'arm': arm}
    return result
