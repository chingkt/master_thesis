from dataclasses import replace
from types import SimpleNamespace

import pytest

from study_matcher.optimizer_roles import BudgetedOpenAILM, RoleSettings
from study_matcher.optimizer_budget import BudgetLedger, BudgetStop
from study_matcher.paid_endpoint import openrouter_key, openrouter_model


def test_retired_key_cannot_be_a_fallback(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'retired')
    monkeypatch.delenv('OPENROUTER_API_KEY', raising=False)
    with pytest.raises(ValueError, match='fallback is disabled'):
        openrouter_key()


def test_vendor_namespace_is_idempotent():
    assert openrouter_model('text-embedding-3-small') == 'openai/text-embedding-3-small'
    assert openrouter_model('openai/gpt-6-luna') == 'openai/gpt-6-luna'


def test_embeddings_route_only_transport_and_preserve_cache_config(monkeypatch):
    from study_matcher.vector_store import create_embedding_client
    from langchain_openai import OpenAIEmbeddings
    import langchain_openai
    calls = []
    monkeypatch.setenv('OPENROUTER_API_KEY', 'gateway-test')
    monkeypatch.setattr(langchain_openai, 'OpenAIEmbeddings', lambda **kw: calls.append(kw) or kw)
    cfg = SimpleNamespace(embedding=SimpleNamespace(provider='openai', model='text-embedding-3-small', dimensions=1536))
    create_embedding_client(cfg)
    assert calls[0]['model'] == 'openai/text-embedding-3-small'
    assert calls[0]['base_url'] == 'https://openrouter.ai/api/v1'
    assert calls[0]['api_key'] == 'gateway-test'
    assert calls[0]['check_embedding_ctx_length'] is False
    assert (cfg.embedding.provider, cfg.embedding.model, cfg.embedding.dimensions) == ('openai', 'text-embedding-3-small', 1536)


def test_gateway_reported_cost_is_used_and_reservation_breach_halts(tmp_path):
    ledger = BudgetLedger(tmp_path/'ledger.sqlite3', experiment_id='router', total_usd=.1, alert_usd=.1, arm_caps={'C':.1})
    raw = {'input_tokens':100, 'output_tokens':10, 'cost':.05}
    response = SimpleNamespace(usage=SimpleNamespace(model_dump=lambda:raw), status='completed', output_text='ok')
    lm = BudgetedOpenAILM(RoleSettings('openai','gpt-6-luna'), ledger=ledger, arm='C', role='reflection',
        client=SimpleNamespace(responses=SimpleNamespace(create=lambda **kw:response)))
    with pytest.raises(BudgetStop):
        lm('tiny')  # Reported price unexpectedly exceeds conservative reservation.
    assert ledger.snapshot()['accounted_usd'] == .05
    assert 'halted' in ledger.snapshot()['flags']


def test_live_gateway_nullable_cache_write_usage_and_auto_tier(tmp_path):
    ledger=BudgetLedger(tmp_path/'ledger.sqlite3',experiment_id='router-usage',total_usd=.05,alert_usd=.04,arm_caps={'C':.05})
    raw={'input_tokens':63,'output_tokens':156,'cost':.0000843,
        'input_tokens_details':{'cache_write_tokens':None,'cached_tokens':0},
        'output_tokens_details':{'reasoning_tokens':98}}
    response=SimpleNamespace(usage=SimpleNamespace(model_dump=lambda:raw),status='completed',output_text='ok',service_tier='auto')
    lm=BudgetedOpenAILM(RoleSettings('openai','gpt-6-luna'),ledger=ledger,arm='C',role='reflection',
        client=SimpleNamespace(responses=SimpleNamespace(create=lambda **kw:response)))
    assert lm('tiny')=='ok'
    assert ledger.snapshot()['accounted_usd']==.0000843
    assert not ledger.snapshot()['flags']
    assert lm.total_reasoning_tokens==98


def test_reflection_and_analyst_factories_route_legacy_vendor_names(monkeypatch):
    from study_matcher.comparison_analyst_model import create_reflection_lm, create_analyst_lm
    import gepa.lm
    calls=[]
    monkeypatch.setenv('OPENROUTER_API_KEY','gateway-test')
    monkeypatch.setattr(gepa.lm, 'LM', lambda model,**kw:calls.append((model,kw)))
    settings=SimpleNamespace(reflection_model='openai/gpt-6-luna',reflection_reasoning_effort='high',reflection_max_output_tokens=1024,
        analyst_reasoning_effort='high',analyst_max_output_tokens=1024)
    cfg=SimpleNamespace(agent=SimpleNamespace(provider='openai',model='gpt-6-luna'),prompt_optimization=settings)
    create_reflection_lm(cfg)
    create_analyst_lm(cfg)
    assert len(calls)==2
    assert all(m=='openrouter/openai/gpt-6-luna' and k['api_key']=='gateway-test' and k['api_base']=='https://openrouter.ai/api/v1' for m,k in calls)


def test_legacy_gemma_lm_route_is_unchanged(monkeypatch):
    from study_matcher.comparison_analyst_model import create_reflection_lm
    import gepa.lm
    calls=[]
    monkeypatch.setenv('GEMMA_TEST_KEY','gemma-test')
    monkeypatch.setattr(gepa.lm, 'LM', lambda model,**kw:calls.append((model,kw)))
    cfg=SimpleNamespace(agent=SimpleNamespace(provider='openai_compatible',model='google/gemma',
        api_key_env='GEMMA_TEST_KEY',base_url='http://gemma.test/v1'),prompt_optimization=SimpleNamespace(
            reflection_model='openai/google/gemma',reflection_reasoning_effort=None))
    create_reflection_lm(cfg)
    assert calls==[('openai/google/gemma',{'api_base':'http://gemma.test/v1','api_key':'gemma-test'})]
