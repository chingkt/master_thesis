from dataclasses import replace
from types import SimpleNamespace

from study_matcher.config import load_config
from study_matcher.comparison_analyst_model import CompatibleAnalystLM, create_analyst_lm


def test_analyst_high_is_sent_and_reasoning_usage_is_not_double_counted():
    config=load_config('matcher.alessandro-hard-gepa.toml')
    requests=[]
    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(usage=SimpleNamespace(model_dump=lambda:{'prompt_tokens':100,'completion_tokens':80,
            'completion_tokens_details':{'reasoning_tokens':60}, 'prompt_tokens_details':{'cached_tokens':25}}),
            choices=[SimpleNamespace(finish_reason='stop',message=SimpleNamespace(content='{"action":"finish"}'))])
    lm=CompatibleAnalystLM(config,client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    assert lm('test')=='{"action":"finish"}'
    assert requests[0]['reasoning_effort']=='high'
    assert requests[0]['max_tokens']==16384
    assert lm.total_tokens_out==80 and lm.total_reasoning_tokens==60
    assert lm.reasoning_usage_calls==1
    assert lm.total_cached_input_tokens==25 and lm.cached_usage_calls==1
    assert config.agent.reasoning_effort=='none'


def test_analyst_default_can_reuse_writer_but_explicit_effort_is_separate():
    config=load_config('matcher.alessandro-hard-gepa.toml')
    config=replace(config,prompt_optimization=replace(config.prompt_optimization,analyst_reasoning_effort=None))
    fallback=lambda _: 'fake writer'
    assert create_analyst_lm(config,fallback=fallback) is fallback


def test_reflection_high_uses_direct_transport_with_independent_settings(monkeypatch):
    import study_matcher.comparison_analyst_model as module
    config = load_config('matcher.alessandro-hard-gepa.toml')
    config = replace(config, prompt_optimization=replace(config.prompt_optimization,
        analyst_reasoning_effort='low', analyst_max_output_tokens=2048))
    captured = []
    monkeypatch.setattr(module, 'CompatibleAnalystLM', lambda cfg: captured.append(cfg) or 'writer')
    assert module.create_reflection_lm(config) == 'writer'
    assert captured[0].prompt_optimization.analyst_reasoning_effort == 'high'
    assert captured[0].prompt_optimization.analyst_max_output_tokens == 16384
    assert config.prompt_optimization.analyst_reasoning_effort == 'low'
    assert config.agent.reasoning_effort == 'none'
