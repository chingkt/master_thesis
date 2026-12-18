from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from study_matcher.optimizer_budget import BudgetLedger, BudgetStop, money, sol_cost
from study_matcher.optimizer_roles import BudgetedOpenAILM, RoleSettings


def ledger(tmp_path, **kwargs):
    return BudgetLedger(tmp_path / 'budget.sqlite3', experiment_id='fixed', **kwargs)


def fake_client(create):
    return SimpleNamespace(responses=SimpleNamespace(create=create))


def response(*, input_tokens=100, output_tokens=20, status='completed'):
    data = {'input_tokens': input_tokens, 'output_tokens': output_tokens,
            'input_tokens_details': {'cached_tokens': 0, 'cache_write_tokens': 0},
            'output_tokens_details': {'reasoning_tokens': min(output_tokens, 10)}}
    return SimpleNamespace(usage=SimpleNamespace(model_dump=lambda: data), status=status,
                           output_text='{"action":"finish"}', service_tier='default')


def test_persistent_reservation_cannot_be_reset_or_overspent(tmp_path):
    first = ledger(tmp_path, total_usd=1, arm_caps={'B': 1}, alert_usd=1)
    identifier = first.reserve('B', 'analyst', money(.8), {})
    again = ledger(tmp_path, total_usd=1, arm_caps={'B': 1}, alert_usd=1)
    with pytest.raises(BudgetStop):
        again.reserve('B', 'reflection', money(.3), {})
    again.settle(identifier, money(.2), {'receipt': 'test'})
    assert first.snapshot()['accounted_usd'] == .2
    assert again.reserve('B', 'reflection', money(.7), {})
    with pytest.raises(ValueError, match='settings differ'):
        ledger(tmp_path, total_usd=2, arm_caps={'B': 2}, alert_usd=1)


def test_atomic_concurrent_admission_in_shared_file(tmp_path):
    ledger(tmp_path, total_usd=1, arm_caps={'B': 1}, alert_usd=1)
    def attempt(_):
        db = ledger(tmp_path, total_usd=1, arm_caps={'B': 1}, alert_usd=1)
        try:
            db.reserve('B', 'analyst', money(.3), {})
            return True
        except BudgetStop:
            return False
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(attempt, range(12))) == 3


def test_arm_and_global_limits_both_apply(tmp_path):
    db = ledger(tmp_path, total_usd=1, arm_caps={'B': .3, 'C': 1}, alert_usd=1)
    with pytest.raises(BudgetStop):
        db.reserve('B', 'analyst', money(.4), {})
    db.reserve('B', 'analyst', money(.2), {})
    db.reserve('C', 'reflection', money(.7), {})
    with pytest.raises(BudgetStop):
        db.reserve('C', 'reflection', money(.2), {})


def test_unknown_charge_retained_and_halts_after_restart(tmp_path):
    db = ledger(tmp_path)
    rid = db.reserve('D', 'analyst', money(.4), {})
    db.unknown(rid, 'timeout')
    reopened = ledger(tmp_path)
    assert reopened.snapshot()['accounted_usd'] == .4
    with pytest.raises(BudgetStop, match='halted'):
        reopened.reserve('B', 'analyst', money(.01), {})


def test_settlement_bound_breach_is_durable_stop(tmp_path):
    db = ledger(tmp_path)
    rid = db.reserve('B', 'analyst', money(.1), {})
    with pytest.raises(BudgetStop, match='bound'):
        db.settle(rid, money(.2), {})
    assert db.snapshot()['accounted_usd'] == .2
    with pytest.raises(BudgetStop):
        ledger(tmp_path).reserve('C', 'reflection', money(.01), {})


def test_sol_pricing_includes_long_context_and_cache_writes():
    assert sol_cost(1000, 100) == money(.003)
    assert sol_cost(1000, 100, cache_write_tokens=1000) == money(.0035)
    assert sol_cost(300000, 1000) == money(1.215)


def test_luna_cost_and_transport_use_model_specific_rates(tmp_path):
    from study_matcher.optimizer_budget import model_cost
    assert model_cost('gpt-6-luna', 1000, 100) == money(.00015)
    assert model_cost('gpt-6-luna', 1000, 100, cache_write_tokens=1000) == money(.000175)
    assert model_cost('gpt-6-luna', 300000, 1000) == money(.06075)
    calls = []
    lm = BudgetedOpenAILM(RoleSettings('openai', 'gpt-6-luna'), ledger=ledger(tmp_path),
        arm='C', role='reflection', client=fake_client(lambda **kw: calls.append(kw) or response()))
    lm('training feedback')
    assert calls[0]['model'] == 'openai/gpt-6-luna'
    assert calls[0]['reasoning']['effort'] == 'high'
    assert lm.ledger.snapshot()['accounted_usd'] == .00002


def test_gpt6_sol_is_distinct_model_with_approved_pricing(tmp_path):
    from study_matcher.optimizer_budget import model_cost
    assert model_cost('gpt-6-sol', 1000, 100) == money(.003)
    calls = []
    lm = BudgetedOpenAILM(RoleSettings('openai', 'gpt-6-sol'), ledger=ledger(tmp_path),
        arm='C', role='reflection', client=fake_client(lambda **kw: calls.append(kw) or response()))
    lm('evidence')
    assert calls[0]['model'] == 'openai/gpt-6-sol'
    assert lm.ledger.snapshot()['accounted_usd'] == .0004


def test_transport_uses_role_effort_and_charges_reasoning_once(tmp_path):
    calls = []
    lm = BudgetedOpenAILM(RoleSettings('openai', 'gpt-6.1-sol', reasoning_effort='medium'),
        ledger=ledger(tmp_path), arm='D', role='analyst',
        client=fake_client(lambda **kwargs: calls.append(kwargs) or response()))
    assert lm('saved evidence') == '{"action":"finish"}'
    assert calls[0]['reasoning'] == {'effort': 'medium'}
    assert 'service_tier' not in calls[0]
    assert 'prompt_cache_options' not in calls[0]
    assert calls[0]['extra_body']['provider']['allow_fallbacks'] is False
    assert calls[0]['max_output_tokens'] == 16384
    assert lm.total_tokens_out == 20 and lm.total_reasoning_tokens == 10
    assert lm.ledger.snapshot()['accounted_usd'] == .0004


def test_denied_call_never_reaches_transport(tmp_path):
    calls = []
    lm = BudgetedOpenAILM(RoleSettings('openai', 'gpt-6.1-sol'), ledger=ledger(tmp_path),
        arm='A', role='reflection', client=fake_client(lambda **kwargs: calls.append(kwargs)))
    with pytest.raises(BudgetStop):
        lm('test')
    assert not calls


def test_timeout_is_not_retryable_and_does_not_release_reservation(tmp_path):
    calls = []
    def fail(**kwargs):
        calls.append(kwargs)
        raise TimeoutError('transport timed out')
    lm = BudgetedOpenAILM(RoleSettings('openai', 'gpt-6.1-sol'), ledger=ledger(tmp_path),
                         arm='B', role='analyst', client=fake_client(fail))
    with pytest.raises(BudgetStop):
        lm('test')
    assert lm.ledger.snapshot()['accounted_usd'] > 0
    assert not isinstance(BudgetStop(), Exception)  # GEPA/model Exception handlers cannot swallow the stop.
    with pytest.raises(BudgetStop):
        lm('test again')
    assert len(calls) == 1


def test_missing_usage_halts_and_incomplete_response_still_charged(tmp_path):
    db = ledger(tmp_path)
    lm = BudgetedOpenAILM(RoleSettings('openai', 'gpt-6.1-sol'), ledger=db, arm='D', role='reflection',
        client=fake_client(lambda **kwargs: response(status='incomplete')))
    with pytest.raises(ValueError, match='incomplete'):
        lm('test')
    assert db.snapshot()['accounted_usd'] == .0004
    lm.client = fake_client(lambda **kwargs: SimpleNamespace(usage=None))
    with pytest.raises(BudgetStop):
        lm('test')
    assert db.snapshot()['states']['unknown'] == 1


def test_unknown_model_and_corrupt_ledger_fail_closed(tmp_path):
    with pytest.raises(ValueError, match='pricing'):
        RoleSettings('openai', 'some-other-model')
    (tmp_path / 'budget.sqlite3').write_bytes(b'corrupt')
    with pytest.raises(Exception):
        ledger(tmp_path)


def test_sdk_is_pinned_to_openrouter_and_no_hidden_retries(tmp_path, monkeypatch):
    import openai
    captured = []
    monkeypatch.setenv('OPENAI_API_KEY', 'retired-key-must-not-be-used')
    monkeypatch.setenv('OPENROUTER_API_KEY', 'fake-openrouter-key')
    monkeypatch.setenv('OPENAI_BASE_URL', 'http://must-not-be-used.invalid')
    monkeypatch.setattr(openai, 'OpenAI', lambda **kwargs: captured.append(kwargs) or fake_client(None))
    BudgetedOpenAILM(RoleSettings('openai', 'gpt-6.1-sol'), ledger=ledger(tmp_path), arm='B', role='analyst')
    assert captured[0]['base_url'] == 'https://openrouter.ai/api/v1'
    assert captured[0]['api_key'] == 'fake-openrouter-key'
    assert captured[0]['max_retries'] == 0
    assert ledger(tmp_path).snapshot()['accounted_usd'] == 0


def test_ten_dollar_ceiling_and_default_arm_allocations(tmp_path):
    db = ledger(tmp_path)
    assert db.snapshot()['remaining_usd'] == 10
    assert db.settings['arms'] == {a: money(v) for a, v in {'A': 0, 'B': 2.5, 'C': 2.5, 'D': 5}.items()}
    with pytest.raises(ValueError, match='budget'):
        BudgetLedger(tmp_path / 'other.sqlite3', experiment_id='other', total_usd=10.01)


def test_tightening_preserves_spend_and_blocks_stale_process(tmp_path):
    path = tmp_path / 'budget.sqlite3'
    old = BudgetLedger(path, experiment_id='old', total_usd=10,
                       arm_caps={'B': 10}, alert_usd=8)
    rid = old.reserve('B', 'analyst', money(2), {})
    old.settle(rid, money(1), {})
    new = BudgetLedger.tighten_existing(path, expected_experiment_id='old',
        experiment_id='new', total_usd=2, arm_caps={'B': 2}, alert_usd=2)
    assert new.snapshot()['accounted_usd'] == 1
    with pytest.raises(BudgetStop, match='changed'):
        old.reserve('B', 'analyst', money(.1), {})
    with pytest.raises(BudgetStop):
        new.reserve('B', 'analyst', money(1.01), {})
    with pytest.raises(ValueError, match='lower'):
        BudgetLedger.tighten_existing(path, expected_experiment_id='new',
            experiment_id='raised', total_usd=3, arm_caps={'B': 3}, alert_usd=2)


def test_tightening_refuses_pending_or_missing_ledger(tmp_path):
    path = tmp_path / 'budget.sqlite3'
    with pytest.raises(ValueError, match='missing'):
        BudgetLedger.tighten_existing(path, expected_experiment_id='old', experiment_id='new')
    db = ledger(tmp_path)
    db.reserve('B', 'analyst', money(.1), {})
    with pytest.raises(ValueError, match='pending'):
        BudgetLedger.tighten_existing(path, expected_experiment_id='fixed', experiment_id='new')
