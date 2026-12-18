from collections import Counter
from pathlib import Path

import pytest

from study_matcher.config import load_config
from study_matcher.four_arm_pilot import prepare_pilot, validate_pilot, select_training, open_ledger, create_arm_roles
from study_matcher.io import write_json, write_jsonl, read_json, sha256_file, sha256_text, canonical_json
from study_matcher.pairwise_dataset import load_pairwise_dataset


def source_dataset(tmp_path):
    source = tmp_path / 'source'
    for split, count in [('train', 800), ('validation', 200)]:
        rows = []
        for i in range(count):
            positive = i < count // 2
            fail = i < (112 if split == 'train' else 28) if positive else i - count // 2 < (21 if split == 'train' else 5)
            outcome = ('missed_match' if positive else 'false_support') if fail else 'correct'
            sid = f'source:{split}:{i}'
            packet = {'identity_question': 'Same study?', 'query_publication': {'publication_id': 'P1'},
                      'candidate_study': {'study_id': 'S1', 'publications': [{'publication_id': 'P2'}]},
                      'targeted_full_text_evidence': {}}
            rows.append({'example_id': f'{split}:q:{i}', 'query_id': f'q:{split}:{i}', 'split': split,
                         'source_study_id': sid, 'input': packet, 'expected_same_study': positive,
                         'expected_study_id': 'S1' if positive else None,
                         'packet_sha256': sha256_text(canonical_json(packet)),
                         'provenance': {'candidate_source_study_id': sid if positive else 'other',
                                        'historical_call_outcome': outcome, 'aliases': {}}})
        write_jsonl(source / f'{split}.jsonl', rows)
    write_json(source / 'manifest.json', {'schema_version': 'binary-study-pairs-v1', 'excluded_study_ids': [],
        'files': {f'{s}.jsonl': sha256_file(source / f'{s}.jsonl') for s in ['train', 'validation']}})
    return source


def prepared(tmp_path):
    config = load_config('matcher.alessandro-pairwise.toml')
    source = source_dataset(tmp_path)
    output, experiment = tmp_path / 'pilot', tmp_path / 'experiment'
    prepare_pilot(config, source=source, output=output,
                  seed_prompt=Path('prompts/study_matcher/pairwise/verification_seed.txt'), experiment=experiment)
    return config, source, output, experiment


def test_selection_preserves_strata_is_stable_and_leaves_validation_unchanged(tmp_path):
    _, source, output, experiment = prepared(tmp_path)
    _, original = load_pairwise_dataset(source)
    _, pilot = load_pairwise_dataset(output)
    assert pilot['train'] == select_training(list(reversed(original['train'])))
    assert Counter(r['provenance']['historical_call_outcome'] for r in pilot['train']) == {'correct': 167, 'missed_match': 28, 'false_support': 5}
    assert sum(r['expected_same_study'] for r in pilot['train']) == 100
    assert (source / 'validation.jsonl').read_bytes() == (output / 'validation.jsonl').read_bytes()
    assert not {r['source_study_id'] for r in pilot['train']} & {r['source_study_id'] for r in pilot['validation']}
    assert open_ledger(experiment).snapshot()['accounted_usd'] == 0


def test_frozen_inputs_and_role_config_tamper_are_rejected(tmp_path):
    _, _, output, experiment = prepared(tmp_path)
    original = (output / 'seed_prompt.txt').read_text()
    (output / 'seed_prompt.txt').write_text(original + ' altered')
    with pytest.raises(ValueError, match='hash'):
        validate_pilot(experiment)
    (output / 'seed_prompt.txt').write_text(original)
    spec = read_json(experiment / 'experiment.json')
    spec['arms']['B']['analyst']['model'] = 'unpriced'
    write_json(experiment / 'experiment.json', spec)
    with pytest.raises(ValueError, match='specification'):
        validate_pilot(experiment)


def test_role_factories_are_independent_and_paid_role_is_guarded(tmp_path, monkeypatch):
    import study_matcher.optimizer_roles as module
    config, _, _, experiment = prepared(tmp_path)
    captured = []
    def gemma(cfg, **kwargs):
        captured.append(cfg)
        return type('FakeGemma', (), {})()
    monkeypatch.setattr(module, 'CompatibleAnalystLM', gemma)
    fake = object()
    roles = create_arm_roles(config, experiment, 'B', clients={'analyst': fake})
    assert isinstance(roles['analyst'], module.BudgetedOpenAILM)
    assert roles['analyst'].client is fake
    assert roles['reflection'].provenance['provider'] == 'gemma'
    assert roles['analyst'].provenance['provider'] == 'openrouter'
    assert roles['analyst'].provenance['model_vendor'] == 'openai'
    assert config.agent.reasoning_effort == 'none'
    assert captured[0].agent == config.agent
    assert captured[0].prompt_optimization.analyst_reasoning_effort == 'high'
    assert open_ledger(experiment).snapshot()['accounted_usd'] == 0


def test_missing_ledger_is_not_silently_recreated(tmp_path):
    from study_matcher.optimizer_budget import BudgetStop
    _, _, _, experiment = prepared(tmp_path)
    Path(read_json(experiment / 'experiment.json')['budget']['ledger']).unlink()
    with pytest.raises(BudgetStop, match='missing'):
        open_ledger(experiment)


def test_old_twenty_dollar_pilot_migrates_without_reset(tmp_path):
    import sqlite3
    from study_matcher.four_arm_pilot import tighten_pilot_budget
    from study_matcher.optimizer_budget import money
    _, _, _, experiment = prepared(tmp_path)
    spec = read_json(experiment / 'experiment.json')
    spec['budget'].update(total_usd=20, alert_usd=10, arm_caps={'A': 0, 'B': 5, 'C': 5, 'D': 10})
    write_json(experiment / 'experiment.json', spec)
    write_json(experiment / 'freeze.json', {'experiment_sha256': sha256_file(experiment / 'experiment.json')})
    import json
    with sqlite3.connect(spec['budget']['ledger']) as db:
        settings = json.loads(db.execute('SELECT payload FROM settings').fetchone()[0])
        settings.update(experiment_id=sha256_text(canonical_json(spec)), total=money(20), alert=money(10),
                        arms={a: money(v) for a, v in spec['budget']['arm_caps'].items()})
        db.execute('UPDATE settings SET payload=?', (json.dumps(settings),))
        db.execute('INSERT INTO requests VALUES (?,?,?,?,?,?,?,?)',
                   ('saved', 'B', 'analyst', 'settled', money(.2), money(.1), '{}', '{}'))
    status = tighten_pilot_budget(experiment)
    assert status['accounted_usd'] == .1
    assert status['remaining_usd'] == 9.9
    assert status['states'] == {'settled': 1}
    assert validate_pilot(experiment)['budget']['total_usd'] == 10
    assert tighten_pilot_budget(experiment) == status
