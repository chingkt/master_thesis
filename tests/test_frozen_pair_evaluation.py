import importlib.util
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from study_matcher.io import read_json, write_json

spec = importlib.util.spec_from_file_location('frozen_pair_evaluation', Path(__file__).parents[1] / 'scripts/evaluate_frozen_pair.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_both_datasets_both_prompts_and_version_summaries(tmp_path, monkeypatch):
    agent = SimpleNamespace(model='test-model', evaluation_workers=8, api_key_env='TEST_GEMMA_KEY', base_url='http://example.invalid/v1')
    configs = [SimpleNamespace(agent=agent, config_hash=f'config-{i}', paths=SimpleNamespace(work_dir=tmp_path),
                               runs_dir=tmp_path / 'runs') for i in range(2)]
    arms = {'baseline': {'manager': 'old manager', 'comparison': 'old comparison'},
            'frozen': {'manager': 'C4', 'comparison': 'C1'}}
    monkeypatch.setattr(module, 'prepare', lambda: (configs, arms))
    monkeypatch.setenv('TEST_GEMMA_KEY', 'test-key')
    monkeypatch.setattr(httpx, 'get', lambda *a, **kw: SimpleNamespace(status_code=200))
    indexed, runs, comparisons = [], [], []
    monkeypatch.setattr(module, 'build_index', lambda c, **kw: indexed.append(c.config_hash))
    monkeypatch.setattr(module, 'StudyVectorStore', lambda *a, **kw: object())

    def run(config, **kwargs):
        runs.append((config.config_hash, kwargs['manager_prompt'], kwargs['comparison_prompt']))
        write_json(config.runs_dir / kwargs['run_id'] / 'run_manifest.json', {'complete': True})

    def compare(config, **kwargs):
        summary = read_json(kwargs['version_summary_file'])
        assert summary['baseline_config_hash'] == summary['challenger_config_hash'] == config.config_hash
        assert summary['baseline_run'] == kwargs['baseline_run']
        assert summary['challenger_run'] == kwargs['challenger_run']
        comparisons.append(kwargs['comparison_id'])

    monkeypatch.setattr(module, 'run_sample', run)
    monkeypatch.setattr(module, 'diagnose_run', lambda *a, **kw: None)
    monkeypatch.setattr(module, 'evaluate_run', lambda *a: {'accuracy': 1})
    monkeypatch.setattr(module, 'compare_runs', compare)
    module.main(['--experiment-id', 'test'])
    assert indexed == ['config-0', 'config-1']
    assert runs == [('config-0', 'old manager', 'old comparison'), ('config-0', 'C4', 'C1'),
                    ('config-1', 'old manager', 'old comparison'), ('config-1', 'C4', 'C1')]
    assert comparisons == ['test-mvp100', 'test-sweep2000']
    assert read_json(tmp_path / 'frozen_pair_evaluations/test/completed.json')['complete'] is True


def test_paid_embedding_calls_are_blocked():
    with pytest.raises(RuntimeError, match='paid embedding'):
        module.StoredVectorsOnly().embed_documents(['publication'])
    with pytest.raises(RuntimeError, match='paid embedding'):
        module.StoredVectorsOnly().embed_query('publication')
