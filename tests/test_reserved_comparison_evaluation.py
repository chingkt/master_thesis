import importlib.util
from pathlib import Path

import pytest

from study_matcher.config import load_config

spec = importlib.util.spec_from_file_location('reserved_evaluation', Path(__file__).parents[1] / 'scripts/evaluate_reserved_comparison.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def examples():
    return [{'example_id': f'reserved:{i}', 'query_id': f'q:{i}', 'source_study_id': f'study:{i}',
             'split': 'reserved', 'expected_study_id': 'S1' if i == 0 else None, 'packet_sha256': 'packet',
             'input': {'identity_question': 'Compare studies.',
                       'query_publication': {'publication_id': 'P1', 'title': str(i)},
                       'candidate_studies': [{'study_id': 'S1', 'publications': [{'publication_id': 'P2'}]}],
                       'targeted_full_text_evidence': {}}} for i in range(2)]


def test_paired_runs_only_packet_inputs_and_bootstraps_studies(tmp_path):
    received = []

    def runner(config, packet, *, prompt, model, trace):
        assert set(packet) == {'identity_question', 'query_publication', 'candidate_studies', 'targeted_full_text_evidence'}
        received.append(packet)
        if prompt == 'Revised comparison.' and packet['query_publication']['title'] == '0':
            return {'best_study_id': 'S1', 'compatible_study_ids': ['S1'], 'dimension_assessments': [
                {'study_id': 'S1', 'dimension': 'design', 'judgment': 'support',
                 'evidence': ['Shared trial design'], 'evidence_publication_ids': ['P1', 'P2']}]}
        return {'best_study_id': None}

    rows = examples()
    records = module.run_jobs(load_config(Path('matcher.alessandro-hard-gepa.toml')), rows,
                              {'seed': 'Original comparison.', 'c1': 'Revised comparison.'},
                              tmp_path, repeats=3, workers=2, runner=runner)
    assert len(received) == 12
    assert all('input' not in r['feedback'] for r in records)  # Reserved evidence never becomes training feedback.
    result = module.summarize(list(reversed(records)), rows, 3)
    assert result['paired_studies'] == 2
    assert result['seed']['valid_decision_accuracy'] == .5
    assert result['c1']['valid_decision_accuracy'] == 1
    assert result['paired_study_bootstrap']['valid_accuracy_difference'] == .5
    with pytest.raises(ValueError, match='Incomplete'):
        module.summarize(records[:-1], rows, 3)


def test_network_failure_stops_queued_work_and_preserves_records(tmp_path):
    attempts = []

    def runner(*args, **kwargs):
        attempts.append(True)
        raise RuntimeError('APITimeoutError: connection timed out')

    with pytest.raises(RuntimeError, match='stopped pending jobs'):
        module.run_jobs(load_config(Path('matcher.alessandro-hard-gepa.toml')), examples(),
                        {'seed': 'Compare evidence.', 'c1': 'Compare carefully.'},
                        tmp_path, repeats=3, workers=1, runner=runner)
    assert len(attempts) == 1
    assert (tmp_path / 'metric_evaluations.jsonl').exists()
