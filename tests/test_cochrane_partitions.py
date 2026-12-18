import gzip
import pytest

from study_matcher.cochrane_partitions import (
    FULL_RUN_ID, PARTITION_SEED, cohort_fingerprint, merge_partitions, seal_merge_inputs,
)
from study_matcher.io import canonical_json, read_json, write_json


def make_part(path, part, indices):
    path.mkdir()
    partition = {
        'part': part, 'seed': PARTITION_SEED, 'cohort_count': 5,
        'cohort_ids_sha256': cohort_fingerprint(map(str, range(5))),
    }
    actual = len(indices)
    write_json(path / 'plan.json', {
        'query_count': actual, 'query_ids': list(map(str, indices)), 'partition': partition,
        'config_hash': 'config', 'prompts': {'main': 'c2', 'comparison': 'c7'},
    })
    write_json(path / 'state.json', {
        'run_id': f'{FULL_RUN_ID}-part-{part}', 'completed_cases': actual, 'diagnosed_cases': actual,
        'status': 'completed', 'completed_utc': '2026-11-28T14:00:00+00:00',
    })
    write_json(path / 'metrics.json', {
        'cohort_count': actual, 'partition': partition, 'paid_model_cost_usd': 0, 'paid_embedding_calls': 0,
        'timing': {'cumulative_active_seconds': 100, 'history_complete': True},
        'all_attempt_wire_usage': {
            'wire_requests_started': actual, 'wire_responses': actual, 'responses_with_missing_usage': 0,
            'requests_without_saved_response': 0, 'abandoned_capture_attempts': 0, 'usage_complete': True,
            'status_counts': {'200': actual}, 'known_token_totals': {'input_tokens': 10 * actual},
            'known_tokens_by_role': {'manager': {'input_tokens': 10 * actual}},
        },
    })
    with gzip.open(path / 'case_metrics.jsonl.gz', 'wt') as cases, gzip.open(
        path / 'diagnostic_cases.jsonl.gz', 'wt',
    ) as diagnoses:
        for index in sorted(indices):
            existing = index < 2
            expected = 'match_existing' if existing else 'create_new'
            predicted = 'match_existing' if index in (0, 1, 2) else 'create_new'
            outcome = {1: 'wrong_study_assignment', 2: 'false_match'}.get(index, 'correct')
            cases.write(canonical_json({
                'query_id': str(index), 'source_study_id': f's{index}', 'category_ids': ['test'],
                'expected_decision': expected, 'expected_study_id': f's{index}' if existing else None,
                'decision': {'decision': predicted, 'matched_study_id': 's0'}, 'status': 'completed',
                'outcome': outcome, 'incoming_pdf_available': False, 'prior_prepared_source': False,
                'latency_seconds': index + 1, 'token_usage': {'input_tokens': 10},
                'token_accounting': {'usage_complete': True}, 'tool_usage': {'search_calls': 2},
            }) + '\n')
            diagnosis = {'query_id': str(index), 'outcome': outcome}
            if index == 1:
                diagnosis.update(primary_cause='comparison_failure', subtype='target_not_selected_as_best')
            if index == 2:
                diagnosis['status'] = 'unavailable_timeout'
            diagnoses.write(canonical_json(diagnosis) + '\n')
    seal_merge_inputs(path)


def test_merge_recomputes_full_metrics_with_only_compact_inputs(tmp_path):
    first, second, output = (tmp_path / name for name in ('first', 'second', 'combined'))
    make_part(first, 1, (0, 2, 4))
    make_part(second, 2, (1, 3))
    report = merge_partitions(first, second, output, cohort_count=5, bootstrap=50)
    overall = report['groups']['all']
    assert overall['exact_outcome_accuracy'] == 0.6
    assert overall['precision'] == pytest.approx(1 / 3)
    assert overall['recall'] == 0.5
    assert overall['f1'] == pytest.approx(0.4)
    assert overall['study_bootstrap_95_percentile']['replicates'] == 50
    assert overall['latency_seconds']['p50'] == 3
    assert report['failure_subcategories'] == {'comparison_failure': {'target_not_selected_as_best': 1}}
    assert report['diagnostic_status_counts'] == {'completed': 4, 'unavailable_timeout': 1}
    assert report['all_attempt_wire_usage']['known_token_totals'] == {'input_tokens': 50}
    assert report['timing']['cumulative_active_seconds'] == 200
    assert 'raw_capture/' not in (output / 'report.html').read_text()


@pytest.mark.parametrize('corruption', ['checksum', 'overlap', 'protocol', 'missing_record'])
def test_merge_rejects_bad_inputs(tmp_path, corruption):
    first, second, output = (tmp_path / name for name in ('first', 'second', 'combined'))
    make_part(first, 1, (0, 2, 4))
    make_part(second, 2, (1, 2) if corruption == 'overlap' else (1, 3))
    if corruption in {'checksum', 'protocol'}:
        plan = read_json(second / 'plan.json')
        plan['config_hash'] = 'changed'
        write_json(second / 'plan.json', plan)
        if corruption == 'protocol':
            seal_merge_inputs(second)
    if corruption == 'missing_record':
        path = second / 'diagnostic_cases.jsonl.gz'
        with gzip.open(path, 'rt') as file:
            first_line = file.readline()
        with gzip.open(path, 'wt') as file:
            file.write(first_line)
        seal_merge_inputs(second)
    with pytest.raises(ValueError):
        merge_partitions(first, second, output, cohort_count=5)
    assert not (output / 'metrics.json').exists()
