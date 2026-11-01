from collections import Counter
from copy import deepcopy

import pytest

from study_matcher.io import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from study_matcher.pairwise_dataset import load_pairwise_dataset
from study_matcher.pairwise_reconstruction import prepare_reconstructed_pairs, select_cohort


def test_selection_keeps_failures_balances_pairs_and_forces_hard_negatives_to_train():
    queries = [{'query_id': f'q{i}', 'source_study_id': f's{i}',
                'expected_decision': 'match_existing' if i < 20 else 'create_new'} for i in range(40)]
    failures = {'q0': {}, 'q2': {}, 'q22': {}}
    splits = select_cohort(queries, failures, {'s0'}, {'q3': {}}, size=20)
    assert [len(splits[s]) for s in ['train', 'validation']] == [16, 4]
    for split, rows in splits.items():
        assert sum(label for _, label in rows) * 2 == len(rows)
        assert 's0' not in {q['source_study_id'] for q, _ in rows}
    assert {'q2', 'q22'} <= {q['query_id'] for rows in splits.values() for q, _ in rows}
    assert ('q3', False) in {(q['query_id'], label) for q, label in splits['train']}
    assert 'q3' not in {q['query_id'] for q, _ in splits['validation']}
    assert splits == select_cohort(list(reversed(queries)), failures, {'s0'}, {'q3': {}}, size=20)


def fixture_sources(tmp_path):
    sample, run, previous = (tmp_path / x for x in ['sample', 'run', 'previous'])
    pubs, studies, queries = [], [], []
    for i in range(40):
        pid, companion, sid = f'pub:{i}', f'companion:{i}', f'study:{i}'
        pubs.extend([{'publication_id': pid, 'title': f'Trial {i}', 'abstract': 'Complete incoming evidence'},
                     {'publication_id': companion, 'title': f'Companion {i}', 'abstract': 'Complete linked evidence'}])
        studies.append({'study_id': sid, 'publication_ids': [pid, companion], 'characteristics': {}})
        queries.append({'query_id': f'q{i}', 'source_study_id': sid, 'query_publication_id': pid,
                        'expected_decision': 'match_existing' if i < 20 else 'create_new',
                        'expected_study_id': sid if i < 20 else None})
    for name, rows in [('benchmark_queries.jsonl', queries), ('publication_profiles.jsonl', pubs), ('study_profiles.jsonl', studies)]:
        write_jsonl(sample / name, rows)
    write_json(run / 'run_manifest.json', {'query_count': 40, 'prediction_count': 40})
    write_json(run / 'provenance_manifest.json', {'execution': {'comparison_mode': 'pairwise'},
               'input_sha256': {str(p): sha256_file(p) for p in sample.iterdir()}})
    write_jsonl(run / 'predictions.jsonl', [{'query_id': q['query_id']} for q in queries])
    failures = [{'query_id': 'q0', 'primary_cause': 'comparison_failure', 'subtype': 'target_marked_contradictory', 'outcome': 'missed_existing_study'},
                {'query_id': 'q21', 'primary_cause': 'comparison_failure', 'subtype': 'comparison_false_support', 'outcome': 'false_match'},
                {'query_id': 'q2', 'primary_cause': 'search_orchestration_failure', 'subtype': 'not_called', 'outcome': 'missed_existing_study'},
                {'query_id': 'q22', 'primary_cause': 'execution_failure', 'subtype': 'timeout', 'outcome': 'execution_failure'}]
    write_jsonl(run / 'failure_cases.jsonl', failures)
    calls = []
    for qnum, cnum, outcome in [(0, 0, 'missed_match'), (21, 4, 'false_support'), (3, 4, 'false_support')]:
        q = queries[qnum]
        packet = {'identity_question': 'Same study?', 'query_publication': pubs[qnum * 2],
                  'candidate_study': {**studies[cnum], 'publications': [pubs[cnum * 2 + 1]]},
                  'targeted_full_text_evidence': {}}
        calls.append({'query_id': q['query_id'], 'source_study_id': q['source_study_id'], 'sequence': 1,
                      'expected_same_study': cnum == qnum, 'input': packet, 'outcome': outcome})
    write_jsonl(run / 'pair_verifications.jsonl', calls)
    write_jsonl(run / 'retrieval_audit.jsonl', [{'query_id': q['query_id'], 'query_publication_excluded': True,
        'ranked_candidates': [{'study_id': f'study:{i}'} for i in [0, 1, 21, 4, 5, 6]]} for q in queries])
    write_json(previous / 'manifest.json', {'excluded_study_ids': ['study:1']})
    return sample, run, previous


def test_reconstruction_masks_incoming_withholds_all_reserved_and_archives_actual_failures(tmp_path):
    sample, run, previous = fixture_sources(tmp_path)
    output = tmp_path / 'dataset'
    report = prepare_reconstructed_pairs(sample, run, previous, output, size=20)
    _, splits = load_pairwise_dataset(output)
    assert report['reservation']['union'] == 3
    assert report['reservation']['benchmark_cases'] == 2
    assert report['selection']['eligible_failures'] == 2
    assert report['selection']['hard_negative_training_queries'] == 1
    all_rows = [r for rows in splits.values() for r in rows]
    assert {r['query_id'] for r in all_rows}.isdisjoint({'q0', 'q1', 'q21'})
    assert {'q2', 'q22'} <= {r['query_id'] for r in all_rows}
    hard = next(r for r in splits['train'] if r['query_id'] == 'q3')
    assert not hard['expected_same_study']
    assert hard['provenance']['candidate_source_study_id'] == 'study:4'
    assert hard['provenance']['mining_rule'] == 'observed_false_positive_training_only'
    assert all('q3' != r['query_id'] for r in splits['validation'])
    for row in all_rows:
        assert not set(row['provenance']['aliases']) & set(report['excluded_study_ids'] + report['excluded_publication_ids'])
        assert row['input']['query_publication']['publication_id'] not in {p['publication_id'] for p in row['input']['candidate_study']['publications']}
        assert len(row['input']['candidate_study']['publications']) >= 1
        assert row['provenance']['training_sweep_outcome'] is None
    reserved = list(read_jsonl(output / 'reserved.jsonl'))
    assert Counter(r['expected_same_study'] for r in reserved) == {True: 1, False: 1}
    assert all(r['provenance']['origin'] == 'actual_recorded_verifier_call' for r in reserved)
    with pytest.raises(ValueError, match='already exists'):
        prepare_reconstructed_pairs(sample, run, previous, output, size=20)
    # Hash checks must also cover the withheld benchmark, not just optimization data.
    with (output / 'reserved.jsonl').open('a') as f:
        f.write('\n')
    with pytest.raises(ValueError, match='benchmark hash'):
        load_pairwise_dataset(output)
