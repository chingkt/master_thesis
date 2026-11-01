from copy import deepcopy

import pytest

from study_matcher import comparison_benchmark as module
from study_matcher.io import read_json, sha256_file, write_json, write_jsonl


def packet(target='study:abc'):
    return {'identity_question': f'Compare {target} with bibliographic_report:123.',
            'query_publication': {'publication_id': 'bibliographic_report:123', 'title': 'A trial', 'abstract': 'Evidence'},
            'candidate_studies': [{'study_id': target, 'publications': [
                {'publication_id': 'bibliographic_report:12', 'title': 'A trial', 'abstract': 'Evidence'}]}],
            'targeted_full_text_evidence': {}}


def test_aliases_preserve_evidence_and_mask_ids_in_rationale():
    original = packet()
    aliased, aliases = module.alias_packet(original)
    assert aliased['identity_question'] == 'Compare S1 with P1.'
    assert aliased['candidate_studies'][0]['publications'][0]['publication_id'] == 'P2'
    assert aliased['query_publication']['abstract'] == 'Evidence'
    assert original == packet()
    assert aliases['study:abc'] == 'S1'


@pytest.fixture
def source(tmp_path, monkeypatch):
    dataset, run = tmp_path / 'development', tmp_path / 'sweep'
    queries = [{'query_id': 'q:1', 'query_publication_id': 'bibliographic_report:123',
                'source_study_id': 'study:source', 'expected_decision': 'match_existing',
                'expected_study_id': 'study:abc'}]
    write_jsonl(run / 'benchmark_queries.jsonl', queries)
    write_jsonl(run / 'diagnostic_cases.jsonl', [{'query_id': 'q:1', 'primary_cause': 'comparison_failure', 'outcome': 'wrong_match'}])
    events = [{'event_type': 'comparison_started', 'sequence': 1,
               'details': {'input': packet(), 'model_input_compaction': None}},
              {'event_type': 'comparison_started', 'sequence': 5,
               'details': {'input': packet(), 'model_input_compaction': None}}]
    write_jsonl(run / 'traces.jsonl', [{'query_id': 'q:1', 'provenance': {'events': events}}])
    write_json(dataset / 'withheld_cases.json', {
        'excluded_query_ids': ['q:1'], 'excluded_study_ids': ['study:source'],
        'source_files': {str(p): sha256_file(p) for p in [run / 'benchmark_queries.jsonl', run / 'diagnostic_cases.jsonl']}})
    manifest = {'withheld_benchmark': {'exclusion_sha256': sha256_file(dataset / 'withheld_cases.json')}}
    write_json(dataset / 'manifest.json', manifest)
    monkeypatch.setattr(module, 'load_comparison_dataset', lambda p: (manifest, {'train': [], 'validation': []}))
    return dataset, run, tmp_path / 'benchmark'


def test_final_call_selection_archive_hashes_and_overwrite_protection(source):
    dataset, _, output = source
    result = module.prepare_reserved_benchmark(dataset, output, expected_studies=1)
    assert result['summary']['all_recorded_calls'] == 2
    _, rows = module.load_reserved_benchmark(output)
    assert len(rows) == 1
    assert rows[0]['provenance']['trace_sequence'] == 5
    assert rows[0]['expected_study_id'] == 'S1'
    assert rows[0]['split'] == 'reserved'
    assert read_json(output / 'cases/1.json')['provenance']['manual_review_status'] == 'unreviewed'
    with pytest.raises(ValueError, match='already exists'):
        module.prepare_reserved_benchmark(dataset, output, expected_studies=1)
    (output / 'benchmark.jsonl').write_text('{}\n')
    with pytest.raises(ValueError, match='hash mismatch'):
        module.load_reserved_benchmark(output)


def test_reference_not_supplied_is_excluded_without_injection(source):
    dataset, run, output = source
    write_jsonl(run / 'traces.jsonl', [{'query_id': 'q:1', 'provenance': {'events': [
        {'event_type': 'comparison_started', 'sequence': 1, 'details': {'input': packet('study:other')}}]}}])
    result = module.prepare_reserved_benchmark(dataset, output, expected_studies=1)
    assert result['summary']['eligible_primary_studies'] == 0
    assert result['summary']['excluded_primary_studies'] == 1
    assert read_json(output / 'excluded_cases.json')[0]['reason'] == ['reference_not_supplied']


def test_query_evidence_leak_is_rejected(source):
    dataset, run, output = source
    leaked = packet()
    leaked['candidate_studies'][0]['publications'].append(deepcopy(leaked['query_publication']))
    write_jsonl(run / 'traces.jsonl', [{'query_id': 'q:1', 'provenance': {'events': [
        {'event_type': 'comparison_started', 'sequence': 1, 'details': {'input': leaked}}]}}])
    with pytest.raises(ValueError, match='Masked query'):
        module.prepare_reserved_benchmark(dataset, output, expected_studies=1)


def test_missing_historical_question_gets_only_neutral_task_question(source):
    dataset, run, output = source
    old = packet()
    del old['identity_question']
    write_jsonl(run / 'traces.jsonl', [{'query_id': 'q:1', 'provenance': {'events': [
        {'event_type': 'comparison_started', 'sequence': 1, 'details': {'input': old}}]}}])
    module.prepare_reserved_benchmark(dataset, output, expected_studies=1)
    _, rows = module.load_reserved_benchmark(output)
    assert rows[0]['input']['identity_question'] == module.PACKET_QUESTION
    assert rows[0]['provenance']['neutral_question_added'] is True


def test_compacted_input_is_not_silently_treated_as_exact_replay(source):
    dataset, run, output = source
    write_jsonl(run / 'traces.jsonl', [{'query_id': 'q:1', 'provenance': {'events': [
        {'event_type': 'comparison_started', 'sequence': 1, 'details': {
            'input': packet(), 'model_input_compaction': {'estimated_tokens_after': 100}}}]}}])
    result = module.prepare_reserved_benchmark(dataset, output, expected_studies=1)
    assert result['summary']['eligible_primary_studies'] == 0
    assert read_json(output / 'excluded_cases.json')[0]['reason'] == ['historical_model_input_was_compacted']
