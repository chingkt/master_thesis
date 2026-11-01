import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from study_matcher.agent import QueryTrace, execute_comparison, run_query
from study_matcher.models import StudyVerification
from study_matcher.pairwise_contract import PAIRWISE_PROMPT, PAIRWISE_MANAGER_PROMPT, PAIRWISE_OBJECTIVE
from study_matcher.pairwise_optimization import PairwiseEvaluator, judge_pair, pair_prompt_errors
from study_matcher.comparison_optimization import ComparisonReflection, optimize_comparison
from study_matcher.comparison_feedback import TaskEvidenceAnalyst
from study_matcher.failure_analysis import normalize_trace
from study_matcher.io import canonical_json, sha256_text, sha256_file, write_json, write_jsonl, read_json
from study_matcher.pairwise_dataset import load_pairwise_dataset
from test_study_matcher import ScriptedToolModel, StubVectorStore, _config, _agent_inputs


def yes():
    return dict(same_study=True, insufficient_evidence=False, rationale='Same registered trial.',
                supporting_evidence=['Shared trial identifier and study design.'], conflicting_evidence=[],
                evidence_publication_ids=['P1', 'P2'])


def packet():
    return {'identity_question': 'Does this publication belong to this study?',
            'query_publication': {'publication_id': 'P1', 'title': 'Trial follow-up'},
            'candidate_study': {'study_id': 'S1', 'publications': [{'publication_id': 'P2', 'title': 'Trial report'}]},
            'targeted_full_text_evidence': {}}


def example(split='train', positive=True, suffix='a'):
    p = packet()
    return {'example_id': f'{split}:q:{suffix}', 'query_id': f'q:{suffix}', 'source_study_id': f'study:{suffix}',
            'split': split, 'input': p, 'expected_same_study': positive, 'expected_study_id': 'S1' if positive else None,
            'packet_sha256': sha256_text(canonical_json(p)), 'provenance': {'candidate_source_study_id': f'study:{suffix}' if positive else 'study:other'}}


def test_binary_schema_scoring_and_citations():
    assert judge_pair(example(), yes())['score'] == 1
    assert judge_pair(example(positive=False), yes())['outcome'] == 'false_support'
    no = dict(same_study=False, insufficient_evidence=True, rationale='No sufficient linkage.',
              supporting_evidence=[], conflicting_evidence=[], evidence_publication_ids=[])
    assert judge_pair(example(), no)['score'] == 0
    assert judge_pair(example(positive=False), no)['score'] == 1
    assert judge_pair(example(), {**yes(), 'evidence_publication_ids': ['P9']})['outcome'] == 'invalid_output'
    for bad in [{**yes(), 'same_study': 'yes'}, {**yes(), 'insufficient_evidence': True},
                {**no, 'insufficient_evidence': False}, {**yes(), 'compatible_study_ids': ['S1']}]:
        with pytest.raises(ValueError):
            StudyVerification.model_validate(bad)
    assert 'obsolete_multi_candidate_schema' in pair_prompt_errors('Return CandidateComparison.', 16000)


@pytest.mark.parametrize('as_text', [False, True])
def test_runtime_uses_binary_schema_and_records_native_output(tmp_path, as_text):
    c = _config(tmp_path)
    c = replace(c, agent=replace(c.agent, provider='openai_compatible', comparison_mode='pairwise'))
    response = AIMessage(content=json.dumps(yes())) if as_text else AIMessage(content='', tool_calls=[
        {'name': 'StudyVerification', 'args': yes(), 'id': 'verify', 'type': 'tool_call'}])
    trace = QueryTrace()
    result = json.loads(execute_comparison(c, packet(), prompt=PAIRWISE_PROMPT,
                                           model=ScriptedToolModel(responses=[response]), trace=trace))
    assert result == yes()
    assert trace.compared_study_ids == {'S1'}
    event = trace.events[-1]
    assert event['details']['tool'] == 'verify_candidate_study'
    assert 'candidate_studies' not in event['details']['input']
    assert 'best_study_id' not in result


@pytest.mark.parametrize('as_text', [False, True])
def test_exact_schema_annotations_do_not_destroy_a_real_decision(tmp_path, as_text):
    c = _config(tmp_path)
    c = replace(c, agent=replace(c.agent, provider='openai_compatible', comparison_mode='pairwise'))
    schema = StudyVerification.model_json_schema()
    value = {**yes(), **{k: schema[k] for k in ('description', 'additionalProperties', 'type', 'title')}}
    message = AIMessage(content=json.dumps(value)) if as_text else AIMessage(content='', tool_calls=[
        {'name': 'StudyVerification', 'args': value, 'id': 'verification', 'type': 'tool_call'}])
    trace = QueryTrace()
    result = json.loads(execute_comparison(c, packet(), prompt=PAIRWISE_PROMPT,
        model=ScriptedToolModel(responses=[message]), trace=trace))
    assert result == yes()
    assert trace.comparison_model_attempts == 1
    assert trace.comparison_retry_exhaustions == 0
    assert any(e['event_type'] == 'structured_output_normalization' for e in trace.events)


@pytest.mark.parametrize('extra', [{'publication_ids': ['P1']}, {'additionalProperties': True},
    {'description': 'invented clinical conclusion'}, {'additionalProperties': 0}])
def test_annotation_cleanup_does_not_drop_unknown_or_altered_fields(extra):
    from study_matcher.agent import _candidate_comparison_from_content
    result, error = _candidate_comparison_from_content(json.dumps({**yes(), **extra}), schema=StudyVerification)
    assert result is None and error


def test_annotation_cleanup_never_invents_missing_decisions():
    from study_matcher.agent import _candidate_comparison_from_content
    result, error = _candidate_comparison_from_content(json.dumps(StudyVerification.model_json_schema()), schema=StudyVerification)
    assert result is None and error


def test_text_retry_reports_citation_error_without_filling_missing_ids(tmp_path):
    c = _config(tmp_path)
    c = replace(c, agent=replace(c.agent, provider='openai_compatible', comparison_mode='pairwise'))
    invalid = {**yes(), 'evidence_publication_ids': []}
    trace = QueryTrace()
    result = json.loads(execute_comparison(c, packet(), prompt=PAIRWISE_PROMPT,
        model=ScriptedToolModel(responses=[AIMessage(content=json.dumps(invalid)),
                                           AIMessage(content=json.dumps(yes()))]), trace=trace))
    assert result == yes()
    assert trace.comparison_model_attempts == 2
    retries = [e['details'] for e in trace.events if e['event_type'] == 'structured_output_retry']
    assert len(retries) == 1
    assert 'Evidence claims require visible publication citations' in retries[0]['validation_error']


def test_wrong_tool_and_multiple_decisions_are_not_metadata_normalized(tmp_path):
    c = _config(tmp_path)
    c = replace(c, agent=replace(c.agent, provider='openai_compatible', comparison_mode='pairwise'))
    wrong = {**yes(), 'additionalProperties': False}
    for name, calls in [('foreign', [{'name': 'OtherSchema', 'args': wrong, 'id': 'other', 'type': 'tool_call'}]),
                        ('multiple', [{'name': 'StudyVerification', 'args': wrong, 'id': str(i), 'type': 'tool_call'} for i in range(2)])]:
        trace = QueryTrace()
        execute_comparison(c, packet(), prompt=PAIRWISE_PROMPT,
            model=ScriptedToolModel(responses=[AIMessage(content='', tool_calls=calls),
                                               AIMessage(content=json.dumps(yes()))]), trace=trace)
        assert not any(e['event_type'] == 'structured_output_normalization' and e['details']['attempt'] == 1
                       for e in trace.events), name


def test_manager_single_candidate_tool_and_diagnostic_projection(tmp_path):
    c = _config(tmp_path)
    c = replace(c, agent=replace(c.agent, comparison_mode='pairwise'))
    query, studies, pubs = _agent_inputs()
    def tool(name, args, ident):
        return AIMessage(content='', tool_calls=[{'name': name, 'args': args, 'id': ident, 'type': 'tool_call'}])
    answer = {**yes(), 'evidence_publication_ids': ['pmid:companion']}
    model = ScriptedToolModel(responses=[
        tool('search_semantic_candidates', {'top_k': 5, 'rationale': 'Find evidence'}, 'search'),
        tool('verify_candidate_study', {'study_id': 'study:candidate', 'rationale': 'Verify identity'}, 'verify'),
        tool('StudyVerification', answer, 'answer'),
        tool('MatchExistingDecision', {'decision': 'match_existing', 'matched_study_id': 'study:candidate',
                                      'evidence_publication_ids': ['pmid:companion'], 'reason_codes': ['verified']}, 'final')])
    result = run_query(c, query, studies, pubs, StubVectorStore(), model=model,
                       manager_prompt=PAIRWISE_MANAGER_PROMPT, comparison_prompt=PAIRWISE_PROMPT)
    assert result['status'] == 'completed'
    events = [e for e in result['provenance']['events'] if e['event_type'] == 'comparison_started']
    assert len(events) == 1
    assert events[0]['details']['arguments'] == {'study_id': 'study:candidate'}
    normalized = normalize_trace(result, expected_study_id='study:candidate')
    assert normalized['comparison_best_study_id'] == 'study:candidate'


def test_binary_reflector_and_analyst_see_new_contract_only(tmp_path):
    c = _config(tmp_path)
    ev = PairwiseEvaluator(c, tmp_path / 'eval', runner=lambda *a, **kw: yes())
    _, feedback = ev(PAIRWISE_PROMPT, example(positive=False))
    requests = []
    def reflection(request):
        requests.append(request)
        return json.dumps({'failure_pattern': 'False yes', 'proposed_change': 'Inspect identifiers', 'expected_effect': 'Fewer false yes',
                           'regression_risk': 'Missed positive pairs', 'preserve': 'Correct identity', 'prompt': PAIRWISE_PROMPT})
    ComparisonReflection(reflection, ev).reflect({'current_candidate': PAIRWISE_PROMPT}, {'current_candidate': [feedback]}, ['current_candidate'])
    assert 'StudyVerification' in requests[0] and 'CandidateComparison' not in requests[0]
    assert 'exactly one candidate' in requests[0]
    assert 'same_study' in requests[0]
    analyst_requests = []
    def analyst(request):
        analyst_requests.append(request)
        return json.dumps({'action': 'finish', 'assessments': [{'case': 'E1', 'observation': 'Identity not established',
                          'alternative_explanation': 'Sparse metadata', 'uncertainty': 'Source labels need review', 'candidate_ids': ['S1']}],
                          'recommendation': None, 'no_change_reason': 'Evidence needs adjudication', 'uncertainties': []})
    TaskEvidenceAnalyst(analyst, ev).analyze(PAIRWISE_PROMPT, 1, PAIRWISE_OBJECTIVE)
    assert 'StudyVerification' in analyst_requests[0] and 'CandidateComparison' not in analyst_requests[0]
    assert 'candidate_study (exactly one)' in analyst_requests[0]


def test_gepa_pair_evaluator_selection_with_frozen_balanced_dataset(tmp_path):
    c = _config(tmp_path)
    dataset = tmp_path / 'pairs'
    for split in ['train', 'validation']:
        write_jsonl(dataset / f'{split}.jsonl', [example(split, True, split+'yes'), example(split, False, split+'no')])
    write_json(dataset / 'manifest.json', {'schema_version': 'binary-study-pairs-v1', 'excluded_study_ids': [],
        'files': {f'{s}.jsonl': sha256_file(dataset / f'{s}.jsonl') for s in ['train', 'validation']},
        'splits': {s: {'studies': 2} for s in ['train', 'validation']}})
    seed = tmp_path / 'seed.txt'; seed.write_text(PAIRWISE_PROMPT)
    def optimizer(**kw):
        assert isinstance(kw['evaluator'], PairwiseEvaluator)
        for row in load_pairwise_dataset(dataset)[1]['validation']:
            kw['evaluator'](PAIRWISE_PROMPT, row)
        return SimpleNamespace(best_candidate=PAIRWISE_PROMPT, candidates=[PAIRWISE_PROMPT], total_metric_calls=2)
    result = optimize_comparison(c, dataset=dataset, run_id='pair-smoke', seed_prompt=seed,
                                budget=10, minibatch=2, iterations=1, replay_size=0, analyze=False,
                                optimizer=optimizer, runner=lambda *a, **kw: yes(), reflection_lm=lambda x: '')
    assert result['seed']['precision'] == .5
    assert result['seed']['balanced_accuracy'] == .5
    assert read_json(c.paths.work_dir / 'comparison_optimization/runs/pair-smoke/provenance_manifest.json')['analysis_protocol'] == 'binary-evidence-audit-v1'


def test_pair_preparation_preserves_split_and_marks_unobserved_fallback(tmp_path, monkeypatch):
    from study_matcher import pairwise_dataset as module
    source, sweep, dest = tmp_path / 'source', tmp_path / 'sweep', tmp_path / 'pairs'
    originals = {}
    for split in ['train', 'validation']:
        originals[split] = []
        for positive in [True, False]:
            row = example(split, positive, split + str(positive))
            study = row['input'].pop('candidate_study')
            row['input']['candidate_studies'] = [study]
            candidate = row['provenance']['candidate_source_study_id']
            row['provenance']['aliases'] = {candidate: 'S1'}
            originals[split].append(row)
    manifest = {'schema_version': 'original', 'excluded_study_ids': ['reserved']}
    write_json(source / 'manifest.json', manifest)
    monkeypatch.setattr(module, 'load_comparison_dataset', lambda path: (manifest, originals))
    write_json(sweep / 'run_manifest.json', {'query_count': 2000, 'prediction_count': 2000})
    write_json(sweep / 'provenance_manifest.json', {'execution': {'comparison_mode': 'pairwise'}})
    # One observed positive plus unobserved fallbacks exercises mixed manifest outcomes.
    traces = [{'query_id': r['query_id'], 'provenance': {'events': []}}
              for rows in originals.values() for r in rows]
    observed = originals['train'][0]
    evidence = packet()
    evidence['candidate_study']['study_id'] = observed['source_study_id']
    traces[0]['provenance']['events'] = [{'event_type': 'tool_execution', 'sequence': 1,
        'details': {'tool': 'verify_candidate_study', 'input': evidence, 'result': yes()}}]
    write_jsonl(sweep / 'traces.jsonl', traces)
    module.prepare_pairwise_dataset(source, sweep, dest)
    _, splits = module.load_pairwise_dataset(dest)
    assert [len(splits[s]) for s in ['train', 'validation']] == [2, 2]
    assert splits['train'][0]['provenance']['origin'] == 'observed_sweep_verification'
    assert splits['train'][0]['provenance']['training_sweep_outcome'] == 'correct'
    assert all(r['provenance']['training_sweep_outcome'] is None for r in splits['validation'])
    assert read_json(dest / 'manifest.json')['splits']['train']['training_sweep_outcomes'] == {'correct': 1, 'unobserved': 1}
    row = splits['train'][0]
    row['provenance']['candidate_source_study_id'] = 'wrong-source'
    write_jsonl(dest / 'train.jsonl', splits['train'])
    meta = read_json(dest / 'manifest.json')
    meta['files']['train.jsonl'] = sha256_file(dest / 'train.jsonl')
    write_json(dest / 'manifest.json', meta)
    with pytest.raises(ValueError, match='membership'):
        module.load_pairwise_dataset(dest)


def test_citation_rejection_is_technical_feedback_and_preserves_raw_output(tmp_path):
    c = replace(_config(tmp_path), agent=replace(_config(tmp_path).agent, provider='openai_compatible', comparison_mode='pairwise'))
    bad = {**yes(), 'evidence_publication_ids': ['S1']}
    model = ScriptedToolModel(responses=[AIMessage(content='', tool_calls=[
        {'name': 'StudyVerification', 'args': bad, 'id': 'bad-citation', 'type': 'tool_call'}])])
    evaluator = PairwiseEvaluator(c, tmp_path / 'checks', model=model)
    score, feedback = evaluator(PAIRWISE_PROMPT, example())
    assert score == -1
    assert feedback['outcome'] == 'invalid_output'
    assert feedback['errors'] == ['citation_outside_candidate_evidence']
    assert feedback['output'] == bad
    assert feedback['technical_diagnostics']['citation_violations'][0]['outside_ids'] == ['S1']
    assert feedback['reference_same_study'] is True
    assert 'reference_best_study_id' not in feedback
    rejected = [e['details'] for e in evaluator.records[0]['trace_events'] if e.get('details', {}).get('rejected_output')]
    assert rejected[0]['rejected_output'] == bad
    # Rejecting a bad answer does not expose that answer as an accepted tool result.
    assert rejected[0]['result']['error_type'] == 'comparison_undisclosed_evidence'
    assert 'same_study' not in rejected[0]['result']


def test_training_reference_is_not_a_deployable_instruction():
    from study_matcher.comparison_feedback import deployment_gaps
    assert deployment_gaps('Read reference_same_study to decide whether to say yes.')


def test_binary_real_gepa_acceptance_and_validation_use_only_standalone_prompt(tmp_path):
    c = _config(tmp_path)
    c = replace(c, prompt_optimization=replace(c.prompt_optimization, reflection_model='fake'))
    dataset = tmp_path / 'pairs'
    for split in ['train', 'validation']:
        write_jsonl(dataset / f'{split}.jsonl', [example(split, True, split+'yes'), example(split, False, split+'no')])
    write_json(dataset / 'manifest.json', {'schema_version': 'binary-study-pairs-v1', 'excluded_study_ids': [],
        'files': {f'{s}.jsonl': sha256_file(dataset / f'{s}.jsonl') for s in ['train', 'validation']},
        'splits': {s: {'studies': 2} for s in ['train', 'validation']}})
    seed = tmp_path / 'seed.txt'; seed.write_text(PAIRWISE_PROMPT)
    _, splits = load_pairwise_dataset(dataset)
    # Give each fixed packet a distinct neutral input so the fake task can look up labels.
    labels = {}
    for split, rows in splits.items():
        for row in rows:
            row['input']['identity_question'] = row['query_id']
            row['packet_sha256'] = sha256_text(canonical_json(row['input']))
            labels[canonical_json(row['input'])] = row['expected_same_study']
        write_jsonl(dataset / f'{split}.jsonl', rows)
    meta = read_json(dataset / 'manifest.json')
    meta['files'] = {f'{s}.jsonl': sha256_file(dataset / f'{s}.jsonl') for s in splits}
    write_json(dataset / 'manifest.json', meta)
    suffix = 'Inspect study procedures before treating reporting differences as contradictions.'
    requests = []
    def reflect(request):
        requests.append(request)
        return json.dumps(dict(failure_pattern='Missed positive pairs', proposed_change='Inspect procedure evidence',
            expected_effect='Higher recall', regression_risk='False positives', preserve='Specific identity checks',
            prompt=PAIRWISE_PROMPT + '\n' + suffix))
    def runner(config, packet, *, prompt, **kwargs):
        if suffix in prompt and labels[canonical_json(packet)]:
            return yes()
        return dict(same_study=False, insufficient_evidence=True, rationale='Unconfirmed identity.',
                    supporting_evidence=[], conflicting_evidence=[], evidence_publication_ids=[])
    result = optimize_comparison(c, dataset=dataset, run_id='real-binary', seed_prompt=seed,
        budget=20, minibatch=2, iterations=1, replay_size=0, analyze=False,
        runner=runner, reflection_lm=reflect)
    assert result['seed']['valid_decision_accuracy'] == .5
    assert result['best']['valid_decision_accuracy'] == 1
    assert requests and 'StudyVerification' in requests[0]
    assert 'CandidateComparison' not in requests[0]
    assert 'reference_best_study_id' not in requests[0]
    assert 'reference_same_study' in requests[0]


def test_analyst_receives_only_current_parent_training_evidence(tmp_path):
    from study_matcher.comparison_feedback import serve_read_requests
    c = _config(tmp_path)
    ev = PairwiseEvaluator(c, tmp_path / 'records', runner=lambda *a, **kw: yes())
    for split, marker, text in [('train', 'CURRENT_TRAIN_ONLY', PAIRWISE_PROMPT),
                                 ('validation', 'VALIDATION_MUST_NOT_APPEAR', PAIRWISE_PROMPT),
                                 ('reserved', 'RESERVED_MUST_NOT_APPEAR', PAIRWISE_PROMPT),
                                 ('train', 'OLD_PARENT_MUST_NOT_APPEAR', PAIRWISE_PROMPT+'\nOld parent.')]:
        row = example(split, True, marker)
        row['input']['query_publication']['title'] = marker
        ev(text, row)
    requests = []
    def analyst(request):
        requests.append(request)
        messages = json.loads(request)
        if len(requests) == 1:
            return json.dumps({'action': 'read', 'requests': [
                {'case': 'E1', 'section': 'reference', 'offset': 0},
                {'case': 'E2', 'section': 'input', 'offset': 0}]})
        return json.dumps({'action': 'finish', 'assessments': [
            {'case': 'E1', 'observation': 'Correct yes', 'alternative_explanation': 'Source labels may be imperfect',
             'uncertainty': 'No clinical adjudication', 'candidate_ids': ['S1']}],
             'recommendation': None, 'no_change_reason': 'No failure observed for this parent', 'uncertainties': []})
    result = TaskEvidenceAnalyst(analyst, ev).analyze(PAIRWISE_PROMPT, 1, PAIRWISE_OBJECTIVE)
    combined = '\n'.join(requests)
    assert result['observed_cases'] == 1
    assert 'CURRENT_TRAIN_ONLY' in combined
    assert all(marker not in combined for marker in ['VALIDATION_MUST_NOT_APPEAR', 'RESERVED_MUST_NOT_APPEAR', 'OLD_PARENT_MUST_NOT_APPEAR'])
    assert 'reference_best_study_id' not in combined
    assert result['request_failures'][0]['error'].find('Unavailable training case') >= 0
    reference_reads = [r for r in result['read_coverage'] if r['section'] == 'reference']
    assert len(reference_reads) == 1


def test_citation_fix_can_reach_reflector_without_clinical_recommendation(tmp_path):
    c = _config(tmp_path)
    bad = {**yes(), 'evidence_publication_ids': ['S1']}
    ev = PairwiseEvaluator(c, tmp_path / 'audit', runner=lambda config, packet, **kw:
        bad if packet['query_publication'].get('title') == 'Citation failure' else yes())
    failure = example(suffix='failure')
    failure['input']['query_publication']['title'] = 'Citation failure'
    _, feedback = ev(PAIRWISE_PROMPT, failure)
    ev(PAIRWISE_PROMPT, example(suffix='success'))
    def analyst(request):
        base = json.loads(request)[0]['content']
        cases = json.loads(base.split('CASES\n', 1)[1].split('\nSTARTING EXCERPTS', 1)[0])
        fail = next(k for k, r in cases.items() if r['outcome'] == 'invalid_output')
        success = next(k for k, r in cases.items() if r['outcome'] == 'correct')
        return json.dumps({'action': 'finish', 'assessments': [
            {'case': k, 'observation': 'Citation ownership error' if k == fail else 'Valid cited output',
             'alternative_explanation': 'Clinical decision may still be correct', 'uncertainty': 'No clinical adjudication',
             'candidate_ids': ['S1']} for k in cases],
            'recommendation': {'cases': [fail], 'reason': 'Output cites a study identifier',
                'change': 'Cite only publication identifiers supplied in the evidence, never the candidate study identifier.',
                'test': 'Check valid citations without changing clinical identity decisions.'},
            'control_comparison': {'failure_case': fail, 'success_case': success,
                'observed_difference': 'The successful output cites visible publications', 'preserve': 'Identity decision'},
            'no_change_reason': '', 'uncertainties': ['No claim about clinical correctness']})
    requests = []
    def reflect(request):
        requests.append(request)
        return json.dumps(dict(failure_pattern='Citation ownership', proposed_change='Use publication IDs',
            expected_effect='Valid citations', regression_risk='None assessed clinically', preserve='Identity reasoning', prompt=PAIRWISE_PROMPT))
    ComparisonReflection(reflect, ev, analyst=analyst).reflect(
        {'current_candidate': PAIRWISE_PROMPT}, {'current_candidate': [feedback]}, ['current_candidate'])
    report = read_json(tmp_path / 'audit/analysis/001.json')['result']
    assert report['status'] == 'complete'
    assert report['investigation_complete'] is True
    assert report['actionable_findings'] == 1
    forwarded = json.loads(requests[0].split('OPTIONAL TRAINING ANALYSIS\n', 1)[1].split('\nTRAINING FEEDBACK', 1)[0])
    assert len(forwarded['analysis']['findings']) == 1
    assert forwarded['analysis']['findings'][0]['kind'] == 'technical'
    assert 'recommendation' not in forwarded['analysis']
