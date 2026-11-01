from copy import deepcopy
from pathlib import Path

import pytest

from study_matcher.io import read_jsonl, read_json, write_jsonl
from study_matcher.pairwise_reconstruction import prepare_reconstructed_pairs
from study_matcher.pairwise_failure_training import prepare_failure_training_pairs
from study_matcher.pairwise_dataset import load_pairwise_dataset
from test_pairwise_reconstruction import fixture_sources


def sources_with_successes(tmp_path):
    sample, run, previous = fixture_sources(tmp_path)
    queries = list(read_jsonl(sample/'benchmark_queries.jsonl'))
    pubs = {r['publication_id']:r for r in read_jsonl(sample/'publication_profiles.jsonl')}
    write_jsonl(run/'predictions.jsonl', [{'query_id':q['query_id'],'status':'completed'} for q in queries])
    calls = list(read_jsonl(run/'pair_verifications.jsonl'))
    for q in queries:
        if q['query_id'] in {'q0','q21','q2','q22'}:
            continue
        positive=q['expected_decision']=='match_existing'
        sid=q['source_study_id'] if positive else 'study:4'
        companion='companion:'+sid.split(':')[-1]
        calls.append({'query_id':q['query_id'],'source_study_id':q['source_study_id'],'sequence':2,
            'expected_same_study':positive,'outcome':'correct','output':{},
            'input':{'identity_question':'Same study?', 'query_publication':pubs[q['query_publication_id']],
                     'candidate_study':{'study_id':sid,'publications':[pubs[companion]]},
                     'targeted_full_text_evidence':{}}})
    write_jsonl(run/'pair_verifications.jsonl',calls)
    traces=[]
    for q in queries:
        traces.append({'query_id':q['query_id'],'provenance':{'events':[
            {'sequence':c['sequence'],'event_type':'tool_execution','details':{
                'tool':'verify_candidate_study','input':c['input'],'model_input_compaction':None}}
            for c in calls if c['query_id']==q['query_id']]}})
    write_jsonl(run/'traces.jsonl',traces)
    v2=tmp_path/'v2'
    prepare_reconstructed_pairs(sample,run,previous,v2,size=20)
    return sample,run,v2


def test_all_comparison_failures_enter_development_without_changing_evidence(tmp_path):
    sample,run,v2=sources_with_successes(tmp_path)
    output=tmp_path/'v3'
    manifest=prepare_failure_training_pairs(sample,run,v2,output,size=20)
    _,splits=load_pairwise_dataset(output)
    assert [len(splits[s]) for s in ['train','validation']]==[16,4]
    assert manifest['selection']['comparison_failure_studies']==2
    assert manifest['selection']['successful_controls']==18
    assert manifest['selection']['exact_trace_receipts']==20
    assert manifest['excluded_study_ids']==[]
    assert not (output/'reserved.jsonl').exists()
    prior={r['query_id']:r for r in read_jsonl(v2/'reserved.jsonl')}
    required=[]
    sources=[]
    for split,rows in splits.items():
        assert sum(r['expected_same_study'] for r in rows)*2==len(rows)
        for row in rows:
            sources.append(row['source_study_id'])
            if row['provenance']['mining_rule']=='comparison_failure_required':
                required.append(row['query_id'])
                assert row['packet_sha256']==prior[row['query_id']]['packet_sha256']
            else:
                assert row['provenance']['historical_call_outcome']=='correct'
                assert row['provenance']['source_outcome']=='correct'
    assert set(required)=={'q0','q21'}
    assert len(set(sources))==20
    with pytest.raises(ValueError,match='already exists'):
        prepare_failure_training_pairs(sample,run,v2,output,size=20)
    # Every auxiliary mining record is frozen too, not just task packet files.
    with (output/'mining_records.jsonl').open('a') as f:f.write('\n')
    with pytest.raises(ValueError,match='artifact hash mismatch'):
        load_pairwise_dataset(output)


def test_refuses_recorded_evidence_compaction(tmp_path):
    sample,run,v2=sources_with_successes(tmp_path)
    traces=list(read_jsonl(run/'traces.jsonl'))
    event=next(t for t in traces if t['query_id']=='q0')['provenance']['events'][0]
    event['details']['model_input_compaction']={'estimated_tokens_before':100,'estimated_tokens_after':50}
    write_jsonl(run/'traces.jsonl',traces)
    with pytest.raises(ValueError,match='uncompacted'):
        prepare_failure_training_pairs(sample,run,v2,tmp_path/'bad-v3',size=20)
