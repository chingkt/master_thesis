from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

from study_matcher.frozen_pair_evaluation import partition_queries,write_immutable,StoredOnly
from study_matcher.io import write_jsonl


def fixture_rows():
    queries=[{'query_id':f'q{i}','source_study_id':f's{i}','expected_decision':
        'match_existing' if i%2 else 'create_new'} for i in range(4)]
    diagnoses=[{'query_id':q['query_id'],'outcome':'wrong_study_assignment' if i==0 else 'correct',
        'primary_cause':'comparison_failure' if i==0 else None} for i,q in enumerate(queries)]
    return queries,queries[:1],queries[1:2],diagnoses


def test_partition_preserves_failures_and_exposes_remaining_control_bias():
    result=partition_queries(*fixture_rows())
    assert result['groups']['all']==['q0','q1','q2','q3']
    assert result['groups']['remaining']==['q2','q3']
    assert result['composition']['remaining']['historical_failures']==0
    assert result['composition']['train']['historical_failures']==1


def test_missing_failure_is_rejected():
    queries,_,_,diagnoses=fixture_rows()
    with pytest.raises(ValueError,match='omitted'):
        partition_queries(queries,queries[1:2],queries[2:3],diagnoses)


def test_query_and_study_overlaps_or_changed_labels_are_rejected():
    queries,train,validation,diagnoses=fixture_rows()
    with pytest.raises(ValueError,match='overlapping'):
        partition_queries(queries,train,train,diagnoses)
    wrong=deepcopy(validation);wrong[0]['expected_decision']='changed'
    with pytest.raises(ValueError,match='differs'):
        partition_queries(queries,train,wrong,diagnoses)
    duplicate=deepcopy(queries);duplicate[-1]['source_study_id']='s0'
    with pytest.raises(ValueError,match='source-study'):
        partition_queries(duplicate,train,validation,diagnoses)


def test_frozen_artifact_cannot_be_rewritten(tmp_path):
    path=tmp_path/'prompt.txt'
    write_immutable(path,'exact prompt')
    write_immutable(path,'exact prompt')
    with pytest.raises(ValueError,match='Preserve'):
        write_immutable(path,'different prompt')
    assert path.read_text()=='exact prompt'


def test_stored_only_cannot_call_paid_embeddings():
    with pytest.raises(RuntimeError,match='blocked'):StoredOnly().embed_query('query')
    with pytest.raises(RuntimeError,match='blocked'):StoredOnly().embed_documents(['text'])


def launcher():
    path=Path(__file__).resolve().parents[1]/'scripts/evaluate_main_c8_c6.py'
    spec=importlib.util.spec_from_file_location('c8_c6_launcher',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def test_resume_checks_reject_mismatched_or_duplicate_predictions(tmp_path):
    module=launcher()
    write_jsonl(tmp_path/'predictions.jsonl',[{'query_id':'q1'}])
    write_jsonl(tmp_path/'traces.jsonl',[{'query_id':'q1'}])
    assert len(module.checked_predictions(tmp_path,{'q1','q2'},complete=False))==1
    with pytest.raises(ValueError,match='missing'):
        module.checked_predictions(tmp_path,{'q1','q2'},complete=True)
    write_jsonl(tmp_path/'traces.jsonl',[{'query_id':'other'}])
    with pytest.raises(ValueError,match='disagree'):
        module.checked_predictions(tmp_path,{'q1','q2'},complete=False)
    write_jsonl(tmp_path/'traces.jsonl',[{'query_id':'q1'},{'query_id':'q1'}])
    write_jsonl(tmp_path/'predictions.jsonl',[{'query_id':'q1'},{'query_id':'q1'}])
    with pytest.raises(ValueError,match='duplicate'):
        module.checked_predictions(tmp_path,{'q1'},complete=True)


def test_stratum_report_computes_accuracy_and_utility_tradeoff(tmp_path,monkeypatch):
    from types import SimpleNamespace
    module=launcher()
    queries,train,validation,diagnoses=fixture_rows()
    for q in queries:
        q['expected_study_id']=q['source_study_id'] if q['expected_decision']=='match_existing' else None
    sample=tmp_path/'sample';runs=tmp_path/'runs';experiment=tmp_path/'experiment'
    write_jsonl(sample/'benchmark_queries.jsonl',queries)
    monkeypatch.setattr(module.prep,'EXPERIMENT',experiment)
    monkeypatch.setattr(module.prep,'RUN_IDS',{'baseline':'base','c8':'new'})
    for arm,name in module.prep.RUN_IDS.items():
        predictions=[];dx=[]
        for i,q in enumerate(queries):
            decision=q['expected_decision'];study=q['expected_study_id'];cause=None
            if arm=='baseline' and i==0:decision='match_existing';study='wrong';cause='comparison_failure'
            if arm=='c8' and i==1:decision='create_new';study=None;cause='search_orchestration_failure'
            predictions.append({'query_id':q['query_id'],'status':'completed','decision':{'decision':decision,'matched_study_id':study}})
            dx.append({'query_id':q['query_id'],'primary_cause':cause})
        write_jsonl(runs/name/'predictions.jsonl',predictions)
        write_jsonl(runs/name/'traces.jsonl',predictions)
        write_jsonl(runs/name/'diagnostic_cases.jsonl',dx)
    plan={'scope':'Synthetic fixture only','lineage':partition_queries(queries,queries[:1],queries[1:2],diagnoses)}
    result=module.write_stratum_report(SimpleNamespace(sample_dir=sample,runs_dir=runs),plan)
    all_rows=result['strata']['all']
    assert all_rows['baseline_accuracy']==all_rows['c8_accuracy']==.75
    assert all_rows['baseline_utility']==.5 and all_rows['c8_utility']==.75
    assert (all_rows['fixes'],all_rows['regressions'])==(1,1)
    assert all_rows['fixed_categories']=={'comparison_failure':1}
    assert (experiment/'report.md').exists()
