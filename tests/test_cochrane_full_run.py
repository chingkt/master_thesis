import gzip
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import threading
import time
import pytest
from study_matcher.cochrane_full_run import MetricTotals, RunLedger, atomic_gzip_json, export_and_report
from study_matcher.metrics import evaluate_predictions
from study_matcher.execution_capture import recording_case,finish_case,replay_completed_case

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('cochrane_full_cli',ROOT/'scripts/run_cochrane_full_evaluation.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_streaming_metrics_match_existing_scoring_on_wrong_ids_false_matches_and_failures():
    queries=[];results=[]
    for i,(expected,status,decision) in enumerate([
        ('match_existing','completed',{'decision':'match_existing','matched_study_id':'s'}),
        ('match_existing','completed',{'decision':'match_existing','matched_study_id':'wrong'}),
        ('match_existing','completed',{'decision':'create_new'}),
        ('create_new','completed',{'decision':'create_new'}),
        ('create_new','completed',{'decision':'match_existing','matched_study_id':'s'}),
        ('match_existing','run_failed',None),('create_new','run_failed',None)]):
        queries.append({'query_id':str(i),'expected_decision':expected,'expected_study_id':'s' if expected=='match_existing' else None})
        results.append({'query_id':str(i),'status':status,'decision':decision,'latency_seconds':1,
            'token_usage':{'input_tokens':2},'token_accounting':{'usage_complete':True},'tool_usage':{}})
    totals=MetricTotals()
    for q,r in zip(queries,results):totals.add(q,r)
    actual=totals.summary(bootstrap=0);expected=evaluate_predictions(queries,results)
    for key,value in expected.items():assert actual[key]==pytest.approx(value),key
    assert actual['mean_utility']==pytest.approx(-2/7)
    assert totals.summary(bootstrap=200,seed=1)==totals.summary(bootstrap=200,seed=1)


def test_bounded_executor_never_exceeds_selected_worker_count_and_does_not_accumulate_results():
    lock=threading.Lock();active=peak=0
    def work(item):
        nonlocal active,peak
        with lock:active+=1;peak=max(peak,active)
        time.sleep(.003)
        with lock:active-=1
        return item*2
    assert sorted(m.bounded_results(range(20),work,2,lambda:None))==[(i,i*2) for i in range(20)]
    assert peak==2


def test_full_scope_cannot_silently_exclude_queries():
    queries=[{'query_id':str(i),'expected_decision':'match_existing' if i%2 else 'create_new'} for i in range(10)]
    assert m.choose_scope(queries,None,set())==queries
    with pytest.raises(ValueError):m.choose_scope(queries,None,{'1'})
    scope=m.choose_scope(queries,2,{'0','1'})
    assert len(scope)==2 and not {r['query_id'] for r in scope}&{'0','1'}
    assert {r['expected_decision'] for r in scope}=={'create_new','match_existing'}


def test_rq3_sample_preserves_proportions_and_study_selection():
    from collections import Counter

    queries = [
        {'query_id': str(i), 'source_study_id': str(i),
         'expected_decision': 'match_existing' if i < 24 else 'create_new',
         'category_ids': ['A', 'B'] if i % 2 else ['A']}
        for i in range(100)
    ]
    selected = m.rq3_sample(queries, 25)
    assert Counter(q['expected_decision'] for q in selected) == {
        'match_existing': 6, 'create_new': 19,
    }
    assert {q['query_id'] for q in selected} == {
        q['query_id'] for q in m.rq3_sample(list(reversed(queries)), 25)
    }


def test_completed_raw_case_replays_and_lossless_exports_keep_full_evidence(tmp_path):
    query={'query_id':'q','query_publication_id':'p','source_study_id':'s','category_ids':['cancer'],
           'expected_decision':'create_new','expected_study_id':None}
    identity={'run_id':'unit','query_id':'q'}
    raw={'status':'completed','decision':{'decision':'create_new'},'error':None,'latency_seconds':1.,
         'tool_usage':{},'provenance':{'long_evidence':'clinical evidence '*10000}}
    with recording_case(tmp_path,identity) as capture:result=finish_case(capture,raw)
    assert replay_completed_case(tmp_path,identity)==result
    ledger=RunLedger(tmp_path)
    receipt=Path(result['measurement']['event_journal']).with_name('completed.json')
    ledger.record(query,result,receipt,pdf_available=False,prior_prepared=False)
    with pytest.raises(sqlite3.IntegrityError):ledger.record(query,result,receipt,pdf_available=False,prior_prepared=False)
    relative=Path('diagnostics/case.json.gz')
    atomic_gzip_json(tmp_path/relative,{'index':{},'retrieval':{},'diagnosis':{'outcome':'correct','primary_cause':None}})
    ledger.cx.execute('UPDATE cases SET diagnosis=?',(str(relative),));ledger.cx.commit()
    class Guard:
        def check(self):pass
    summary=export_and_report(ledger,{'q':query},Guard(),bootstrap=0)
    assert summary['groups']['all']['exact_outcome_accuracy']==1
    with gzip.open(tmp_path/'predictions.jsonl.gz','rt') as f:saved=json.loads(f.readline())
    assert saved['provenance']==raw['provenance']
    assert saved['measurement']==result['measurement']
    assert ledger.ids()=={'q'}
    ledger.cx.close()


def test_diagnostic_adapter_recognizes_the_incoming_publication_as_a_valid_citation(monkeypatch):
    from types import SimpleNamespace
    import study_matcher.cochrane_full_run as module
    query={'query_id':'q','query_publication_id':'p','source_study_id':'s',
           'expected_decision':'create_new','expected_study_id':None}
    result={'status':'completed','decision':{'decision':'create_new','evidence_publication_ids':['p']},
            'provenance':{'events':[]},'tool_usage':{}}
    store=SimpleNamespace(studies={'s':{'publication_ids':['p']}},publications={'p':{'publication_id':'p'}})
    config=SimpleNamespace(agent=SimpleNamespace(max_search_depth=50),
        failure_analysis=SimpleNamespace(audit_top_k=100,manual_review_all_failures=True))
    monkeypatch.setattr(module,'audit_index',lambda *a:[{'data_issues':[],'indexed_companion_ids':[]}])
    monkeypatch.setattr(module,'audit_retrieval',lambda *a,**kw:[{'target_rank':None,'ranked_candidates':[]}])
    diagnosis=module.diagnose_one(config,store,query,result)['diagnosis']
    assert diagnosis['evidence']['invalid_evidence_publication_ids']==[]
    assert 'invalid_evidence_reference' not in diagnosis['secondary_tags']


def test_qdrant_timeout_retries_and_terminal_audit_preserves_case_outcome(monkeypatch):
    import httpx
    from qdrant_client.http.exceptions import ResponseHandlingException
    import study_matcher.cochrane_full_run as module

    query = {'query_id': 'q', 'expected_decision': 'create_new', 'expected_study_id': None}
    result = {'status': 'completed', 'decision': {'decision': 'create_new'}}
    timeout = ResponseHandlingException(httpx.ReadTimeout('audit took too long'))
    completed = {'index': {}, 'retrieval': {}, 'diagnosis': {'outcome': 'correct'}}
    waits = []
    monkeypatch.setattr(module.time, 'sleep', waits.append)
    responses = iter([timeout, completed, timeout, timeout, timeout, ValueError('bad input')])

    def diagnose(*args, **kwargs):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(module, 'diagnose_one', diagnose)
    transient = module.diagnose_with_retries(None, None, query, result, lambda: None)
    assert transient['diagnosis']['audit_timeouts'] == [
        {'attempt': 1, 'error_type': 'ResponseHandlingException'},
    ]
    exhausted = module.diagnose_with_retries(None, None, query, result, lambda: None)
    assert exhausted['diagnosis']['status'] == 'unavailable_timeout'
    assert exhausted['diagnosis']['outcome'] == 'correct'
    assert exhausted['diagnosis']['primary_cause'] is None
    assert exhausted['retrieval']['query_id'] == 'q'
    assert [row['attempt'] for row in exhausted['diagnosis']['audit_timeouts']] == [1, 2, 3]
    assert waits == [1, 1, 2]
    with pytest.raises(ValueError, match='bad input'):
        module.diagnose_with_retries(None, None, query, result, lambda: None)


def test_targeted_audit_uses_observed_disclosure_and_preserves_failure_diagnosis(monkeypatch):
    from types import SimpleNamespace
    import study_matcher.cochrane_full_run as module

    query = {'query_id': 'q', 'query_publication_id': 'p', 'source_study_id': 's',
             'expected_decision': 'match_existing', 'expected_study_id': 's'}
    result = {'status': 'completed', 'decision': {'decision': 'create_new'}, 'tool_usage': {}}
    store = SimpleNamespace(studies={'s': {'publication_ids': ['p']}}, publications={'p': {'publication_id': 'p'}})
    config = SimpleNamespace(agent=SimpleNamespace(max_search_depth=50),
        failure_analysis=SimpleNamespace(audit_top_k=100, manual_review_all_failures=True))
    monkeypatch.setattr(module, 'audit_index', lambda *args: [{'data_issues': []}])
    calls = []

    def audit(*args, audit_top_k):
        calls.append(audit_top_k)
        return [{'target_rank': 61, 'ranked_candidates': []}]

    monkeypatch.setattr(module, 'audit_retrieval', audit)
    assert module.diagnose_one(config, store, query, result, targeted=True)['diagnosis']['subtype'] == 'target_outside_tool_limit'
    result['provenance'] = {'events': [{'event_type': 'tool_execution',
        'details': {'tool': 'search_semantic_candidates', 'result': [{'study_id': 's'}]}}]}
    seen = module.diagnose_one(config, store, query, result, targeted=True)
    assert seen['diagnosis']['subtype'] == 'target_not_inspected'
    assert seen['diagnosis']['evidence']['target_rank'] is None
    assert seen['diagnosis']['retrieval_audit_status'] == 'skipped_target_disclosed'
    correct = module.diagnose_one(config, store, {**query, 'expected_decision': 'create_new'}, result, targeted=True)
    assert correct['diagnosis']['retrieval_audit_status'] == 'skipped_correct'
    assert calls == [100]


def test_runtime_accounting_sums_resumes_without_counting_commute_downtime():
    from study_matcher.cochrane_full_run import session_timing
    history=[{'event':'session_started','session_id':'old','started_utc':'2026-11-25T01:00:00+00:00'},
             {'event':'session_finished','session_id':'old','wall_seconds':60},
             {'event':'session_started','session_id':'current','started_utc':'2026-11-25T02:00:00+00:00'}]
    timing=session_timing(history,'current',30,'2026-11-25T02:00:00+00:00','2026-11-25T02:00:30+00:00')
    assert timing['cumulative_active_seconds']==90
    assert timing['elapsed_including_pauses_seconds']==3630
    assert timing['history_complete']
    assert not session_timing(history[:1],'current',30,'2026-11-25T02:00:00+00:00','2026-11-25T02:00:30+00:00')['history_complete']


def test_total_usage_includes_abandoned_requests_without_double_counting_model_usage(tmp_path):
    from study_matcher.cochrane_full_run import all_attempt_wire_usage
    path=tmp_path/'raw_capture/cases/q/attempt'
    path.mkdir(parents=True)
    rows=[{'kind':'http','event':'operation_started'},
          {'kind':'http','event':'operation_response','actor':'manager','status_code':200,
           'usage':{'input_tokens':10,'output_tokens':2,'total_tokens':12}},
          {'kind':'model','event':'operation_response','actor':'manager',
           'usage':{'input_tokens':10,'output_tokens':2,'total_tokens':12}},
          {'kind':'http','event':'operation_started'}]
    (path/'events.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    result=all_attempt_wire_usage(tmp_path)
    assert result['known_token_totals']['total_tokens']==12
    assert result['wire_requests_started']==2 and result['wire_responses']==1
    assert result['requests_without_saved_response']==1
    assert result['abandoned_capture_attempts']==1
    assert not result['usage_complete']


def test_receipt_survives_process_exit_before_ledger_record(tmp_path):
    import os
    import subprocess

    env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src')}
    child = subprocess.run([sys.executable, '-c', '''
import os
from pathlib import Path
import sys
from study_matcher.execution_capture import recording_case, finish_case

with recording_case(Path(sys.argv[1]), {"run_id": "test", "query_id": "q"}) as capture:
    finish_case(capture, {"status": "completed"})
    os._exit(77)
''', str(tmp_path)], env=env, check=False)
    assert child.returncode == 77
    assert replay_completed_case(tmp_path, {'run_id': 'test', 'query_id': 'q'})['status'] == 'completed'
    from study_matcher.execution_capture import CaptureError
    with pytest.raises(CaptureError, match='identity changed'):
        replay_completed_case(tmp_path, {'run_id': 'different', 'query_id': 'q'})


def test_resume_preserves_torn_log_and_rejects_unrelated_plan_change(tmp_path):
    from study_matcher.io import read_append_log, repair_append_log, write_json

    log = tmp_path / 'sessions.jsonl'
    log.write_bytes(b'{"ok":true}\n{"partial"')
    assert list(read_append_log(log)) == [{'ok': True}]
    repair_append_log(log)
    assert log.read_bytes() == b'{"ok":true}\n'
    assert next(tmp_path.glob('sessions.jsonl.torn-*')).read_bytes() == b'{"partial"'

    path = tmp_path / 'plan.json'
    previous = {'query_ids': ['q'], 'source_hashes': {**m.PRE_DURABILITY_HASHES, 'agent.py': 'same'}}
    write_json(path, previous)
    new_hashes = {name: 'new' for name in m.PRE_DURABILITY_HASHES}
    current = {**previous, 'source_hashes': {**previous['source_hashes'], **new_hashes}}
    with pytest.raises(ValueError, match='identity mismatch'):
        m.persist_plan(path, {**current, 'query_ids': ['other']}, durability_upgrade=True)
    with pytest.raises(ValueError, match='identity mismatch'):
        m.persist_plan(path, current)
    m.persist_plan(path, current, durability_upgrade=True)
    assert json.loads(path.read_text()) == current
    assert json.loads(next(tmp_path.glob('plan-before-durability-*')).read_text()) == previous


def test_timeout_upgrade_cannot_change_frozen_prompts(tmp_path):
    from study_matcher.io import write_json

    path = tmp_path / 'plan.json'
    previous = {'prompts': {'main': 'frozen'}, 'source_hashes': m.PRE_TIMEOUT_HASHES}
    write_json(path, previous)
    current = {**previous, 'source_hashes': dict.fromkeys(m.PRE_TIMEOUT_HASHES, 'updated')}
    with pytest.raises(ValueError, match='identity mismatch'):
        m.persist_plan(path, {**current, 'prompts': {'main': 'changed'}}, timeout_upgrade=True)
    m.persist_plan(path, current, timeout_upgrade=True)
    assert json.loads(path.read_text()) == current
    assert json.loads(next(tmp_path.glob('plan-before-timeout-*')).read_text()) == previous


def test_worker_upgrade_preserves_frozen_cases_and_configuration(tmp_path):
    from study_matcher.io import write_json

    path = tmp_path / 'plan.json'
    previous = {'query_ids': ['q'], 'partition': {'part': 1}, 'worker_ceiling': 3,
                'source_hashes': {**m.PRE_WORKER_HASHES, 'matcher.py': 'fixed'}}
    write_json(path, previous)
    current = {**previous, 'worker_ceiling': 4,
               'source_hashes': {**dict.fromkeys(m.PRE_WORKER_HASHES, 'updated'), 'matcher.py': 'fixed'}}
    with pytest.raises(ValueError, match='identity mismatch'):
        m.persist_plan(path, {**current, 'query_ids': ['other']}, worker_upgrade=True)
    m.persist_plan(path, current, worker_upgrade=True)
    assert json.loads(path.read_text()) == current
    assert json.loads(next(tmp_path.glob('plan-before-workers-*')).read_text()) == previous
