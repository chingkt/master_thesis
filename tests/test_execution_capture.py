from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
import gzip
import json

import httpx
from openai import OpenAI
import pytest
from langchain_core.messages import AIMessage,HumanMessage

from study_matcher.execution_capture import (CapturingHttpClient,recording_case,model_call,finish_case,
    replay_completed_case,read_blob,normalized_usage,CaptureError)
from study_matcher.thesis_measurements import audit_run
from study_matcher.io import read_json,read_jsonl,write_jsonl


def wire_response(request,*,usage=True):
    return httpx.Response(200,json={'id':'response-test','object':'chat.completion','created':1,'model':'test-gemma',
        'choices':[{'index':0,'message':{'role':'assistant','content':'visible answer'},'finish_reason':'stop'}],
        **({'usage':{'prompt_tokens':12,'completion_tokens':3,'total_tokens':15,
            'completion_tokens_details':{'reasoning_tokens':1}}} if usage else {})},
        headers={'x-request-id':'request-test','set-cookie':'must-never-be-logged'})


def identity(query):
    return {'run_id':'run','query_id':query,'query_publication_id':query,'config_hash':'fixed','manager_sha256':'seed','comparison_sha256':'fixed'}


def invoke(client,actor='manager',text='synthetic'):
    request=SimpleNamespace(system_message=None,messages=[HumanMessage(content=text)],tools=[],
        tool_choice=None,model_settings={'temperature':0},response_format=None)
    def handler(request):
        response=client.chat.completions.create(model='test-gemma',messages=[{'role':'user','content':text}])
        message=AIMessage(content=response.choices[0].message.content,
            usage_metadata={'input_tokens':12,'output_tokens':3,'total_tokens':15})
        return SimpleNamespace(result=[message],structured_response=None)
    return model_call(actor,request,handler)


def completed(capture):
    return finish_case(capture,{'status':'completed','decision':{'decision':'create_new'},'token_usage':{},
        'latency_seconds':.01,'tool_usage':{},'error':None,'provenance':{}})


def test_wire_usage_and_exact_payloads_survive_concurrent_cases(tmp_path):
    directory=tmp_path/'run'
    http=CapturingHttpClient(transport=httpx.MockTransport(wire_response))
    client=OpenAI(api_key='not-a-real-key',base_url='http://unit.test/v1',http_client=http,max_retries=0)
    text='clinical evidence '*20000+' END OF LONG EVIDENCE'
    def worker(i):
        with recording_case(directory,identity('q'+str(i))) as capture:
            invoke(client,'manager' if i%2 else 'comparison_subagent',text+str(i))
            return {'query_id':'q'+str(i),**completed(capture)}
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(worker,range(4)))
    write_jsonl(directory/'predictions.jsonl',rows)
    audit=audit_run(directory,expected_ids={r['query_id'] for r in rows},require_complete=True)
    assert audit['physical_http_attempts']==4 and audit['model_operations']==4
    assert not audit['explicit_gaps']
    for row in rows:
        assert row['token_usage']['input_tokens']==12 # Not doubled by logical + HTTP recording.
        assert row['token_usage']['reasoning_output_tokens']==1
        assert replay_completed_case(directory,identity(row['query_id']))=={k:v for k,v in row.items() if k!='query_id'}
    raw=[json.loads(gzip.decompress(p.read_bytes())) for p in (directory/'raw_capture/blobs').rglob('*.gz')]
    assert any(isinstance(v,dict) and v.get('body',{}).get('messages',[{}])[0].get('content')==text+'0' for v in raw if isinstance(v.get('body'),dict))
    serialized=json.dumps(raw)
    assert 'must-never-be-logged' not in serialized and 'not-a-real-key' not in serialized
    client.close()


def test_sdk_retries_are_individually_recorded_and_unknown_usage_is_not_zero(tmp_path,monkeypatch):
    calls=[]
    def handler(request):
        calls.append(request)
        return httpx.Response(503,json={'error':'temporary'}) if len(calls)==1 else wire_response(request)
    client=OpenAI(api_key='test',base_url='http://unit.test/v1',max_retries=1,
        http_client=CapturingHttpClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(client,'_calculate_retry_timeout',lambda *a,**kw:0)
    directory=tmp_path/'run'
    with recording_case(directory,identity('q')) as capture:
        invoke(client)
        result=completed(capture)
    write_jsonl(directory/'predictions.jsonl',[{'query_id':'q',**result}])
    report=audit_run(directory,expected_ids={'q'},require_complete=True)
    assert report['physical_http_attempts']==2 and report['http_attempts_missing_usage']==1
    assert result['token_usage']['total_tokens']==15
    assert result['measurement']['token_accounting']['usage_complete'] is False
    client.close()


def test_failed_case_keeps_prior_model_tokens(tmp_path):
    client=OpenAI(api_key='test',base_url='http://unit.test/v1',max_retries=0,
        http_client=CapturingHttpClient(transport=httpx.MockTransport(wire_response)))
    with recording_case(tmp_path/'run',identity('q')) as capture:
        invoke(client)
        def fail(request):raise ValueError('schema failure after previous response')
        request=SimpleNamespace(system_message=None,messages=[],tools=[],tool_choice=None,model_settings={},response_format=None)
        with pytest.raises(ValueError):model_call('manager',request,fail)
        result=finish_case(capture,{'status':'run_failed','decision':None,'token_usage':{},'error':'failure','latency_seconds':.1})
    assert result['token_usage']['total_tokens']==15
    assert result['measurement']['token_accounting']['usage_complete'] is False
    assert any(r['event']=='operation_error' for r in read_jsonl(capture.path))
    client.close()


def test_missing_usage_and_corrupt_payload_are_explicit(tmp_path):
    assert normalized_usage({}) is None
    assert normalized_usage({'input_tokens':0,'output_tokens':0})['total_tokens']==0
    with recording_case(tmp_path/'run',identity('q')) as capture:
        ref=capture.blob({'evidence':'preserve'})
        path=capture.root/ref['path'];path.write_bytes(gzip.compress(b'{}'))
        with pytest.raises(ValueError,match='Corrupt'):read_blob(capture.root,ref)


def test_secret_values_redacted_from_bodies_not_just_headers(tmp_path,monkeypatch):
    secret='sk-or-v1-'+'a'*60
    monkeypatch.setenv('OPENROUTER_API_KEY',secret)
    with recording_case(tmp_path/'run',identity('q')) as capture:
        ref=capture.blob({'api_key':secret,'evidence':'safe title '+secret})
        value=read_blob(capture.root,ref)
        assert secret not in json.dumps(value) and value['evidence'].startswith('safe title')


def test_real_agent_failure_path_retains_messages_and_usage(tmp_path):
    from test_study_matcher import _config,_agent_inputs,ScriptedToolModel,StubVectorStore
    from study_matcher.agent import run_query
    config=_config(tmp_path)
    config=replace(config,agent=replace(config.agent,max_steps=2))
    query,studies,pubs=_agent_inputs()
    message=AIMessage(content='',tool_calls=[{'name':'search_semantic_candidates','args':{'top_k':5,'rationale':'inspect'},'id':'search','type':'tool_call'}],
        usage_metadata={'input_tokens':10,'output_tokens':2,'total_tokens':12})
    model=ScriptedToolModel(responses=[message,message,message])
    with recording_case(tmp_path/'run',identity('q')) as capture:
        result=finish_case(capture,run_query(config,query,studies,pubs,StubVectorStore(),model=model))
    assert result['status']=='run_failed'
    assert result['token_usage']['total_tokens']==24
    assert result['measurement']['token_accounting']['roles']['manager']['calls_with_usage']==2
    events=list(read_jsonl(capture.path))
    assert any(e.get('kind')=='tool' for e in events)


def test_missing_blob_causes_audit_to_fail(tmp_path):
    with recording_case(tmp_path/'run',identity('q')) as capture:result=completed(capture)
    write_jsonl(tmp_path/'run/predictions.jsonl',[{'query_id':'q',**result}])
    receipt=read_json(capture.directory/'completed.json')
    (capture.root/receipt['result']['path']).unlink()
    with pytest.raises(FileNotFoundError):audit_run(tmp_path/'run',expected_ids={'q'},require_complete=True)


def test_real_langchain_http_payload_and_binary_comparison_are_captured(tmp_path):
    from test_study_matcher import _config,_agent_inputs,StubVectorStore
    from study_matcher.agent import _SequentialToolCallChatOpenAI,run_query,execute_comparison
    from study_matcher.pairwise_contract import PAIRWISE_PROMPT
    def handler(request):
        body=json.loads(request.content)
        names={t['function']['name'] for t in body.get('tools',[])}
        if 'StudyVerification' in names:
            name='StudyVerification';args={'same_study':True,'insufficient_evidence':False,'rationale':'Distinctive supplied evidence',
                'supporting_evidence':['shared methodology'],'conflicting_evidence':[],'evidence_publication_ids':['pmid:companion']}
        else:
            name='CreateNewDecision';args={'decision':'create_new','reason_codes':['no_candidate'],'evidence_publication_ids':[]}
        return httpx.Response(200,json={'id':'chat-test','object':'chat.completion','created':1,'model':'test-gemma',
            'choices':[{'index':0,'message':{'role':'assistant','content':None,'tool_calls':[{'id':'decision','type':'function',
                'function':{'name':name,'arguments':json.dumps(args)}}]},'finish_reason':'tool_calls'}],
            'usage':{'prompt_tokens':12,'completion_tokens':3,'total_tokens':15}})
    model=_SequentialToolCallChatOpenAI(model='test-gemma',api_key='unit-test',base_url='http://unit.test/v1',
        http_client=CapturingHttpClient(transport=httpx.MockTransport(handler)),max_retries=0)
    config=_config(tmp_path)
    config=replace(config,agent=replace(config.agent,comparison_mode='pairwise'))
    query,studies,pubs=_agent_inputs()
    with recording_case(tmp_path/'run',identity('q')) as capture:
        response=execute_comparison(config,{'identity_question':'Same study?','query_publication':{'publication_id':'pmid:query'},
            'candidate_study':{'study_id':'study:candidate','publications':[{'publication_id':'pmid:companion'}]}},prompt=PAIRWISE_PROMPT,model=model)
        assert json.loads(response)['same_study'] is True
        result=finish_case(capture,run_query(config,query,studies,pubs,StubVectorStore(),model=model))
    assert result['status']=='completed'
    assert result['token_usage']['total_tokens']==30
    assert result['measurement']['token_accounting']['roles']['comparison_subagent']['known_token_totals']['total_tokens']==15
    write_jsonl(tmp_path/'run/predictions.jsonl',[{'query_id':'q',**result}])
    assert audit_run(tmp_path/'run',expected_ids={'q'},require_complete=True)['physical_http_attempts']==2


def test_thesis_exports_use_null_for_unavailable_optional_usage(tmp_path):
    from study_matcher.thesis_measurements import write_thesis_tables
    directory=tmp_path/'run'
    client=OpenAI(api_key='test',base_url='http://unit.test/v1',max_retries=0,
        http_client=CapturingHttpClient(transport=httpx.MockTransport(wire_response)))
    with recording_case(directory,identity('q')) as capture:
        invoke(client)
        result=completed(capture)
    write_jsonl(directory/'predictions.jsonl',[{'query_id':'q',**result}])
    write_jsonl(directory/'diagnostic_cases.jsonl',[{'query_id':'q','outcome':'correct','primary_cause':None}])
    sample=tmp_path/'sample'
    write_jsonl(sample/'benchmark_queries.jsonl',[{'query_id':'q','query_publication_id':'pub','source_study_id':'study',
        'expected_decision':'create_new','expected_study_id':None}])
    write_jsonl(sample/'publication_profiles.jsonl',[{'publication_id':'pub','abstract':'Available abstract'}])
    plan={'run_ids':{'baseline':'run'},'lineage':{'groups':{'train':['q'],'validation':[],'remaining':[],'historical_failures':[]}}}
    config=SimpleNamespace(sample_dir=sample,runs_dir=tmp_path)
    experiment=tmp_path/'experiment'
    summary=write_thesis_tables(config,plan,experiment)
    assert summary['baseline']['tokens']['cached_input_tokens']['observations']==0
    assert summary['baseline']['tokens']['total_tokens']['sum']==15
    row=next(read_jsonl(directory/'analysis_cases.jsonl'))
    assert row['cached_input_tokens'] is None
    assert row['known_cached_input_tokens']==0
    assert row['input_tokens']==12 and row['reference_decision']=='create_new'
    assert (directory/'analysis_cases.csv').exists()
    client.close()


def test_runner_reuses_completed_capture_when_main_output_was_interrupted(tmp_path,monkeypatch):
    from test_study_matcher import _config,_agent_inputs,StubVectorStore
    from study_matcher.runner import run_sample
    import study_matcher.runner as runner
    config=_config(tmp_path)
    query,studies,pubs=_agent_inputs()
    write_jsonl(config.sample_dir/'publication_profiles.jsonl',pubs.values())
    write_jsonl(config.sample_dir/'study_profiles.jsonl',studies.values())
    write_jsonl(config.sample_dir/'benchmark_queries.jsonl',[{'query_id':'q','query_publication_id':query['publication_id'],
        'source_study_id':'study:source','expected_decision':'create_new','expected_study_id':None}])
    calls=[]
    def fake(*a,**kw):
        calls.append(True)
        return {'status':'completed','decision':{'decision':'create_new'},'error':None,'latency_seconds':.1,
            'tool_usage':{'search_calls':0,'comparison_agent_calls':0},'token_usage':{},'search_results':[],
            'provenance':{'events':[]}}
    monkeypatch.setattr(runner,'run_query',fake)
    run_sample(config,run_id='run',model=object(),vector_store=StubVectorStore(),capture_raw=True)
    directory=config.runs_dir/'run'
    (directory/'predictions.jsonl').unlink();(directory/'traces.jsonl').unlink()
    def forbid(*a,**kw):raise AssertionError('Durable completed case must not be re-evaluated')
    monkeypatch.setattr(runner,'run_query',forbid)
    run_sample(config,run_id='run',model=object(),vector_store=StubVectorStore(),capture_raw=True)
    assert len(calls)==1
    assert len(list(read_jsonl(directory/'predictions.jsonl')))==1
    with pytest.raises(ValueError,match='capture formats'):
        run_sample(config,run_id='run',model=object(),vector_store=StubVectorStore(),capture_raw=False)


def test_low_disk_blocks_the_next_network_call(tmp_path,monkeypatch):
    import study_matcher.execution_capture as module
    calls=[]
    client=OpenAI(api_key='test',base_url='http://unit.test/v1',max_retries=0,
        http_client=CapturingHttpClient(transport=httpx.MockTransport(lambda r:calls.append(r) or wire_response(r))))
    with recording_case(tmp_path/'run',identity('q')) as capture:
        monkeypatch.setattr(module.shutil,'disk_usage',lambda p:SimpleNamespace(free=2*1024*1024))
        with pytest.raises(CaptureError,match='before sending'):
            invoke(client)
    assert not calls
    client.close()


def test_standard_efficiency_report_excludes_unknown_usage_lower_bounds():
    from study_matcher.statistical_comparison import _number
    row={'token_usage':{'total_tokens':0},'measurement':{'token_accounting':{'roles':{
        'manager':{'calls_observed':1,'field_coverage':{'total_tokens':0}}}}}}
    assert _number(row,'token_usage','total_tokens') is None
    row['measurement']['token_accounting']['roles']['manager']['field_coverage']['total_tokens']=1
    assert _number(row,'token_usage','total_tokens')==0
    assert _number({'token_usage':{'total_tokens':15}},'token_usage','total_tokens')==15
