"""Exercise the real documentation tool and its agent integrations without API calls."""
import json
from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from study_matcher.agent import (QueryTrace, effective_manager_prompt,
    effective_comparison_prompt, execute_comparison, run_query)
from study_matcher.decision_guidelines import (
    create_guideline_reader, MAIN_AGENT_GUIDELINE_MAPPING,
    COMPARISON_AGENT_GUIDELINE_MAPPING,
    append_decision_guidelines,
)
from study_matcher.full_text_contract import COMPARISON_READER_SEED
from test_study_matcher import _config, _agent_inputs, RecordingToolModel, StubVectorStore
from test_pairwise_verification import packet, yes


def call(name, args, id):
    return AIMessage(content='', tool_calls=[{'name':name,'args':args,'id':id,'type':'tool_call'}])


def test_reader_allowlist_complete_content_hash_and_trace(tmp_path, monkeypatch):
    import study_matcher.decision_guidelines as module
    monkeypatch.setattr(module, 'GUIDELINES_ROOT', tmp_path)
    content = '# Guideline\nUnique clinical evidence ' + 'long example ' * 2000
    (tmp_path/'comparison_guidelines.md').write_text(content)
    trace=QueryTrace();reader=create_guideline_reader(role='comparison_subagent',trace=trace)
    result=json.loads(reader.invoke({'document_id':'comparison_guidelines'}))
    import hashlib
    assert result['content']==content
    assert result['sha256']==hashlib.sha256(content.encode()).hexdigest()
    assert result['status']=='available'
    (tmp_path/'comparison_guidelines.md').write_text('changed after invocation started')
    assert json.loads(reader.invoke({'document_id':'comparison_guidelines'}))==result
    assert json.loads(reader.invoke({'document_id':'search_guidelines'}))['status']=='unavailable'
    with pytest.raises(ValidationError):
        reader.invoke({'document_id':'../../.env'})
    event=next(e for e in trace.events if e['event_type']=='tool_execution')
    assert event['actor']=='comparison_subagent'
    assert event['details']['result']==result


def test_missing_document_and_role_boundaries(tmp_path,monkeypatch):
    import study_matcher.decision_guidelines as module
    monkeypatch.setattr(module,'GUIDELINES_ROOT',tmp_path)
    trace=QueryTrace();reader=create_guideline_reader(role='main_agent',trace=trace)
    assert json.loads(reader.invoke({'document_id':'search_guidelines'}))['status']=='unavailable'
    assert 'not assigned' in json.loads(reader.invoke({'document_id':'comparison_guidelines'}))['error']
    with pytest.raises(ValueError):create_guideline_reader(role='arbitrary',trace=trace)


def test_role_mapping_injection_is_idempotent(tmp_path):
    c=_config(tmp_path)
    c=replace(c,evidence=replace(c.evidence,full_text_owner='comparison'))
    main=append_decision_guidelines(effective_manager_prompt(c,'Main prompt'),role='main_agent')
    comp=append_decision_guidelines(effective_comparison_prompt(c,'Comparison prompt'),role='comparison_subagent')
    assert MAIN_AGENT_GUIDELINE_MAPPING in main
    assert COMPARISON_AGENT_GUIDELINE_MAPPING in comp
    assert append_decision_guidelines(main,role='main_agent')==main
    assert append_decision_guidelines(comp,role='comparison_subagent')==comp
    assert 'A biomedical' not in comp


def test_no_pdf_comparison_can_read_with_one_schema_attempt(tmp_path):
    c=_config(tmp_path)
    c=replace(c,agent=replace(c.agent,comparison_mode='pairwise',comparison_max_attempts=1),
              evidence=replace(c.evidence,full_text_enabled=False,full_text_owner='comparison'))
    model=RecordingToolModel(responses=[
        call('read_decision_guidelines',{'document_id':'comparison_guidelines'},'read'),
        call('StudyVerification',yes(),'final')])
    trace=QueryTrace()
    result=json.loads(execute_comparison(c,packet(),prompt=COMPARISON_READER_SEED,model=model,trace=trace))
    assert result==yes()
    assert trace.comparison_model_attempts==2
    assert trace.full_text_calls==0
    started=next(e for e in trace.events if e['event_type']=='comparison_started')
    assert COMPARISON_AGENT_GUIDELINE_MAPPING in started['details']['effective_prompt']
    assert 'read_decision_guidelines' in model.bound_tool_names
    assert 'read_full_text_evidence' not in model.bound_tool_names
    assert any(e['details'].get('tool')=='read_decision_guidelines' for e in trace.events)


def test_main_reader_is_registered_and_does_not_expose_pdf(tmp_path):
    c=_config(tmp_path)
    c=replace(c,evidence=replace(c.evidence,full_text_enabled=False,full_text_owner='comparison'))
    query,studies,pubs=_agent_inputs()
    model=RecordingToolModel(responses=[
        call('read_decision_guidelines',{'document_id':'search_guidelines'},'read'),
        call('CreateNewDecision',{'decision':'create_new','evidence_publication_ids':[],
                                'reason_codes':['no_supported_match']},'final')])
    result=run_query(c,query,studies,pubs,StubVectorStore(),model=model)
    assert result['status']=='completed'
    assert 'read_decision_guidelines' in model.bound_tool_names
    assert 'read_full_text_evidence' not in model.bound_tool_names
    event=next(e for e in result['provenance']['events'] if e['details'].get('tool')=='read_decision_guidelines')
    assert event['details']['result']['document_id']=='search_guidelines'
    assert event['details']['result']['status']=='available'


def test_exhausted_pdf_budget_keeps_guideline_reader(tmp_path,monkeypatch):
    import study_matcher.comparison_fulltext as pdf
    monkeypatch.setattr(pdf,'extract_evidence',lambda *args,**kwargs:{'status':'no_matching_text','snippets':[]})
    c=_config(tmp_path)
    c=replace(c,agent=replace(c.agent,comparison_mode='pairwise'),evidence=replace(c.evidence,
        full_text_enabled=True,full_text_owner='comparison',comparison_full_text_max_calls=1))
    model=RecordingToolModel(responses=[
        call('read_decision_guidelines',{'document_id':'comparison_guidelines'},'first'),
        call('read_full_text_evidence',{'publication_id':'P1','question':'Trial identity','rationale':'Resolve identity'},'pdf'),
        call('read_decision_guidelines',{'document_id':'comparison_guidelines'},'last'),
        call('StudyVerification',yes(),'final')])
    trace=QueryTrace()
    assert json.loads(execute_comparison(c,packet(),prompt=COMPARISON_READER_SEED,model=model,trace=trace))==yes()
    assert 'read_decision_guidelines' in model.bound_tool_names
    assert 'read_full_text_evidence' not in model.bound_tool_names
    assert trace.full_text_calls==1


def test_reused_guideline_is_not_flagged_by_optional_read_audit():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/check_decision_guidelines.py'
    spec=importlib.util.spec_from_file_location('guideline_check',path)
    check=importlib.util.module_from_spec(spec);spec.loader.exec_module(check)
    read={'message_type':'tool_response','tool':'read_decision_guidelines',
          'output':json.dumps({'status':'available','document_id':'search_guidelines',
                               'content':'Previously read guidance','sha256':'saved-hash'})}
    search={'message_type':'model_response','tool_calls':[{'name':'search_semantic_candidates','arguments':{}}]}
    trace={'query_id':'test','status':'completed','latency_seconds':1,'tool_usage':{},
           'provenance':{'events':[],'manager_observable_model_steps':[read,search,search]}}
    recommended=check.audit(trace,reading_policy='recommended_once_per_conversation')
    assert recommended['ordering_violations']==[]
    assert recommended['unread_guideline_recommendations']==[]
    strict=check.audit(trace,reading_policy='strict_fresh_read')
    assert len(strict['ordering_violations'])==1
    startup=check.audit(trace)
    assert len(startup['ordering_violations'])==2
    inspection={**read,'output':json.dumps({'status':'available',
        'document_id':'inspection_and_decision_guidelines','content':'Decision guidance','sha256':'saved-hash'})}
    trace['provenance']['manager_observable_model_steps']=[read,inspection,search,search]
    assert check.audit(trace)['ordering_violations']==[]
    # Reads in a sibling call have not returned yet and cannot satisfy startup.
    trace['provenance']['manager_observable_model_steps']=[{'message_type':'model_response',
        'tool_calls':[{'name':'read_decision_guidelines','arguments':{'document_id':'search_guidelines'}},
                      {'name':'search_semantic_candidates','arguments':{}}]}]
    assert len(check.audit(trace)['ordering_violations'])==1


@pytest.mark.parametrize('enabled',[False,True])
def test_guideline_experiment_switch_covers_both_agent_roles(tmp_path,enabled):
    import hashlib
    c=_config(tmp_path)
    c=replace(c,agent=replace(c.agent,comparison_mode='pairwise',decision_guidelines_enabled=enabled),
              evidence=replace(c.evidence,full_text_enabled=False,full_text_owner='comparison'))
    model=RecordingToolModel(responses=[call('StudyVerification',yes(),'comparison-final')])
    trace=QueryTrace()
    assert json.loads(execute_comparison(c,packet(),prompt='Frozen comparison',model=model,trace=trace))==yes()
    start=next(e for e in trace.events if e['event_type']=='comparison_started')
    assert (COMPARISON_AGENT_GUIDELINE_MAPPING in start['details']['effective_prompt']) is enabled
    assert ('read_decision_guidelines' in model.bound_tool_names) is enabled
    assert any(e['event_type']=='decision_guidelines_available' for e in trace.events) is enabled
    query,studies,pubs=_agent_inputs()
    model=RecordingToolModel(responses=[call('CreateNewDecision',{'decision':'create_new',
        'evidence_publication_ids':[],'reason_codes':['no_supported_match']},'main-final')])
    result=run_query(c,query,studies,pubs,StubVectorStore(),model=model,manager_prompt='Frozen main')
    assert result['status']=='completed'
    assert ('read_decision_guidelines' in model.bound_tool_names) is enabled
    expected=append_decision_guidelines('Frozen main',role='main_agent') if enabled else 'Frozen main'
    event=next(e for e in result['provenance']['events'] if e['event_type']=='input_received')
    assert event['details']['effective_prompt_sha256']==hashlib.sha256(expected.encode()).hexdigest()
