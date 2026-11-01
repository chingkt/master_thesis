from dataclasses import replace
from pathlib import Path
import hashlib

from langchain_core.messages import AIMessage
from study_matcher.agent import (agent_publication,effective_manager_prompt,effective_comparison_prompt,
                                 run_query,MANAGER_PROMPT)
from study_matcher.full_text_contract import MANAGER_FULL_TEXT_GUIDANCE,VERIFIER_FULL_TEXT_GUIDANCE
from study_matcher.pairwise_contract import PAIRWISE_PROMPT,PAIRWISE_MANAGER_PROMPT
from study_matcher.evidence import _resolve_pdf_path
from study_matcher.runner import _run_provenance_manifest
from test_study_matcher import _config,_agent_inputs,ScriptedToolModel,StubVectorStore


def test_fulltext_contracts_apply_to_custom_prompts_and_are_recorded(tmp_path):
    c=_config(tmp_path)
    c=replace(c,evidence=replace(c.evidence,full_text_enabled=True))
    manager=effective_manager_prompt(c,'Frozen main prompt')
    comparison=effective_comparison_prompt(c,'Frozen comparison prompt')
    assert MANAGER_FULL_TEXT_GUIDANCE in manager
    assert VERIFIER_FULL_TEXT_GUIDANCE in comparison
    assert effective_manager_prompt(c,manager)==manager
    assert effective_comparison_prompt(c,comparison)==comparison
    assert effective_manager_prompt(c,' '.join(manager.split()))==' '.join(manager.split())
    manifest=_run_provenance_manifest(c,run_id='test',manager_prompt='Frozen main prompt',comparison_prompt='Frozen comparison prompt')
    assert manifest['prompts']['manager']['text']==manager
    assert manifest['prompts']['comparison_subagent']['text']==comparison
    off=replace(c,evidence=replace(c.evidence,full_text_enabled=False))
    assert effective_manager_prompt(off,'Custom main prompt')=='Custom main prompt'
    assert effective_comparison_prompt(off,'Custom comparison prompt')=='Custom comparison prompt'


def test_publication_availability_is_explicit_without_hidden_labels():
    p={'publication_id':'p1','local_pdf':{'relative_path':'1.pdf'},'source_study_id':'hidden'}
    shown=agent_publication(p,full_text_enabled=True)
    assert shown['full_text_access']['local_pdf_linked']
    assert 'source_study_id' not in shown
    assert not agent_publication({'publication_id':'p2'},full_text_enabled=True)['full_text_access']['local_pdf_linked']
    assert 'full_text_access' not in agent_publication(p)


def test_runtime_rejects_same_size_pdf_replacement(tmp_path):
    c=_config(tmp_path); store=tmp_path/'pdfs';store.mkdir();path=store/'1.pdf'
    path.write_bytes(b'%PDF-old')
    c=replace(c,paths=replace(c.paths,pdf_store_dir=store))
    profile={'local_pdf':{'relative_path':'1.pdf','size_bytes':8,'sha256':hashlib.sha256(b'%PDF-old').hexdigest()}}
    assert _resolve_pdf_path(c,profile)[2] is None
    path.write_bytes(b'%PDF-new')
    assert _resolve_pdf_path(c,profile)[2]=='pdf_hash_mismatch'


def test_collected_pdf_excerpts_reach_binary_verifier(tmp_path,monkeypatch):
    import study_matcher.agent as module
    c=_config(tmp_path);c=replace(c,agent=replace(c.agent,comparison_mode='pairwise'),evidence=replace(c.evidence,full_text_enabled=True))
    query,studies,pubs=_agent_inputs()
    evidence={'publication_id':'pmid:query','status':'evidence_found','snippets':[{'page_number':2,'excerpt':'Shared trial identifier NCT00000001'}]}
    monkeypatch.setattr(module,'extract_full_text_evidence',lambda *args,**kwargs:evidence)
    def tool(name,args,ident):return AIMessage(content='',tool_calls=[{'name':name,'args':args,'id':ident,'type':'tool_call'}])
    answer={'same_study':True,'insufficient_evidence':False,'rationale':'Shared trial identifier.',
            'supporting_evidence':['Shared identifier'],'conflicting_evidence':[],'evidence_publication_ids':['pmid:query']}
    model=ScriptedToolModel(responses=[
        tool('search_semantic_candidates',{'top_k':5,'rationale':'Find candidates'},'s'),
        tool('read_full_text_evidence',{'publication_id':'pmid:query','question':'trial identifier','rationale':'Resolve identity'},'p'),
        tool('verify_candidate_study',{'study_id':'study:candidate','rationale':'Verify with PDF evidence'},'v'),
        tool('StudyVerification',answer,'a'),
        tool('MatchExistingDecision',{'decision':'match_existing','matched_study_id':'study:candidate','evidence_publication_ids':['pmid:query'],'reason_codes':['shared_identifier']},'f')])
    result=run_query(c,query,studies,pubs,StubVectorStore(),model=model,manager_prompt=PAIRWISE_MANAGER_PROMPT,comparison_prompt=PAIRWISE_PROMPT)
    assert result['status']=='completed'
    comparison=next(e for e in result['provenance']['events'] if e['event_type']=='comparison_started')
    assert comparison['details']['input']['targeted_full_text_evidence']['pmid:query']==[evidence]
    assert VERIFIER_FULL_TEXT_GUIDANCE in comparison['details']['effective_prompt']
    assert comparison['details']['input']['query_publication']['full_text_access']['tool']=='read_full_text_evidence'
