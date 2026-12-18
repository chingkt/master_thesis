"""Run/resume ten saved Alessandro cases and audit mandatory initial guideline reading."""
from pathlib import Path
import argparse,json,sys,time,os
from dataclasses import replace
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from study_matcher.config import load_config
from study_matcher.runner import run_sample
from study_matcher.vector_store import StudyVectorStore
from study_matcher.frozen_pair_evaluation import StoredOnly
from study_matcher.io import read_jsonl,write_json,sha256_file

SOURCE=ROOT/'.cache/study_matcher/frozen_pair_evaluations/alessandro-fresh-heldout-2k-seeds-vs-c2-c7-v1/deep_report/paired_cases.json'
FROZEN=ROOT/'.cache/study_matcher/comparison_reader_pipelines/comparison-reader-gemma-v4/frozen'
MAPPING=json.loads((ROOT/'prompts/study_matcher/guidelines/tool_documentation_mapping.json').read_text())

def audit(trace, *, reading_policy='mandatory_at_start'):
    violations=[];counts=Counter();reads=Counter();ready=set()
    def assess(calls,role):
        for call in calls:
            name=call.get('name');args=call.get('arguments',call.get('args',{}))
            counts[role+':'+str(name)]+=1
            if name=='read_decision_guidelines':continue
            docs=MAPPING[role]['tool_mapping'].get(name)
            if name in {'MatchExistingDecision','CreateNewDecision'}:docs=['search_guidelines','inspection_and_decision_guidelines']
            if name in {'StudyVerification','CandidateComparison'}:docs=['comparison_guidelines']
            if reading_policy=='mandatory_at_start':
                docs=['search_guidelines','inspection_and_decision_guidelines'] if role=='main_agent' else ['comparison_guidelines']
            if docs:
                missing=set(docs)-ready
                if missing:violations.append({'role':role,'tool':name,'missing_fresh_reads':sorted(missing)})
                if reading_policy=='strict_fresh_read':
                    ready.difference_update(docs)
    def received(output,role):
        try:value=json.loads(output) if isinstance(output,str) else output
        except (TypeError,ValueError):return
        if isinstance(value,dict) and value.get('status')=='available' and value.get('content') and value.get('sha256'):
            ready.add(value['document_id']);reads[role+':'+value['document_id']]+=1
    for step in trace['provenance']['manager_observable_model_steps']:
        if step.get('message_type')=='model_response':assess(step.get('tool_calls',[]),'main_agent')
        elif step.get('tool')=='read_decision_guidelines':received(step.get('output'),'main_agent')
    ready.clear();invocations=0;comparison_needs_start=False
    for event in trace['provenance']['events']:
        if event['actor']!='comparison_subagent':continue
        details=event['details']
        if event['event_type']=='comparison_started':
            ready.clear();comparison_needs_start=True;invocations+=1
        elif event['event_type']=='model_attempt':
            steps=details.get('observable_model_steps',[])
            for step in steps:
                calls=step.get('tool_calls',[])
                if comparison_needs_start and any(c['name']!='read_decision_guidelines' for c in calls):
                    if 'comparison_guidelines' not in ready:violations.append({'role':'comparison_subagent','tool':'comparison_start','missing_fresh_reads':['comparison_guidelines']})
                    comparison_needs_start=False
                assess(calls,'comparison_subagent')
        elif event['event_type']=='tool_execution' and details.get('tool')=='read_decision_guidelines':received(details['result'],'comparison_subagent')
    return {'query_id':trace['query_id'],'status':trace['status'],'error':trace.get('error'),
            'reads':dict(reads),'calls':dict(counts),'comparison_invocations':invocations,
            'ordering_violations':violations if reading_policy in {'strict_fresh_read','mandatory_at_start'} else [],
            'unread_guideline_recommendations':violations if reading_policy=='recommended_once_per_conversation' else [],
            'reading_policy':reading_policy,'latency_seconds':trace['latency_seconds'],
            'token_usage':trace.get('token_usage'),'tool_usage':trace['tool_usage']}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-id',default='decision-guidelines-gemma-10-v3');parser.add_argument('--audit-only',action='store_true');args=parser.parse_args()
    if Path(args.run_id).name!=args.run_id or args.run_id in {'.','..'}:parser.error('Use a plain run ID')
    config=load_config(ROOT/'matcher.alessandro-heldout-2k-v1.toml')
    config=replace(config,agent=replace(config.agent,evaluation_workers=2))
    if config.agent.provider!='openai_compatible' or 'gemma' not in config.agent.model.lower():raise ValueError('Gemma task calls only')
    directory=config.runs_dir/args.run_id;directory.mkdir(parents=True,exist_ok=True)
    prior=json.loads(SOURCE.read_text());byshort={r['query_id'].rsplit(':',1)[-1]:r for r in prior}
    previous=set()
    for old in ['decision-guidelines-gemma-10-v1','decision-guidelines-gemma-10-v2']:
        old_plan=config.runs_dir/old/'guideline_check_plan.json'
        previous.update(row['query_id'] for row in json.loads(old_plan.read_text())['selection'])
    selected=[(byshort[id],reason) for id,reason in [
        ('12968','publication versus trial identifiers'),('22522','bibliographic discrepancy'),
        ('24038','unsupported drug discrepancy reconciliation'),('10941','reference not compared'),
        ('44767','different report outcomes')]]
    searches=sorted([r for r in prior if r['challenger_subtype'] in
        {'insufficient_search_depth','relevant_search_route_not_called'} and r['query_id'] not in previous],
        key=lambda r:r['query_id'])[:2]
    selected.extend((r,'search orchestration / depth') for r in searches)
    for label,n in [('match_existing',1),('create_new',2)]:
        controls=sorted([r for r in prior if r['transition']=='both correct' and r['reference_decision']==label
                         and r['query_id'] not in previous and r['query_id'] not in {x['query_id'] for x,_ in selected}],key=lambda r:r['query_id'])[:n]
        selected.extend((r,'previously successful control: '+label) for r in controls)
    ids={r['query_id'] for r,_ in selected};assert len(ids)==10 and not ids & previous
    inputs=[ROOT/'src/study_matcher/agent.py',ROOT/'src/study_matcher/decision_guidelines.py',Path(__file__),FROZEN/'main.txt',FROZEN/'comparison.txt',*sorted((ROOT/'prompts/study_matcher/guidelines').glob('*'))]
    plan={'purpose':'Mandatory-start reading integration check, selected historical cases; not an accuracy benchmark','reading_policy':'mandatory_at_start','main_agent_max_steps':config.agent.max_steps,'selection':[{'query_id':r['query_id'],'reason':reason,'previous_outcome':r['challenger_outcome']} for r,reason in selected],'source':str(SOURCE.relative_to(ROOT)),'config_hash':config.config_hash,'workers':2,'input_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in inputs},'paid_embedding_calls':'blocked by StoredOnly'}
    manifest=directory/'guideline_check_plan.json'
    if manifest.exists() and json.loads(manifest.read_text())!=plan:raise ValueError('Check inputs changed; use a new run ID')
    write_json(manifest,plan)
    if not args.audit_only:
        import httpx
        response=httpx.get(config.agent.base_url.rstrip('/')+'/models',headers={'Authorization':'Bearer '+os.environ[config.agent.api_key_env]},timeout=20)
        response.raise_for_status()
        if config.agent.model not in {r['id'] for r in response.json()['data']}:raise ValueError('Configured Gemma model unavailable')
        print('Gemma connection OK. Running 10 cases with two workers; embeddings blocked.',flush=True)
        store=StudyVectorStore(config,embedding_client=StoredOnly());started=time.monotonic()
        try:run_sample(config,run_id=args.run_id,resume=True,vector_store=store,query_ids=ids,manager_prompt=(FROZEN/'main.txt').read_text(),comparison_prompt=(FROZEN/'comparison.txt').read_text(),capture_raw=True)
        finally:
            store.client.close();write_json(directory/'guideline_check_timing.json',{'session_seconds':time.monotonic()-started})
    traces=list(read_jsonl(directory/'traces.jsonl'));assert {r['query_id'] for r in traces}==ids
    cases=[audit(r) for r in traces];totals=Counter();calls=Counter()
    for row in cases:totals.update(row['reads']);calls.update(row['calls'])
    result={'cases':cases,'completed':sum(r['status']=='completed' for r in cases),'read_totals':dict(totals),'call_totals':dict(calls),'reading_policy':plan['reading_policy'],'cases_with_startup_violations':sum(bool(r['ordering_violations']) for r in cases),'startup_violation_events':sum(len(r['ordering_violations']) for r in cases),'scope':'Mandatory initial-reading compliance; no new performance claim.'}
    write_json(directory/'guideline_check_report.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in {'cases','call_totals'}},indent=2),flush=True)
    print('Artifacts:',directory,flush=True)
if __name__=='__main__':main()
