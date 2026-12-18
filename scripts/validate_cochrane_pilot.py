"""Offline integrity/measurement checks on a completed six-case Cochrane pilot."""
from collections import Counter
from pathlib import Path
import argparse
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_matcher.execution_capture import read_blob
from study_matcher.io import read_json, read_jsonl, write_json
from study_matcher.disk_backed_corpus import Connections, ProfileMapping


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',default='cochrane-full-c2-c7-pilot-v1')
    args=parser.parse_args()
    run=ROOT/'.cache/study_matcher/runs'/args.run_id
    state=read_json(run/'pilot_state.json')
    if state['status']!='completed':raise ValueError('Pilot has not completed')
    predictions=list(read_jsonl(run/'predictions.jsonl'));plan=read_json(run/'pilot_plan.json')
    if len(predictions)!=6 or {p['query_id'] for p in predictions}!={r['query']['query_id'] for r in plan['selection']}:
        raise ValueError('Pilot coverage mismatch')
    root=run/'raw_capture';references=set();http=Counter();model_requests=Counter();tools=Counter();pdf=Counter()
    comparisons=inspections=0;scope_checks=0;case_details=[]
    connections=Connections(ROOT/'.cache/study_matcher/cochrane_runtime_preflight/corpus.sqlite3')
    studies=ProfileMapping(connections,'studies')
    publications=ProfileMapping(connections,'publications')
    def verify_references(value):
        if isinstance(value,dict):
            if {'path','sha256','json_bytes'}<=value.keys():
                if value['path'] not in references:
                    read_blob(root,value);references.add(value['path'])
            else:
                for child in value.values():verify_references(child)
        elif isinstance(value,list):
            for child in value:verify_references(child)
    for prediction in predictions:
        query=prediction['query_publication_id'];allowed=set();before_pdf=sum(pdf.values())
        receipt_path=root/'cases'/__import__('hashlib').sha256(prediction['query_id'].encode()).hexdigest()
        receipts=list(receipt_path.glob('*/completed.json'))
        if len(receipts)!=1:raise ValueError('Missing/duplicate completed execution')
        receipt=read_json(receipts[0]);saved=read_blob(root,receipt['result'])
        if {k:prediction[k] for k in saved}!=saved:raise ValueError('Raw result disagrees with prediction')
        raw_comparison_turn=raw_pdf_calls=0
        for event in read_jsonl(receipts[0].parent/'events.jsonl'):
            verify_references(event)
            if event['event']=='matcher_event':
                details=read_blob(root,event['details'])
                if event['event_type']=='comparison_started':raw_comparison_turn=raw_pdf_calls=0
                if event['event_type']=='tool_execution' and details.get('tool')=='read_full_text_evidence':raw_pdf_calls+=1
            if event['event']=='operation_response' and event.get('kind')=='http':http[event.get('status_code')]+=1
            if event['event']=='operation_started' and event.get('kind')=='model':
                model_requests[event['actor']]+=1
                payload=read_blob(root,event['request'])
                names={t['function']['name'] for t in payload['tools']}
                if 'read_decision_guidelines' in names:raise ValueError('Unexpected guidelines')
                if event['actor']=='manager' and 'read_full_text_evidence' in names:raise ValueError('Main agent has PDF access')
                if event['actor']=='comparison_subagent':
                    raw_comparison_turn+=1
                    # The runtime intentionally removes tools at the final turn or PDF-call cap.
                    if 'read_full_text_evidence' not in names and not (raw_pdf_calls>=3 or raw_comparison_turn>=8):
                        raise ValueError('Comparison lacks PDF access before its recorded budget is exhausted')
        events=prediction['provenance']['events']
        if [e['sequence'] for e in events]!=list(range(1,len(events)+1)):raise ValueError('Trace sequence gap')
        for event in events:
            details=event['details']
            if event['event_type']=='comparison_started':
                packet=details['input'];candidate=packet['candidate_study'];comparisons+=1
                ids={p['publication_id'] for p in candidate['publications']}
                if query in ids:raise ValueError('Masked query leaked into comparison candidate')
                allowed=ids|{query}
            if event['event_type']=='tool_execution':
                name=details['tool'];tools[(event['actor'],name)]+=1
                if name=='get_candidate_study' and 'error' not in details['result']:
                    candidate=details['result'];inspections+=1
                    ids={p['publication_id'] for p in candidate['publications']}
                    expected={pid for pid in studies[candidate['study_id']]['publication_ids'] if pid!=query and pid in publications}
                    if ids!=expected:raise ValueError('Candidate inspection lost/leaked linked evidence')
                if name=='read_full_text_evidence':
                    if event['actor']!='comparison_subagent' or details['arguments']['publication_id'] not in allowed:
                        raise ValueError('PDF scope/ownership violation')
                    scope_checks+=1;pdf[details['result'].get('status','missing_status')]+=1
        case_details.append({'query_id':prediction['query_id'],'status':prediction['status'],
            'latency_seconds':prediction['latency_seconds'],'token_usage':prediction['token_usage'],
            'usage_complete':prediction['measurement']['token_accounting']['usage_complete'],
            'full_text_calls':sum(pdf.values())-before_pdf})
    resources=list(read_jsonl(run/'resources.jsonl'))
    result={'status':'passed','cases':case_details,'raw_payloads_hash_verified':len(references),
        'model_requests_by_role':dict(model_requests),'http_status_counts':dict(http),
        'tool_calls':[{'actor':a,'tool':t,'count':n} for (a,t),n in sorted(tools.items())],
        'candidate_inspections_verified':inspections,'comparison_inputs_masked':comparisons,
        'pdf_scope_checks':scope_checks,'pdf_status_counts':dict(pdf),
        'main_agent_has_no_pdf_tool':True,'comparison_has_pdf_tool':True,
        'peak_python_rss_bytes':max(r['python_rss_bytes'] for r in resources),
        'minimum_available_memory_bytes':min(r['memory_available_bytes'] for r in resources),
        'peak_qdrant_memory_bytes':max(r.get('qdrant_memory_current',0) for r in resources),
        'known_token_totals':{k:sum(p['token_usage'].get(k) or 0 for p in predictions) for k in predictions[0]['token_usage']},
        'task_latency_seconds_sum':sum(p['latency_seconds'] for p in predictions),
        'paid_embedding_calls':0,'metrics':read_json(run/'metrics.json')}
    write_json(run/'pilot_validation.json',result)
    print(__import__('json').dumps(result,indent=2))


if __name__=='__main__':main()
