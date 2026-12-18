"""Offline integrity auditing and thesis tables; never performs model calls."""
from collections import Counter
from pathlib import Path
import csv
import json
import shutil
import sqlite3
import statistics

from .execution_capture import FORMAT,read_blob,normalized_usage
from .io import read_json,read_jsonl,sha256_file,write_json,write_jsonl,write_text


def distribution(values):
    values=[v for v in values if isinstance(v,(float,int))]
    return {'observations':len(values),'sum':sum(values),'mean':statistics.mean(values) if values else None,
        'median':statistics.median(values) if values else None,
        'p95':statistics.quantiles(values,n=100,method='inclusive')[94] if len(values)>1 else values[0] if values else None,
        'max':max(values) if values else None}


def csv_rows(path,rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=sorted(set().union(*(r.keys() for r in rows)))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def snapshot_sources(root,plan):
    """Freeze versioned inputs/code and a consistent embedding-cache backup."""
    archive=root/'source_snapshot'
    receipt=archive/'receipt.json'
    if receipt.exists():
        saved=read_json(receipt)
        for name,h in saved['sha256'].items():
            if sha256_file(archive/name)!=h:raise ValueError('Archived source changed: '+name)
        return saved
    from .frozen_pair_evaluation import ROOT,MAPPING,SAMPLE,COMPARISON
    paths={ROOT/p for p in plan['input_sha256']}
    paths|={p for pattern in ['pyproject.toml','requirements*.txt','uv.lock','poetry.lock','.python-version'] for p in ROOT.glob(pattern)}
    paths.add(Path(plan.get('snapshot_comparison_receipt', COMPARISON.with_suffix('.json'))))
    paths.add(root/'version_summary.json')
    mapping=read_json(MAPPING/'manifest.json')
    paths|={MAPPING/name for name in mapping['files']}
    copied={}
    for source in sorted(paths):
        relative=source.relative_to(ROOT)
        dest=archive/relative
        if dest.exists() and sha256_file(dest)!=sha256_file(source):
            raise ValueError('Incomplete archive contains a different source; preserve for inspection')
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
        copied[str(relative)]=sha256_file(dest)
    index=read_json(SAMPLE/'index_manifest.json')
    cache=Path(index['embedding_cache_path'])
    dest=archive/'embedding_cache.sqlite3'
    if not dest.exists():
        temporary=dest.with_suffix('.partial')
        if temporary.exists():temporary.unlink()  # Only an incomplete backup, never a source database.
        with sqlite3.connect('file:'+str(cache.resolve())+'?mode=ro',uri=True) as source, sqlite3.connect(temporary) as target:
            source.backup(target)
        temporary.replace(dest)
    copied['embedding_cache.sqlite3']=sha256_file(dest)
    saved={'format':'thesis-source-snapshot-v1','sha256':copied,
        'pdf_store':plan['pdf_store'],'pdf_policy':'Existing local PDFs are retained in their store, not duplicated; mapping and hashes archived.',
        'embedding_policy':'Consistent SQLite backup; existing vectors, no embedding requests.',
        'free_disk_bytes_after_snapshot':shutil.disk_usage(root).free}
    write_json(receipt,saved)
    return saved


def audit_run(run_dir,*,expected_ids,require_complete=False):
    root=run_dir/'raw_capture'
    predictions={r['query_id']:r for r in read_jsonl(run_dir/'predictions.jsonl')} if (run_dir/'predictions.jsonl').exists() else {}
    if not set(predictions)<=set(expected_ids):raise ValueError('Unknown query in audit')
    if require_complete and set(predictions)!=set(expected_ids):raise ValueError('Incomplete matcher predictions')
    completed={};rows=[];issues=[];verified=set();attempt_count=0
    for journal in sorted(root.glob('cases/*/*/events.jsonl')):
        attempt_rows=[]
        attempt_count+=1
        events=list(read_jsonl(journal))
        if [e['sequence'] for e in events]!=list(range(1,len(events)+1)):
            raise ValueError('Missing/duplicate journal sequence: '+str(journal))
        identity=events[0].get('identity',{})
        if identity.get('query_id') not in expected_ids or identity.get('run_id')!=run_dir.name:
            raise ValueError('Capture identity differs from this run')
        starts={};ends={}
        for event in events:
            for field in ['request','response','details','result']:
                ref=event.get(field)
                if isinstance(ref,dict) and 'sha256' in ref and ref['sha256'] not in verified:
                    read_blob(root,ref);verified.add(ref['sha256'])
            if event['event']=='operation_started':
                if event['operation_id'] in starts:raise ValueError('Duplicate operation ID')
                starts[event['operation_id']]=event
            elif event['event'] in {'operation_response','operation_error'}:
                key=event['operation_id']
                if key in ends or key not in starts:raise ValueError('Unmatched/duplicate operation end')
                ends[key]=event
        for key,start in starts.items():
            parent=start.get('parent_operation_id')
            if parent is not None and parent not in starts:raise ValueError('Unresolvable parent operation')
            end=ends.get(key)
            request=read_blob(root,start['request'])
            row={'run_id':run_dir.name,'query_id':identity['query_id'],'attempt_id':journal.parent.name,
                'operation_id':key,'parent_operation_id':parent,'actor':start['actor'],'kind':start['kind'],
                'started_utc':start['utc'],'ended_utc':end['utc'] if end else None,
                'status':end['event'] if end else 'unfinished','elapsed_seconds':end.get('elapsed_seconds') if end else None,
                'http_status':end.get('status_code') if end else None,'error_type':end.get('error_type') if end else None,
                'request_ref':start['request'],'response_ref':end.get('response') if end else None,
                'journal':str(journal.relative_to(run_dir))}
            usage=end.get('usage') if end else None
            row.update({k:(usage or {}).get(k) for k in ['input_tokens','output_tokens','total_tokens','cached_input_tokens','reasoning_output_tokens']})
            row['usage_reported']=usage is not None
            row['tool_name']=request.get('name') if start['kind']=='tool' else None
            if start['kind']=='http':
                row['request_body_bytes']=end.get('request_body_bytes') if end else None
                row['response_body_bytes']=end.get('response_body_bytes') if end else None
                if end and end.get('response'):
                    raw=read_blob(root,end['response']).get('body',{})
                    if isinstance(raw,dict):
                        row['provider_response_id']=raw.get('id');row['provider_model']=raw.get('model')
                        row['provider_fingerprint']=raw.get('system_fingerprint')
                        row['finish_reasons']=[c.get('finish_reason') for c in raw.get('choices',[])]
            rows.append(row)
            attempt_rows.append(row)
            if end is None:issues.append({'query_id':identity['query_id'],'operation_id':key,'issue':'unfinished_operation'})
        receipt=journal.parent/'completed.json'
        if receipt.exists():
            record=read_json(receipt)
            result=read_blob(root,record['result'])
            qid=identity['query_id']
            if qid in completed:raise ValueError('Multiple completed attempts for '+qid)
            if record['identity']!=identity:raise ValueError('Completed identity differs from journal')
            summary=result.get('measurement',{}).get('token_accounting')
            if not summary:raise ValueError('Completed case missing token accounting')
            # Reconcile independently from operation ends, not final agent history.
            totals=Counter();wire_parents={r['parent_operation_id'] for r in attempt_rows if r['kind']=='http'}
            for r in attempt_rows:
                if r['kind']=='http' or (r['kind']=='model' and r['operation_id'] not in wire_parents):
                    for k in summary['known_token_totals']:totals[k]+=r.get(k) or 0
            if any(totals[k]!=v for k,v in summary['known_token_totals'].items()):
                raise ValueError('Token ledger does not reconcile for '+qid)
            if qid in predictions:
                p=predictions[qid]
                if p.get('measurement',{}).get('capture_attempt_id')!=record['attempt_id'] or any(p[k]!=result[k] for k in ['status','decision','token_usage']):
                    raise ValueError('Prediction differs from durable completed execution')
            completed[qid]=record
    if require_complete and set(completed)!=set(expected_ids):raise ValueError('Completed capture coverage differs from queries')
    if require_complete and any(r['actor']=='unattributed' for r in rows):raise ValueError('Unattributed HTTP calls in thesis run')
    calls=[r for r in rows if r['kind'] in {'model','http'}];tools=[r for r in rows if r['kind']=='tool']
    write_jsonl(run_dir/'model_calls.jsonl',calls);csv_rows(run_dir/'model_calls.csv',calls)
    write_jsonl(run_dir/'tool_calls.jsonl',tools);csv_rows(run_dir/'tool_calls.csv',tools)
    report={'format':FORMAT,'expected_cases':len(expected_ids),'saved_predictions':len(predictions),
        'completed_case_captures':len(completed),'attempts_including_interrupted':attempt_count,'verified_unique_payloads':len(verified),
        'model_operations':sum(r['kind']=='model' for r in rows),'physical_http_attempts':sum(r['kind']=='http' for r in rows),
        'http_attempts_missing_usage':sum(r['kind']=='http' and not r['usage_reported'] for r in rows),
        'explicit_gaps':issues,'raw_json_retention':'No last-N, excerpts, or character clipping; credentials excluded.',
        'note':'HTTP attempt usage can be unavailable on errors; absent provider telemetry is unknown, never zero.'}
    write_json(run_dir/'capture_audit.json',report)
    return report


def write_thesis_tables(config,plan,experiment):
    queries={q['query_id']:q for q in read_jsonl(config.sample_dir/'benchmark_queries.jsonl')}
    pubs={p['publication_id']:p for p in read_jsonl(config.sample_dir/'publication_profiles.jsonl')}
    labels={qid:group for group in ['train','validation','remaining'] for qid in plan['lineage']['groups'][group]}
    summary={}
    for arm,run in plan['run_ids'].items():
        directory=config.runs_dir/run
        audit=audit_run(directory,expected_ids=set(queries),require_complete=True)
        diagnoses={r['query_id']:r for r in read_jsonl(directory/'diagnostic_cases.jsonl')}
        rows=[]
        detection=Counter()
        for p in read_jsonl(directory/'predictions.jsonl'):
            qid=p['query_id'];q=queries[qid];pub=pubs[q['query_publication_id']];dx=diagnoses[qid]
            accounting=p['measurement']['token_accounting']
            outcome=dx['outcome']
            if p['status']=='completed':detection[q['expected_decision']+' -> '+(p.get('decision') or {}).get('decision','missing')]+=1
            rows.append({'run_id':run,'arm':arm,'query_id':qid,'query_publication_id':q['query_publication_id'],
                'source_study_id':q['source_study_id'],'optimization_group':labels[qid],
                'historical_failure':qid in plan['lineage']['groups']['historical_failures'],
                'reference_decision':q['expected_decision'],'reference_study_id':q.get('expected_study_id'),
                'status':p['status'],'decision':p['decision'],'outcome':outcome,'utility':1 if outcome=='correct' else 0 if outcome=='missed_existing_study' else -1,
                'primary_cause':dx.get('primary_cause'),'automatic_diagnosis':dx.get('automatic_classification'),
                'latency_seconds':p['latency_seconds'],'token_usage_known_totals':p['token_usage'],
                'usage_complete':accounting['usage_complete'],'role_accounting':accounting['roles'],
                'tool_usage':p['tool_usage'],'reference_reachability':dx.get('evidence'),
                'has_abstract':bool(pub.get('abstract')),'abstract_chars':len(pub.get('abstract') or ''),
                'has_pdf':bool(pub.get('local_pdf')),'has_registration_ids':bool(pub.get('registration_ids')),
                'has_mesh_terms':bool(pub.get('mesh_terms')),'study_publication_count':q.get('study_publication_count'),
                'capture':p['measurement']['event_journal'],'error':p.get('error')})
            row=rows[-1]
            row['token_field_complete']={k:all(role['field_coverage'][k]==role['calls_observed'] for role in accounting['roles'].values()) for k in p['token_usage']}
            row.update({'known_'+k:v for k,v in p['token_usage'].items()})
            row.update({k:v if row['token_field_complete'][k] else None for k,v in p['token_usage'].items()})
            for actor,role in accounting['roles'].items():
                row.update({actor+'_known_'+k:v for k,v in role['known_token_totals'].items()})
                row[actor+'_usage_complete']=role['usage_complete']
            row.update({'tool_'+k:v for k,v in p['tool_usage'].items() if isinstance(v,(int,float,bool))})
            evidence=dx.get('evidence') or {}
            row.update({'reference_'+k:evidence.get(k) for k in ['target_rank','target_disclosed','target_inspected','target_compared','target_route_ranks']})
            coverage=(p.get('provenance') or {}).get('final_evidence_coverage') or {}
            row['evidence_coverage']=coverage
            row.update({k:coverage.get(k) for k in ['candidate_studies_disclosed','candidate_studies_inspected','candidate_studies_compared','maximum_search_depth']})
            row['observable_retry_events']=dict(Counter(e['event_type'] for e in (p.get('provenance') or {}).get('events',[]) if 'retry' in e['event_type'] or 'normalization' in e['event_type']))
        calls=list(read_jsonl(directory/'model_calls.jsonl'));tools=list(read_jsonl(directory/'tool_calls.jsonl'))
        wire_parents={r['parent_operation_id'] for r in calls if r['kind']=='http'}
        accounting_calls=[r for r in calls if r['kind']=='http' or (r['kind']=='model' and r['operation_id'] not in wire_parents)]
        by_query={}
        for call in accounting_calls:by_query.setdefault(call['query_id'],[]).append(call)
        for row in rows:
            observed=by_query.get(row['query_id'],[])
            row['capture_attempt_count']=len({r['attempt_id'] for r in observed})
            row['all_attempts_calls']=len(observed)
            row['all_attempts_usage_complete']=all(all(c.get(k) is not None for k in ['input_tokens','output_tokens','total_tokens']) for c in observed)
            for key in ['input_tokens','output_tokens','total_tokens','cached_input_tokens','reasoning_output_tokens']:
                row['all_attempts_known_'+key]=sum(c.get(key) or 0 for c in observed)
        write_jsonl(directory/'analysis_cases.jsonl',rows);csv_rows(directory/'analysis_cases.csv',rows)
        pdf_statuses=Counter();verification_statuses=Counter()
        for tool in tools:
            if not tool.get('response_ref'):continue
            if tool['tool_name'] not in {'read_full_text_evidence','verify_candidate_study'}:continue
            response=read_blob(directory/'raw_capture',tool['response_ref'])
            content=response.get('content') if isinstance(response,dict) else None
            try:value=json.loads(content) if isinstance(content,str) else content
            except ValueError:value=None
            if not isinstance(value,dict):continue
            if tool['tool_name']=='read_full_text_evidence':pdf_statuses[value.get('status','unknown')]+=1
            else:
                label='yes' if value.get('same_study') is True else 'insufficient_evidence' if value.get('insufficient_evidence') is True else 'supported_no' if value.get('same_study') is False else 'error_or_missing'
                verification_statuses[label]+=1
        correct=sum(r['outcome']=='correct' for r in rows)
        summaries={}
        for actor in ['manager','comparison_subagent']:
            wire=[r for r in calls if r['kind']=='http' and r['actor']==actor]
            logical=[r for r in calls if r['kind']=='model' and r['actor']==actor]
            summaries[actor]={'logical_calls':len(logical),'http_attempts':len(wire),
                'http_latency_seconds':distribution([r['elapsed_seconds'] for r in wire]),
                'logical_latency_seconds':distribution([r['elapsed_seconds'] for r in logical]),
                'case_input_tokens':distribution([r['role_accounting'][actor]['known_token_totals']['input_tokens']
                    if r['role_accounting'][actor]['field_coverage']['input_tokens']==r['role_accounting'][actor]['calls_observed'] else None for r in rows]),
                'case_output_tokens':distribution([r['role_accounting'][actor]['known_token_totals']['output_tokens']
                    if r['role_accounting'][actor]['field_coverage']['output_tokens']==r['role_accounting'][actor]['calls_observed'] else None for r in rows])}
        summary[arm]={'audit':audit,'queries':len(rows),'outcomes':dict(Counter(r['outcome'] for r in rows)),
            'configured_user_charge_usd':0,'charge_scope':'Chair-hosted Gemma user charge; not GPU/resource cost. No paid model or embedding requests.',
            'usage_complete_cases':sum(r['usage_complete'] for r in rows),'latency_seconds':distribution([r['latency_seconds'] for r in rows]),
            'tokens':{k:distribution([r.get(k) for r in rows]) for k in ['input_tokens','output_tokens','total_tokens','cached_input_tokens','reasoning_output_tokens']},
            'known_total_tokens_per_correct_assignment':sum(r['token_usage_known_totals'].get('total_tokens',0) for r in rows)/correct if correct else None,
            'all_attempts_known_total_tokens':sum(r.get('total_tokens') or 0 for r in accounting_calls),
            'all_attempts_accounting_calls':len(accounting_calls),
            'all_attempts_calls_missing_core_usage':sum(any(r.get(k) is None for k in ['input_tokens','output_tokens','total_tokens']) for r in accounting_calls),
            'roles':summaries,'tool_latency_seconds':{name:distribution([r['elapsed_seconds'] for r in tools if r['tool_name']==name]) for name in sorted({r['tool_name'] for r in tools if r['tool_name']})},
            'decision_detection_2x2_completed_only':dict(detection),
            'fulltext_tool_statuses':dict(pdf_statuses),'binary_verification_statuses':dict(verification_statuses),
            'unavailable_server_measurements':{'gpu_time':None,'server_queue_time':None,'time_to_first_token':None,
                'reason':'Not exposed by this nonstreaming client; request latency is not a substitute.'},
            'caveats':['Known token totals are lower bounds when usage is absent; optional cache/reasoning field coverage is in per-case role_accounting.',
                'Parent tool durations include nested comparison time; do not add overlapping spans.',
                'Client HTTP latency includes provider queueing/network/prefill/generation; no TTFT or GPU time is inferred.']}
    write_json(experiment/'thesis_measurements.json',summary)
    lines=['# Thesis measurement inventory','',
        'Per-run analysis_cases.jsonl/CSV, model_calls.jsonl/CSV and tool_calls.jsonl/CSV join to raw_capture journals and full compressed JSON payloads. Reference answers are joined offline only. See thesis_measurements.json for distributions and missingness.','',
        '| Arm | Cases | Usage-complete cases | HTTP attempts | HTTP attempts missing usage | Mean case seconds |',
        '|---|---:|---:|---:|---:|---:|']
    for arm,r in summary.items():
        lines.append(f'| {arm} | {r["queries"]} | {r["usage_complete_cases"]} | {r["audit"]["physical_http_attempts"]} | {r["audit"]["http_attempts_missing_usage"]} | {r["latency_seconds"]["mean"]:.2f} |')
    lines+=['','All retries/interrupted attempts stay in raw capture. Summed request time is not wall time with concurrent workers. '
        'Automatic failure diagnoses and full-text usage associations do not establish causality. Counterfactual paid-model pricing can be applied offline to the saved tokens with a separate dated rate table; none is silently imposed here.']
    write_text(experiment/'thesis_measurements.md','\n'.join(lines)+'\n')
    return summary


def integrity_manifest(config,experiment,plan):
    roots=[experiment]+[config.runs_dir/run for run in plan['run_ids'].values()]
    hashes={}
    for root in roots:
        for path in root.rglob('*'):
            if path.is_file() and path.name not in {'artifact_integrity.json','execution.lock','state.json','timing.json','timing_report.md'}:
                hashes[str(path.relative_to(config.paths.work_dir))]=sha256_file(path)
    write_json(experiment/'artifact_integrity.json',{'sha256':hashes,
        'exclusions':'Mutable final state/timing and lock files; run after finalization to include an updated archive if needed.'})
