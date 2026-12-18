"""Bounded-memory ledger, exact metrics and lossless exports for full Cochrane."""
from collections import Counter, defaultdict
import gzip
import html
import json
import os
from pathlib import Path
import sqlite3
from datetime import datetime
import time

from .execution_capture import read_blob
from .failure_analysis import _outcome, audit_index, audit_retrieval, classify_case, normalize_trace
from .io import canonical_json, is_request_timeout, read_append_log, read_jsonl, sync_directory
from .metrics import evaluate_predictions


def session_timing(events, session_id, current_seconds, current_started_utc, now_utc):
    """Sum active launcher sessions; keep commute/server downtime separate."""
    starts={e['session_id']:e['started_utc'] for e in events if e.get('event')=='session_started'}
    ends={e['session_id']:e for e in events if e.get('event')=='session_finished'}
    previous={sid:e for sid,e in ends.items() if sid!=session_id}
    first=min([current_started_utc,*starts.values()])
    return {'current_session_active_seconds':current_seconds,
        'cumulative_active_seconds':sum(e['wall_seconds'] for e in previous.values())+current_seconds,
        'elapsed_including_pauses_seconds':(datetime.fromisoformat(now_utc)-datetime.fromisoformat(first)).total_seconds(),
        'completed_prior_sessions':len(previous),
        'history_complete':set(starts)-{session_id}<=set(ends),
        'note':'Session-active wall time includes setup, inference, diagnostics and export. Per-case latency sums overlap under concurrency; UTC elapsed includes pauses.'}


def all_attempt_wire_usage(directory):
    """Include retries/abandoned attempts; never double-count logical model usage."""
    totals=Counter();roles=defaultdict(Counter);statuses=Counter()
    requests=responses=missing_usage=abandoned_attempts=0
    for journal in (directory/'raw_capture/cases').glob('*/*/events.jsonl'):
        abandoned_attempts+=not (journal.parent/'completed.json').exists()
        for event in read_append_log(journal):
            if event.get('kind')!='http':continue
            if event['event']=='operation_started':requests+=1
            if event['event']!='operation_response':continue
            responses+=1;statuses[str(event.get('status_code'))]+=1
            usage=event.get('usage')
            if not usage or any(usage.get(k) is None for k in ['input_tokens','output_tokens','total_tokens']):missing_usage+=1
            for key,value in (usage or {}).items():
                if type(value) is int:
                    totals[key]+=value;roles[event['actor']][key]+=value
    return {'wire_requests_started':requests,'wire_responses':responses,'status_counts':dict(statuses),
        'known_token_totals':dict(totals),'known_tokens_by_role':{k:dict(v) for k,v in roles.items()},
        'responses_with_missing_usage':missing_usage,'requests_without_saved_response':requests-responses,
        'abandoned_capture_attempts':abandoned_attempts,'usage_complete':requests==responses and missing_usage==0,
        'scope':'All recorded physical model requests, including retries and abandoned attempts. Logical model-call usage is not added again. Unknown usage remains unknown; per-group case totals describe scored attempts.'}


class RunLedger:
    """Only small measurements/references stay in SQLite; full results remain in raw blobs."""
    def __init__(self, directory):
        self.directory=directory
        self.cx=sqlite3.connect(directory/'cases.sqlite3')
        self.cx.execute('PRAGMA synchronous=FULL')
        self.cx.execute('CREATE TABLE IF NOT EXISTS cases (query_id TEXT PRIMARY KEY, receipt TEXT NOT NULL, metadata TEXT NOT NULL, diagnosis TEXT)')
        self.cx.commit()

    def ids(self):return {r[0] for r in self.cx.execute('SELECT query_id FROM cases')}

    def record(self, query, result, receipt, *, pdf_available, prior_prepared):
        metadata={'query_id':query['query_id'],'query_publication_id':query['query_publication_id'],
            'source_study_id':query['source_study_id'],'expected_decision':query['expected_decision'],
            'expected_study_id':query.get('expected_study_id'),'category_ids':query['category_ids'],
            'outcome':_outcome(query,result),'status':result['status'],'decision':result['decision'],'error':result.get('error'),
            'latency_seconds':result['latency_seconds'],'token_usage':result['token_usage'],
            'token_accounting':result['measurement']['token_accounting'],'tool_usage':result['tool_usage'],
            'incoming_pdf_available':pdf_available,'prior_prepared_source':prior_prepared}
        self.cx.execute('INSERT INTO cases VALUES (?,?,?,NULL)',
            (query['query_id'],str(receipt),canonical_json(metadata)))
        self.cx.commit()

    def result(self, receipt):
        path=self.directory/receipt
        value=json.loads(path.read_text())
        return read_blob(self.directory/'raw_capture',value['result'])

    def rows(self):
        for qid,receipt,metadata,diagnosis in self.cx.execute('SELECT * FROM cases ORDER BY query_id'):
            yield qid,receipt,json.loads(metadata),diagnosis


class MetricTotals:
    def __init__(self):
        self.counts=Counter();self.latencies=[];self.utility=[];self.correct=[]
        self.tokens=Counter();self.tools=Counter();self.routes=Counter();self.usage_incomplete=0
        self.roles=defaultdict(Counter);self.role_calls=Counter();self.role_coverage=defaultdict(Counter)

    def add(self, query, result):
        metrics=evaluate_predictions([query],[result])
        for name in ['query_count','completed_prediction_count','failed_prediction_count','existing_study_query_count',
                     'new_study_query_count','true_positive','false_positive','false_negative','true_negative']:
            self.counts[name]+=metrics[name]
        correct=_outcome(query,result)=='correct'
        self.counts['correct']+=correct
        self.counts['binary_correct']+=(result['status']=='completed' and ((result.get('decision') or {}).get('decision')=='match_existing')==(query['expected_decision']=='match_existing'))
        self.counts['existing_correct']+=correct and query['expected_decision']=='match_existing'
        self.counts['new_correct']+=correct and query['expected_decision']=='create_new'
        self.correct.append(int(correct))
        self.utility.append(1 if correct else 0 if _outcome(query,result)=='missed_existing_study' else -1)
        self.latencies.append(result['latency_seconds'])
        self.tokens.update({k:v for k,v in result['token_usage'].items() if isinstance(v,int)})
        self.tools.update({k:v for k,v in result['tool_usage'].items() if type(v) is int and k!='maximum_search_depth_per_route'})
        self.routes.update(result['tool_usage'].get('search_route_calls',{}))
        self.usage_incomplete+=not result['token_accounting'].get('usage_complete',False)
        for actor,role in result['token_accounting'].get('roles',{}).items():
            self.roles[actor].update(role['known_token_totals'])
            self.role_calls[actor]+=role['calls_observed']
            self.role_coverage[actor].update(role['field_coverage'])

    def summary(self, *, bootstrap=10000, seed=20261125):
        import numpy as np
        c=self.counts;n=c['query_count']
        ratio=lambda a,b:a/b if b else 0.0
        precision=ratio(c['true_positive'],c['true_positive']+c['false_positive'])
        recall=ratio(c['true_positive'],c['true_positive']+c['false_negative'])
        existing=ratio(c['existing_correct'],c['existing_study_query_count'])
        new=ratio(c['new_correct'],c['new_study_query_count'])
        result={**dict(c),'exact_outcome_accuracy':ratio(c['correct'],n),'binary_decision_accuracy':ratio(c['binary_correct'],n),
            'existing_study_accuracy':existing,'new_study_accuracy':new,
            'balanced_accuracy':(existing+new)/2 if c['existing_study_query_count'] and c['new_study_query_count'] else None,
            'precision':precision,'recall':recall,'f1':ratio(2*precision*recall,precision+recall),
            'new_study_precision':ratio(c['true_negative'],c['true_negative']+c['false_negative']),
            'new_study_recall':ratio(c['true_negative'],c['true_negative']+c['false_positive']),
            'mean_utility':ratio(sum(self.utility),n),'known_token_totals':dict(self.tokens),
            'cases_with_incomplete_usage':self.usage_incomplete,
            'usage_by_role':{actor:{'known_token_totals':dict(tokens),'calls_observed':self.role_calls[actor],'field_coverage':dict(self.role_coverage[actor])} for actor,tokens in self.roles.items()},'tool_counts':dict(self.tools),'search_route_calls':dict(self.routes),
            'latency_seconds':{'sum':sum(self.latencies),'mean':ratio(sum(self.latencies),n),
                'p50':float(np.percentile(self.latencies,50)) if n else None,
                'p95':float(np.percentile(self.latencies,95)) if n else None}}
        result['new_study_f1']=ratio(2*result['new_study_precision']*result['new_study_recall'],result['new_study_precision']+result['new_study_recall'])
        if n and bootstrap:
            rng=np.random.default_rng(seed);a=np.array(self.correct);u=np.array(self.utility);means=[];utilities=[]
            for start in range(0,bootstrap,100):
                indices=rng.integers(n,size=(min(100,bootstrap-start),n),dtype=np.int32)
                means.extend(a[indices].mean(axis=1));utilities.extend(u[indices].mean(axis=1))
            result['study_bootstrap_95_percentile']={'accuracy':np.percentile(means,[2.5,97.5]).tolist(),
                'mean_utility':np.percentile(utilities,[2.5,97.5]).tolist(),'replicates':bootstrap,'seed':seed,
                'interpretation':'Study-composition resampling, not repeated-model uncertainty or proof of population independence. Categories overlap.'}
        return result


TARGETED_AUDIT_POLICY = 'incorrect-existing-undisclosed-v1'


def retrieval_skip_record(query, result):
    if _outcome(query, result) == 'correct':
        status = 'skipped_correct'
    elif query['expected_decision'] != 'match_existing':
        status = 'skipped_new_study'
    elif normalize_trace(result, expected_study_id=query['expected_study_id'])['target_disclosed']:
        status = 'skipped_target_disclosed'
    else:
        return None
    return {'status': status, 'query_id': query['query_id'],
            'query_publication_id': query['query_publication_id'],
            'expected_study_id': query.get('expected_study_id')}


def diagnose_one(config, store, query, result, *, targeted=False):
    """Check exact indexed evidence, and run deep retrieval only where required."""
    study=store.studies[query['source_study_id']]
    needed={query['query_publication_id'],*study['publication_ids']}
    publications={pid:store.publications[pid] for pid in needed if pid in store.publications}
    # audit_index only reads this query and its companions. Full retrieval still
    # uses the full disk-backed corpus; no candidate pool is reduced here.
    index=audit_index([query],store.studies,publications,store)[0]
    retrieval = retrieval_skip_record(query, result) if targeted else None
    if retrieval is None:
        retrieval = audit_retrieval([query], store.publications, store,
                                    audit_top_k=config.failure_analysis.audit_top_k)[0]
    prediction={'query_id':query['query_id'],'query_publication_id':query['query_publication_id'],**result}
    diagnosis=classify_case(query,prediction,prediction,index,retrieval,
        agent_max_search_depth=config.agent.max_search_depth,
        manual_review_all_failures=config.failure_analysis.manual_review_all_failures)
    if targeted:
        diagnosis['retrieval_audit_status'] = retrieval.get('status', 'completed')
    return {'index':index,'retrieval':retrieval,'diagnosis':diagnosis}


def retry_request_timeouts(operation, check, *, attempts=3, on_timeout=None):
    for attempt in range(1, attempts + 1):
        check()
        try:
            return operation()
        except Exception as exc:
            if not is_request_timeout(exc):
                raise
            if on_timeout is not None:
                on_timeout(attempt, exc)
            if attempt == attempts:
                raise
            time.sleep(attempt)


def diagnose_with_retries(config, store, query, result, check, *, on_timeout=None, targeted=False):
    timeouts = []

    def record(attempt, exc):
        timeouts.append({'attempt': attempt, 'error_type': type(exc).__name__})
        if on_timeout is not None:
            on_timeout(attempt, exc)

    try:
        diagnostic = retry_request_timeouts(
            lambda: diagnose_one(config, store, query, result, targeted=targeted),
            check, on_timeout=record,
        )
    except Exception as exc:
        if not is_request_timeout(exc):
            raise
        unavailable = {'query_id': query['query_id'], 'status': 'unavailable_timeout'}
        diagnostic = {
            'index': dict(unavailable),
            'retrieval': dict(unavailable),
            'diagnosis': {**unavailable, 'outcome': _outcome(query, result), 'primary_cause': None},
        }
        if targeted:
            diagnostic['diagnosis']['retrieval_audit_status'] = 'unavailable_timeout'
    if timeouts:
        for record in diagnostic.values():
            record['audit_timeouts'] = timeouts
    return diagnostic


def atomic_gzip_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    with gzip.open(temp,'wt',encoding='utf-8') as f:f.write(canonical_json(value)+'\n')
    with temp.open('rb') as handle:
        os.fsync(handle.fileno())
    temp.replace(path)
    sync_directory(path.parent)
    sync_directory(path.parent.parent)


def export_and_report(ledger, query_by_id, guard, *, bootstrap=10000):
    """Full prediction/trace/audit content, streamed and gzip-compressed without clipping."""
    run=ledger.directory
    files=['predictions','traces','index_audit','retrieval_audit','diagnostic_cases','case_metrics']
    handles={name:gzip.open(run/(name+'.jsonl.gz.tmp'),'wt',encoding='utf-8') for name in files}
    groups=defaultdict(MetricTotals);categories=Counter();failures=Counter();audit_status=Counter()
    retrieval_status = Counter()
    try:
        for qid,receipt,metadata,diagnosis_path in ledger.rows():
            guard.check()
            result=ledger.result(receipt);query=query_by_id[qid]
            prediction={'query_id':qid,'query_publication_id':query['query_publication_id'],**result}
            for name in ['predictions','traces']:handles[name].write(canonical_json(prediction)+'\n')
            handles['case_metrics'].write(canonical_json(metadata)+'\n')
            if diagnosis_path is None:raise ValueError('Missing full-scope diagnosis')
            with gzip.open(run/diagnosis_path,'rt') as f:diagnostic=json.load(f)
            for name,key in [('index_audit','index'),('retrieval_audit','retrieval'),('diagnostic_cases','diagnosis')]:
                handles[name].write(canonical_json(diagnostic[key])+'\n')
            diagnosis=diagnostic['diagnosis']
            audit_status[diagnosis.get('status', 'completed')] += 1
            if 'retrieval_audit_status' in diagnosis:
                retrieval_status[diagnosis['retrieval_audit_status']] += 1
            if diagnosis['outcome']!='correct' and diagnosis.get('status') != 'unavailable_timeout':
                failures[diagnosis['primary_cause']]+=1
            categories.update(metadata['category_ids'])
            names=['all','label:'+metadata['expected_decision'],
                   'query_pdf:'+str(metadata['incoming_pdf_available']),
                   'prior_prepared:'+str(metadata['prior_prepared_source']),
                   *['category:'+c for c in metadata['category_ids']]]
            for name in names:groups[name].add(query,{**metadata,'token_accounting':metadata['token_accounting']})
    finally:
        for handle in handles.values():handle.close()
    for name in files:(run/(name+'.jsonl.gz.tmp')).replace(run/(name+'.jsonl.gz'))
    return {'groups':{name:group.summary(bootstrap=bootstrap) for name,group in sorted(groups.items())},
        'failure_categories':dict(failures),'diagnostic_status_counts':dict(audit_status),'category_memberships':dict(categories),
        'retrieval_audit_status_counts':dict(retrieval_status),
        'note':'MeSH categories overlap; denominators are explicit. Prior-prepared membership is conservative and is not proof every study was previously evaluated. Gzip exports are lossless; complete raw model/tool captures remain available.'}


def write_presentable_report(directory, report):
    """A compact thesis-facing view; complete numeric/raw artifacts remain separate."""
    overall=report['groups']['all']
    percent=lambda value:f'{value:.2%}' if value is not None else 'n/a'
    rows=[('Queries',str(overall['query_count'])),('Completed decisions',str(overall['completed_prediction_count'])),
        ('Exact assignment accuracy',percent(overall['exact_outcome_accuracy'])),
        ('Existing/new decision accuracy',percent(overall['binary_decision_accuracy'])),
        ('Always-create-new baseline accuracy',percent(report['baseline_always_create_new_accuracy'])),
        ('Existing-study accuracy',percent(overall['existing_study_accuracy'])),
        ('New-study accuracy',percent(overall['new_study_accuracy'])),
        ('Balanced accuracy',percent(overall['balanced_accuracy'])),
        ('Mean utility',f"{overall['mean_utility']:.4f}"),('Precision / recall / F1',
         ' / '.join(f'{overall[k]:.4f}' for k in ['precision','recall','f1'])),
        ('Known input / output tokens',f"{overall['known_token_totals'].get('input_tokens',0):,} / {overall['known_token_totals'].get('output_tokens',0):,}"),
        ('Cases with incomplete usage',str(overall['cases_with_incomplete_usage'])),
        ('Mean / p95 case latency',f"{overall['latency_seconds']['mean']:.1f} / {overall['latency_seconds']['p95']:.1f} seconds")]
    audit_status = report.get('diagnostic_status_counts')
    if audit_status is not None:
        rows.extend([
            ('Completed diagnostic audits', str(audit_status.get('completed', 0))),
            ('Diagnostic audits unavailable after timeouts', str(audit_status.get('unavailable_timeout', 0))),
        ])
    retrieval_status = report.get('retrieval_audit_status_counts')
    if retrieval_status:
        rows.extend([
            ('Completed deep retrieval audits', str(retrieval_status.get('completed', 0))),
            ('Cases diagnosed without deep retrieval', str(sum(
                count for status, count in retrieval_status.items() if status.startswith('skipped_')
            ))),
        ])
    domain_rows=[(name.removeprefix('category:'),str(m['query_count']),percent(m['exact_outcome_accuracy']),
                 f"{percent(m['existing_study_accuracy'])} ({m['existing_study_query_count']})" if m['existing_study_query_count'] else 'n/a',
                 f"{percent(m['new_study_accuracy'])} ({m['new_study_query_count']})" if m['new_study_query_count'] else 'n/a',
                 percent(m['balanced_accuracy']))
                 for name,m in report['groups'].items() if name.startswith('category:')]
    domain_headers = ['Category', 'N', 'Exact accuracy', 'Existing accuracy (N)', 'New accuracy (N)', 'Balanced accuracy']
    table=lambda header,data:'| '+' | '.join(header)+' |\n| '+' | '.join(['---']*len(header))+' |\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in data)
    pilot=report['cohort_count']!=32403
    caveat=('This is an infrastructure smoke test, not a generalization estimate.' if pilot else
            'This is a frozen-system Cochrane evaluation. It does not isolate an optimization, tool or architecture effect.')
    if 'partition' in report:
        caveat = f"Part {report['partition']['part']} of the frozen Cochrane evaluation. The combined report covers the full cohort."
    combined = report.get('completed_partitions')
    if combined:
        caveat = 'Full frozen Cochrane evaluation. Metrics and intervals were recomputed across both partitions.'
        rows.append(('Cumulative active runtime', f"{report['timing']['cumulative_active_seconds'] / 3600:.2f} hours"))
    if 'rq3_pilot' in report:
        caveat = 'This 1,000-query pilot estimates performance by MeSH domain and measures VM resources before the full benchmark.'
        resources = report['resources']
        rows.extend([
            ('Peak matcher RAM', f"{resources['peak_python_rss_bytes'] / 1024**2:.0f} MiB"),
            ('Peak Qdrant cgroup memory', f"{resources['peak_qdrant_cgroup_bytes'] / 1024**2:.0f} MiB"),
            ('Minimum available VM RAM', f"{resources['minimum_vm_available_bytes'] / 1024**2:.0f} MiB"),
            ('Allocated run artifacts', f"{resources['run_directory_allocated_bytes'] / 1024**3:.2f} GiB"),
        ])
    text=f'# Cochrane evaluation: {report["run_id"]}\n\n{caveat}\n\n'
    text+=table(['Measure','Value'],rows)+'\n## MeSH groups\n\nCategories overlap. Interpret existing/new balance alongside overall accuracy.\n\n'
    text+=table(domain_headers,domain_rows)
    text+='\n## Automatic failure diagnoses\n\n'+table(['Category','Count'],sorted(report['failure_categories'].items()))
    subtype_rows = [(category, subtype, count) for category, subtypes in sorted(report.get('failure_subcategories', {}).items())
                    for subtype, count in sorted(subtypes.items(), key=lambda item: (-item[1], item[0]))]
    subtype_headers = ['Category', 'Subcategory', 'Cases']
    if subtype_rows:
        text+='\n### Failure subcategories\n\n'+table(subtype_headers, subtype_rows)
    text+='''
These are programmatic diagnoses, not independently adjudicated clinical causes. Complete per-case outcomes, decisions, searches, inspections, comparison evidence, PDF results and errors are retained.

## Thesis interpretation

- Linkage performance: exact study assignment, existing/new accuracy, precision/recall/F1 and unchanged utility address matching quality. An existing/new decision alone does not establish the correct study.
- Generalization: MeSH results and conservative prior-prepared sensitivity groups address domain transfer. Categories overlap; source differences, class balance, PDF coverage and historical exposure limit direct comparison with Alessandro.
- Component ablation: tool-use counts and failures are observational. This single frozen-pair run does not identify a causal tool/subagent contribution; the earlier Alessandro experiments supply separate evidence.
- Study bootstrap intervals describe sensitivity to case composition, not repeated-model variability. Full-population coverage and prior exposure must be stated.
- Token totals are known reported usage; missing usage is not zero. Gemma has no paid inference charge here, and embedding calls are blocked.

## Original artifacts

- [Full metrics and uncertainty](metrics.json)
- [Complete predictions](predictions.jsonl.gz), [complete traces](traces.jsonl.gz), [case measurements](case_metrics.jsonl.gz)
- [Index checks](index_audit.jsonl.gz), [retrieval audits](retrieval_audit.jsonl.gz), [automatic diagnoses](diagnostic_cases.jsonl.gz)
- [Frozen run plan](plan.json), [progress/state](state.json), [raw model/tool captures](raw_capture/)

NDJSON exports are gzip-compressed losslessly. Read with Python `gzip.open(path, 'rt')`, or decompress on a machine with sufficient free space. No unique evidence or rationale was clipped for storage savings.
'''
    if combined:
        text = text.split('## Original artifacts')[0] + '''## Evidence

- [Combined metrics and intervals](metrics.json)
- [Combined per-case measurements](case_metrics.jsonl.gz)
- [Combined automatic diagnoses](diagnostic_cases.jsonl.gz)

The partition archives retain the complete predictions, traces, retrieval audits, and raw model and tool captures. The combined metrics file identifies both partitions and records the merge input checksums.
'''
    if retrieval_status:
        audit_note = ('All cases were eligible for trace-based diagnosis and index checks. '
                      'Rank-100 searches were reserved for incorrect existing-study cases whose reference study '
                      'never appeared in the matcher trace. Skipped cases have no audit rank.')
        text = text.replace('## Automatic failure diagnoses\n\n', f'## Automatic failure diagnoses\n\n{audit_note}\n\n')
    (directory/'report.md').write_text(text)
    def html_table(headers,data):
        return '<table><thead><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in data)+'</tbody></table>'
    page='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Cochrane evaluation</title><style>body{font:16px system-ui;max-width:1050px;margin:40px auto;padding:0 20px;color:#172a35;background:#fafcfd}h1,h2{color:#174d60}table{border-collapse:collapse;width:100%;margin:22px 0;background:white}th,td{text-align:left;padding:10px;border-bottom:1px solid #dce6ea}th{background:#e5f0f5}a{color:#075d83}p{line-height:1.6}.note{padding:18px;background:#eef4ee;border-left:4px solid #477054}</style>'
    page+='<h1>Cochrane frozen-system evaluation</h1><p>'+html.escape(report['run_id'])+'</p><p class="note">'+html.escape(caveat)+'</p>'
    page+=html_table(['Measure','Value'],rows)+'<h2>MeSH groups</h2><p>Categories overlap. Overall accuracy is sensitive to the existing/new class balance.</p>'+html_table(domain_headers,domain_rows)
    page+='<h2>Automatic failure diagnoses</h2>'
    if retrieval_status:
        page+='<p>'+html.escape(audit_note)+'</p>'
    page+=html_table(['Category','Count'],sorted(report['failure_categories'].items()))
    if subtype_rows:
        page+='<h3>Failure subcategories</h3>'+html_table(subtype_headers, subtype_rows)
    page+='<p>These categories are automatic diagnoses, not clinical adjudications. Tool counts show association, not causal component effects.</p><h2>Inspect the evidence</h2><p><a href="metrics.json">All metrics and intervals</a> · <a href="report.md">Detailed report and interpretation</a> · <a href="case_metrics.jsonl.gz">Per-case measurements</a> · <a href="diagnostic_cases.jsonl.gz">Failure evidence</a>'
    if combined:
        page+='</p><p>The partition archives retain the complete predictions, traces, retrieval audits, and raw model and tool captures.</p></html>'
    else:
        page+=' · <a href="raw_capture/">Raw captures</a></p><p>Complete prediction, trace and audit exports are gzip-compressed without clipping. Missing usage is not interpreted as zero.</p></html>'
    (directory/'report.html').write_text(page)
