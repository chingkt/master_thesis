"""Resumable Gemma full matcher: original main seed/C6 versus Gemma C8/C6.

Default runs 2,000 source queries per arm (4,000 evaluations). --prepare-only
and --check-only are offline. --preflight does read-only service/PDF checks.
Ctrl+C preserves fsynced results; wait for Paused safely, then use the same command.
"""
import argparse
from collections import Counter
import fcntl
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_matcher import frozen_pair_evaluation as prep
from study_matcher.io import read_json, read_jsonl, write_json, write_text


def checked_predictions(directory,expected,*,complete):
    predictions=directory/'predictions.jsonl'
    traces=directory/'traces.jsonl'
    rows=list(read_jsonl(predictions)) if predictions.exists() else []
    trace_rows=list(read_jsonl(traces)) if traces.exists() else []
    ids=[r['query_id'] for r in rows]
    trace_ids=[r['query_id'] for r in trace_rows]
    if len(set(ids))!=len(ids) or ids!=trace_ids or not set(ids)<=expected:
        raise ValueError('Saved predictions/traces disagree or contain duplicate/unexpected queries; preserve for inspection')
    if complete and set(ids)!=expected:
        raise ValueError('Completed arm has missing predictions')
    return rows


def write_stratum_report(config,plan):
    """Offline accuracy/utility statistics; all strata are explicitly development data."""
    import numpy as np
    from study_matcher.statistical_comparison import _decision_correct,_mcnemar_exact
    queries={q['query_id']:q for q in read_jsonl(config.sample_dir/'benchmark_queries.jsonl')}
    predictions={arm:{r['query_id']:r for r in checked_predictions(config.runs_dir/run,set(queries),complete=True)}
        for arm,run in prep.RUN_IDS.items()}
    diagnoses={arm:{r['query_id']:r for r in read_jsonl(config.runs_dir/run/'diagnostic_cases.jsonl')}
        for arm,run in prep.RUN_IDS.items()}
    summaries={}
    for group,ids in plan['lineage']['groups'].items():
        pairs=[]
        changed=[]
        for qid in ids:
            scores=[]
            correct=[]
            for arm in ['baseline','c8']:
                p=predictions[arm][qid]
                ok=_decision_correct(queries[qid],p)
                missed=(p['status']=='completed' and queries[qid]['expected_decision']=='match_existing'
                    and (p.get('decision') or {}).get('decision')=='create_new')
                correct.append(int(ok))
                scores.append(1 if ok else 0 if missed else -1)
            pairs.append([*correct,*scores])
            changed.append({'query_id':qid,'baseline_correct':bool(correct[0]),'c8_correct':bool(correct[1]),
                'baseline_utility':scores[0],'c8_utility':scores[1],
                'baseline_cause':diagnoses['baseline'][qid].get('primary_cause'),
                'c8_cause':diagnoses['c8'][qid].get('primary_cause')})
        a=np.array(pairs,dtype=float)
        delta=a[:,[1,3]]-a[:,[0,2]]
        rng=np.random.default_rng(20261106)
        strata=[np.array([i for i,qid in enumerate(ids) if (queries[qid]['expected_decision']=='match_existing')==existing]) for existing in [True,False]]
        boot=[]
        for _ in range(40):
            sampled=np.concatenate([rng.choice(s,size=(500,len(s)),replace=True) for s in strata if len(s)],axis=1)
            boot.append(delta[sampled].mean(axis=1))
        ci=np.quantile(np.concatenate(boot),[.025,.975],axis=0)
        fixes=int((delta[:,0]==1).sum());regressions=int((delta[:,0]==-1).sum())
        summaries[group]={'queries':len(ids),'baseline_accuracy':float(a[:,0].mean()),'c8_accuracy':float(a[:,1].mean()),
            'baseline_utility':float(a[:,2].mean()),'c8_utility':float(a[:,3].mean()),
            'accuracy_delta':float(delta[:,0].mean()),'utility_delta':float(delta[:,1].mean()),
            'accuracy_delta_95_ci':ci[:,0].tolist(),'utility_delta_95_ci':ci[:,1].tolist(),
            'fixes':fixes,'regressions':regressions,'mcnemar_exact_p':_mcnemar_exact(regressions,fixes),
            'fixed_categories':dict(Counter(c['baseline_cause'] or 'unclassified' for c in changed if c['c8_correct'] and not c['baseline_correct'])),
            'regressed_categories':dict(Counter(c['c8_cause'] or 'unclassified' for c in changed if c['baseline_correct'] and not c['c8_correct']))}
        write_json(prep.EXPERIMENT/f'paired_cases_{group}.json',changed)
    summary={'scope':plan['scope'],'strata':summaries,'bootstrap_resamples':20000,'bootstrap_seed':20261106,
        'bootstrap':'Paired source-study resampling, stratified by expected existing/new decision; exploratory multiple strata.',
        'utility':'correct +1; missed existing 0; false/wrong match and execution failure -1'}
    write_json(prep.EXPERIMENT/'stratum_results.json',summary)
    lines=['# Frozen main-agent C8 versus original seed, comparison C6 fixed','',plan['scope'],'',
        '| Query group | N | Seed accuracy | C8 accuracy | Seed utility | C8 utility | Fixes / regressions |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for group,r in summaries.items():
        lines.append(f'| {group} | {r["queries"]} | {r["baseline_accuracy"]:.1%} | {r["c8_accuracy"]:.1%} | {r["baseline_utility"]:.3f} | {r["c8_utility"]:.3f} | {r["fixes"]} / {r["regressions"]} |')
    lines+=['','See stratum_results.json for paired 95% accuracy/utility intervals, exact McNemar tests and failure categories. '
        'Training and validation are reused optimization data. Remaining queries are historically successful controls, not an untouched random test. '
        'Historical failures are case identities, not an expectation that they still fail. No analyst, reflector, OpenRouter or embedding calls occur in this experiment.']
    write_text(prep.EXPERIMENT/'report.md','\n'.join(lines)+'\n')
    return summary


def execute(config,plan):
    from study_matcher.runner import run_sample
    from study_matcher.vector_store import StudyVectorStore
    from study_matcher.cli import evaluate_run
    from study_matcher.statistical_comparison import compare_runs
    expected=set(plan['lineage']['groups']['all'])
    state_path=prep.EXPERIMENT/'state.json'
    state=read_json(state_path) if state_path.exists() else {'status':'prepared','completed_arms':[]}
    if state['status']=='completed':
        print('Experiment already completed; no evaluations restarted. '+str(prep.EXPERIMENT/'report.md'))
        return 0
    from study_matcher.evaluation_timing import EvaluationTiming
    from study_matcher.thesis_measurements import snapshot_sources,audit_run,write_thesis_tables,integrity_manifest
    timing=EvaluationTiming(prep.EXPERIMENT)
    store=None
    try:
        with timing.phase('source_snapshot'):
            snapshot_sources(prep.EXPERIMENT,plan)
        with timing.phase('preflight'):
            prep.preflight(config,plan)
        store=StudyVectorStore(config,embedding_client=prep.StoredOnly())
        for arm,prompt in [('baseline',prep.BASELINE),('c8',prep.FROZEN)]:
            directory=config.runs_dir/prep.RUN_IDS[arm]
            checked_predictions(directory,expected,complete=arm in state['completed_arms'])
            if arm in state['completed_arms']:continue
            state.update(status='running',active_arm=arm)
            write_json(state_path,state)
            print('Running '+prep.RUN_IDS[arm]+'; paid embeddings blocked.',flush=True)
            before=len(checked_predictions(directory,expected,complete=False))
            with timing.phase('evaluation_pipeline',arm=arm,completed_before=before) as phase:
                run_sample(config,run_id=prep.RUN_IDS[arm],resume=True,vector_store=store,
                    query_ids=expected,manager_prompt=prompt.read_text(),comparison_prompt=prep.COMPARISON.read_text(),capture_raw=True)
                phase['completed_queries_after']=len(checked_predictions(directory,expected,complete=True))
                write_json(directory/'metrics.json',evaluate_run(config,prep.RUN_IDS[arm]))
            with timing.phase('raw_capture_audit',arm=arm):
                audit_run(directory,expected_ids=expected,require_complete=True)
            state['completed_arms'].append(arm)
            write_json(state_path,state)
        comparison_id=prep.EXPERIMENT_ID+'-paired'
        # A fully written compare-runs receipt is reusable after interruption.
        target=config.paths.work_dir/'comparisons'/comparison_id
        if not (target/'report.md').exists():
            if target.exists():
                # Preserve an interrupted report, then rebuild offline; never
                # rerun the expensive matcher merely to regenerate a report.
                from datetime import datetime,timezone
                target.rename(target.with_name(target.name+'-partial-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')))
            with timing.phase('paired_report'):
                compare_runs(config,baseline_run=prep.RUN_IDS['baseline'],challenger_run=prep.RUN_IDS['c8'],
                    comparison_id=comparison_id,version_summary_file=prep.EXPERIMENT/'version_summary.json',bootstrap_resamples=20000)
        with timing.phase('stratum_report'):
            write_stratum_report(config,plan)
        with timing.phase('thesis_measurement_tables'):
            write_thesis_tables(config,plan,prep.EXPERIMENT)
        with timing.phase('artifact_integrity_manifest'):
            integrity_manifest(config,prep.EXPERIMENT,plan)
        state.update(status='completed',active_arm=None,comparison_id=comparison_id)
        write_json(state_path,state)
        print('Complete. '+str(prep.EXPERIMENT/'report.md'))
        return 0
    except KeyboardInterrupt:
        state.update(status='paused')
        write_json(state_path,state)
        print('\nPaused safely. Completed records remain saved. Use the same command to resume.',flush=True)
        return 130
    except BaseException:
        state.update(status='failed')
        write_json(state_path,state)
        raise
    finally:
        if store is not None:store.client.close()
        timing.finish(state['status'],runs_dir=config.runs_dir,run_ids=prep.RUN_IDS,workers=config.agent.evaluation_workers)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only',action='store_true')
    mode.add_argument('--check-only',action='store_true')
    mode.add_argument('--preflight',action='store_true')
    mode.add_argument('--audit-only',action='store_true',help='Validate/export saved raw records without model calls')
    args=parser.parse_args()
    if args.prepare_only:
        _,plan=prep.prepare()
        print('Prepared, not launched: '+str(prep.EXPERIMENT/'plan.json'))
        print(json_summary(plan));return 0
    config,plan=prep.validate_plan()
    print(json_summary(plan),flush=True)
    if args.check_only:return 0
    if args.preflight:
        print(prep.preflight(config,plan));return 0
    if args.audit_only:
        from study_matcher.thesis_measurements import audit_run
        for arm,run in prep.RUN_IDS.items():
            directory=config.runs_dir/run
            if directory.exists():print(arm,audit_run(directory,expected_ids=set(plan['lineage']['groups']['all'])))
        return 0
    with (prep.EXPERIMENT/'execution.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:parser.error('Experiment already running; do not start another process')
        return execute(config,plan)


def json_summary(plan):
    return '2,000 identical queries per arm; 4,000 Gemma matcher evaluations; all 316 historical failures included; full text ON. No paid calls.'


if __name__=='__main__':
    raise SystemExit(main())
