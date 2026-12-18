"""Prepare/run/resume the frozen Cochrane benchmark; no embeddings or optimization.

Default: verify and save a plan only. --execute enables Gemma inference.
--limit is only for a separately named infrastructure smoke test.
--part selects one of two complementary partitions of the full benchmark.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import gzip
import json
import math
import os
import platform
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import tomllib
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_matcher.agent import run_query, effective_manager_prompt, effective_comparison_prompt
from study_matcher.config import load_config
from study_matcher.cochrane_full_run import TARGETED_AUDIT_POLICY, RunLedger, diagnose_with_retries, retry_request_timeouts, atomic_gzip_json, export_and_report, write_presentable_report, session_timing, all_attempt_wire_usage
from study_matcher.cochrane_partitions import FULL_RUN_ID, PARTITION_SEED, cohort_fingerprint, seal_merge_inputs
from study_matcher.disk_backed_corpus import DiskStudyVectorStore, build_corpus
from study_matcher.execution_capture import recording_case, replay_completed_case, finish_case
from study_matcher.runner import _dependency_versions, _git_state
from study_matcher.io import is_request_timeout, read_json, read_jsonl, write_json, sha256_file, sha256_text, canonical_json, repair_append_log
from index_cochrane_full import MemoryGuard, Paused
from prepare_cochrane_disk_runtime import StoredOnly


# Only this previously deployed source snapshot can be upgraded in place.
PRE_DURABILITY_HASHES = {
    'scripts/run_cochrane_full_evaluation.py': '223de33eb1fb907fb6e9dc7cb38ef0185bfd0410eb157ed59e82a2f7894a4f0e',
    'scripts/index_cochrane_full.py': '358f1ed1b3c810a39c7a8336dd34682c9f95e07f3710f355a352ca1d24d0b49b',
    'src/study_matcher/execution_capture.py': '106d156ba4dccb784152104c12be3945ce0d65728f7fc698d585a3289e8a415d',
    'src/study_matcher/cochrane_full_run.py': 'baa25cc633011cb27abab96e29a4aa4ddf4368faf98ebe74cc1a4a13bf6ed703',
    'src/study_matcher/io.py': '6e0617b1039bcbd5637a1349b328dcae859bae3f42a68ace0e2f4a81ef984e5e',
}


PRE_TIMEOUT_HASHES = {
    'scripts/run_cochrane_full_evaluation.py': '913d268771d998676bab08b6ee9639c9ae0b4ac4675ed5af86dfdabbd6a91e44',
    'src/study_matcher/cochrane_full_run.py': 'bdd4f9c0a90cdb5aa8edc1ddb54aac4de73a2aa70fc52e938620e7469cfd2a00',
    'src/study_matcher/agent.py': 'a14ba78c24d031e784f858c0f687b29bab5a1461bb94749012dff0aa574a2e37',
    'src/study_matcher/io.py': '11782a503e080b6644e0e76341d9f13df3db602c0c24dfc394c7bdbb2501bf0a',
}


PRE_WORKER_HASHES = {
    'scripts/run_cochrane_full_evaluation.py': 'd39a80d1bd62ea7ba2b14eafeedb831ea852cf5af663a704eec88820ccf07592',
    '.cache/study_matcher/cochrane_runtime_preflight/readiness.json': '77a28bca17eb9cd274124a844f28e14673ca3037fce56278a7122d58d6a111fe',
}


PRE_TARGETED_AUDIT_HASHES = {
    'scripts/run_cochrane_full_evaluation.py': 'f3f5a0f31bec54eaf8302a106925295a19833e6eb3c9f7b744b82acc50343183',
    'src/study_matcher/cochrane_full_run.py': '136e5a4d4eac89cae52a71c49c065abd513d5b91abb1ed7ede4783074eec2a20',
    'src/study_matcher/cochrane_partitions.py': 'b011e3b089e7cae2bff6f5ac94a20e834dfe0d41ff84545b30dcc56626fbe014',
    'src/study_matcher/failure_analysis.py': '28c0a71ff3d61c36a0c8b573c6c22aec3c3a83121fb30ff8269b1be35df725d9',
    '.cache/study_matcher/cochrane_runtime_preflight/readiness.json': '1ccb7e6e79951a487821c0c0acc7bb0a6c1b473d2d730e4e87096b2fca8a73fc',
}


def persist_plan(path, plan, *, durability_upgrade=False, timeout_upgrade=False,
                 worker_upgrade=False, targeted_audit_upgrade=False):
    if path.exists():
        previous = read_json(path)
        if previous == plan:
            return
        old_sources = previous['source_hashes']
        upgrades = [(enabled, name, hashes) for enabled, name, hashes in (
            (targeted_audit_upgrade, 'targeted-audit', PRE_TARGETED_AUDIT_HASHES),
            (worker_upgrade, 'workers', PRE_WORKER_HASHES),
            (timeout_upgrade, 'timeout', PRE_TIMEOUT_HASHES),
            (durability_upgrade, 'durability', PRE_DURABILITY_HASHES),
        ) if enabled]
        if len(upgrades) != 1:
            raise ValueError('Resume protocol/source identity mismatch')
        _, upgrade, expected = upgrades[0]
        revised = {**previous, 'source_hashes': {
            **old_sources, **{k: plan['source_hashes'].get(k) for k in expected},
        }}
        if worker_upgrade and previous.get('worker_ceiling') == 3 and previous.get('partition'):
            revised['worker_ceiling'] = 4
        if targeted_audit_upgrade and previous.get('partition'):
            revised['retrieval_audit_policy'] = TARGETED_AUDIT_POLICY
        if (not all(old_sources.get(k) == v for k, v in expected.items())
                or revised != plan):
            raise ValueError('Resume protocol/source identity mismatch')
        archived = path.parent / f"plan-before-{upgrade}-{sha256_file(path)}.json"
        write_json(archived, previous)
    write_json(path, plan)


def check_service(operation, guard, name):
    try:
        return retry_request_timeouts(operation, guard.check)
    except Exception as exc:
        if not is_request_timeout(exc):
            raise
        raise Paused(f'{name} preflight timed out after three attempts. Resume when reachable.') from exc


def utc():return datetime.now(timezone.utc).isoformat()


def bounded_results(items, function, workers, check):
    """Only `workers` futures exist; never queue 32k large model results in RAM."""
    iterator=iter(items)
    with ThreadPoolExecutor(max_workers=workers,thread_name_prefix='cochrane-evaluation') as pool:
        pending={}
        def submit():
            try:item=next(iterator)
            except StopIteration:return False
            pending[pool.submit(function,item)]=item
            return True
        for _ in range(workers):
            if not submit():break
        while pending:
            check()
            ready,_=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
            for future in ready:
                item=pending.pop(future)
                yield item,future.result()
                check();submit()


def choose_scope(queries, limit, excluded):
    if limit is None:
        if excluded:raise ValueError('Full evaluation must retain all 32,403 queries')
        return queries
    if limit<2:raise ValueError('Smoke test needs at least two queries')
    pool=sorted((q for q in queries if q['query_id'] not in excluded),
                key=lambda q:sha256_text('cochrane-concurrency-v1:'+q['query_id']))
    selected=[]
    for kind in ['match_existing','create_new']:
        selected.extend([q for q in pool if q['expected_decision']==kind][:limit//2])
    selected.extend(q for q in pool if q not in selected and len(selected)<limit)
    if len(selected)!=limit:raise ValueError('Smoke scope incomplete')
    return selected


RQ3_SEED = 'cochrane-rq3-proportional-v1'


def rq3_sample(queries, size=1000, *, seed=RQ3_SEED):
    """Allocate proportionally across reference class and exact MeSH membership."""
    if not 0 < size <= len(queries):
        raise ValueError('Pilot size exceeds the available cohort')
    strata = defaultdict(list)
    for query in queries:
        strata[query['expected_decision'], tuple(sorted(query['category_ids']))].append(query)
    quotas = {key: divmod(size * len(rows), len(queries)) for key, rows in strata.items()}
    remaining = size - sum(count for count, _ in quotas.values())
    extra = set(sorted(quotas, key=lambda key: (-quotas[key][1], key))[:remaining])
    selected = set()
    for key, rows in strata.items():
        ranked = sorted(rows, key=lambda query: sha256_text(seed + ':' + query['source_study_id']))
        selected.update(q['query_id'] for q in ranked[:quotas[key][0] + (key in extra)])
    if len(selected) != size:
        raise ValueError('Pilot query IDs are not unique')
    return [query for query in queries if query['query_id'] in selected]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--pause',action='store_true',help='Request graceful pause at a checkpoint')
    p.add_argument('--run-id',default=FULL_RUN_ID)
    p.add_argument('--part', type=int, choices=[1, 2], help='Run the specified half of the full cohort')
    upgrades = p.add_mutually_exclusive_group()
    upgrades.add_argument('--resume-durability-upgrade', action='store_true', help='Accept the verified checkpoint-only source upgrade once')
    upgrades.add_argument('--resume-timeout-upgrade', action='store_true', help='Accept the verified timeout-recovery upgrade once')
    upgrades.add_argument('--resume-worker-upgrade', action='store_true', help='Accept the verified partition worker upgrade once')
    upgrades.add_argument('--resume-targeted-audit-upgrade', action='store_true', help='Accept the verified partition retrieval audit upgrade once')
    p.add_argument('--workers',type=int,choices=[1,2,3,4],default=2)
    p.add_argument('--limit',type=int)
    p.add_argument('--rq3-pilot', action='store_true', help='Run the proportional 1,000-query MeSH pilot')
    p.add_argument('--exclude-pilot',action='store_true',help='Smoke tests only; avoid the earlier six queries')
    args=p.parse_args()
    if (args.workers > 2 or args.resume_worker_upgrade or args.resume_targeted_audit_upgrade) and not args.part:
        p.error('Tiered inference and partition upgrades require --part')
    if args.part:
        if args.limit is not None or args.rq3_pilot or args.exclude_pilot or args.run_id != FULL_RUN_ID:
            p.error('--part uses the full benchmark configuration and a fixed part run ID')
        args.run_id = f'{FULL_RUN_ID}-part-{args.part}'
    elif args.run_id in {f'{FULL_RUN_ID}-part-{part}' for part in (1, 2)}:
        p.error('Use --part to select a partition run ID')
    if args.rq3_pilot and (args.limit is not None or args.exclude_pilot):
        p.error('Use --rq3-pilot without --limit or --exclude-pilot')
    if args.rq3_pilot:
        args.limit = 1000
        if args.run_id == 'cochrane-mesh-full-c2-c7-v1':
            args.run_id = 'cochrane-rq3-pilot-1000-v1'
    if Path(args.run_id).name!=args.run_id or args.run_id in {'.','..'}:p.error('Plain run ID required')
    if args.limit and args.run_id=='cochrane-mesh-full-c2-c7-v1':p.error('Use a distinct run ID for smoke tests')
    c=load_config(ROOT/'configs/matcher.cochrane-full.toml')
    directory=c.runs_dir/args.run_id;directory.mkdir(parents=True,exist_ok=True)
    if args.pause:
        (directory/'PAUSE').touch();print('Graceful pause requested');return
    with ExitStack() as locks:
        if args.limit is None:
            full_lock = locks.enter_context((c.runs_dir / (FULL_RUN_ID + '.lock')).open('a'))
            fcntl.flock(full_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock = locks.enter_context((directory/'execution.lock').open('a'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stop=threading.Event()
        for sig in [signal.SIGINT,signal.SIGTERM]:signal.signal(sig,lambda *_:stop.set())
        guard=MemoryGuard(directory,stop,'/sys/fs/cgroup/system.slice/docker-be9b08aa63bc627c50e34db298d96b7c090f02a843bbf6c97d4699209f73a0f1.scope', rss_limit_mib=1536)
        ledger=None;store=None
        state_path=directory/'state.json'
        state=read_json(state_path) if state_path.exists() else {'run_id':args.run_id}
        if state.get('status')=='completed':
            print(json.dumps(state,indent=2));return
        (directory/'PAUSE').unlink(missing_ok=True)
        started=time.monotonic();session_started_utc=utc();session_id=uuid.uuid4().hex;session_recorded=False
        phase='setup';phase_clock=started;phase_seconds={}
        def mark_phase(name):
            nonlocal phase,phase_clock
            now=time.monotonic();phase_seconds[phase]=phase_seconds.get(phase,0)+now-phase_clock
            phase=name;phase_clock=now
        try:
            for name in ('resources.jsonl', 'sessions.jsonl'):
                repair_append_log(directory / name)
            guard.start()
            state.update(status='preflight', updated_utc=utc())
            state.pop('pause_reason', None)
            state.pop('error_type', None)
            write_json(state_path, state)
            pilot=c.runs_dir/'cochrane-full-c2-c7-pilot-v1'
            if read_json(pilot/'pilot_validation.json')['status']!='passed':raise ValueError('Six-case readiness pilot has not passed')
            manifest=read_json(c.sample_dir/'manifest.json')
            if manifest['config_hash']!=c.config_hash:raise ValueError('Prepared config changed')
            for name,digest in manifest['outputs'].items():
                if sha256_file(c.sample_dir/name)!=digest:raise ValueError('Prepared input changed')
            index=read_json(c.sample_dir/'index_manifest.json')
            if (index['indexed_publication_count'],index['indexed_vector_count'])!=(100892,504460):raise ValueError('Incomplete index')
            raw=tomllib.loads(c.config_path.read_text())['full_evaluation']
            prompts={r:(c.config_path.parent/raw[r+'_prompt']).resolve().read_text() for r in ['main','comparison']}
            if any(sha256_text(t)!=raw[r+'_prompt_sha256'] for r,t in prompts.items()):raise ValueError('Frozen prompt changed')
            if effective_manager_prompt(c,prompts['main'])!=prompts['main'] or effective_comparison_prompt(c,prompts['comparison'])!=prompts['comparison']:
                raise ValueError('Frozen effective prompt changed')
            if c.agent.decision_guidelines_enabled or not c.agent.comparison_enabled or c.evidence.full_text_owner!='comparison':raise ValueError('Wrong architecture')
            database=c.paths.work_dir/'cochrane_runtime_preflight/corpus.sqlite3'
            build_corpus(c.sample_dir,database,guard.check)
            store=DiskStudyVectorStore(c,database,embedding_client=StoredOnly())
            live=check_service(lambda: store.client.get_collection(store.collection_name), guard, 'Qdrant')
            if live.points_count!=100892 or str(live.status)!='green':raise ValueError('Full collection not ready')
            if (live.config.metadata or {}).get('streaming_job_fingerprint')!=index['job_fingerprint']:
                raise ValueError('Live collection differs from the prepared index provenance')
            if set(live.config.params.vectors)!=set(index['vector_names']) or any(v.size!=c.embedding.dimensions for v in live.config.params.vectors.values()):
                raise ValueError('Live named-vector schema mismatch')
            all_queries=list(read_jsonl(c.sample_dir/'benchmark_queries.jsonl'))
            if len(all_queries)!=32403 or len({q['query_id'] for q in all_queries})!=32403 or len({q['source_study_id'] for q in all_queries})!=32403:
                raise ValueError('Query/source-study uniqueness or coverage failed')
            if sum(q['expected_decision']=='match_existing' for q in all_queries)!=7771:raise ValueError('Reference class count changed')
            excluded={r['query']['query_id'] for r in read_json(pilot/'pilot_plan.json')['selection']} if args.exclude_pilot else set()
            selected = rq3_sample(all_queries) if args.rq3_pilot else choose_scope(all_queries,args.limit,excluded)
            if args.part:
                first_ids = {q['query_id'] for q in rq3_sample(
                    all_queries, (len(all_queries) + 1) // 2, seed=PARTITION_SEED,
                )}
                selected = [q for q in all_queries if (q['query_id'] in first_ids) == (args.part == 1)]
            storage_path=c.paths.work_dir/'cochrane_runtime_preflight/storage_budget.json'
            if args.limit is None:
                storage=read_json(storage_path)
                readiness_path=c.paths.work_dir/'cochrane_runtime_preflight/readiness.json'
                readiness=read_json(readiness_path)
                if readiness['status']!='ready_not_started':raise ValueError('Readiness audit has not passed')
                for name,digest in readiness['source_hashes'].items():
                    if sha256_file(ROOT/name)!=digest:raise ValueError('Readiness implementation changed: '+name)
                concurrent=c.runs_dir/'cochrane-full-concurrency-pilot-v1'
                if read_json(concurrent/'state.json')['status']!='completed':raise ValueError('Two-worker memory smoke test not completed')
                stat=os.statvfs(directory)
                already_allocated=int(subprocess.run(['du','-sk',str(directory)],capture_output=True,text=True,check=True).stdout.split()[0])*1024
                projected = storage['stress_1_5_projection_bytes']
                if args.part:
                    ratio = len(selected) / len(all_queries)
                    fixed = storage['fixed_artifact_allowance_bytes']
                    projected = fixed + ratio * (projected - fixed)
                    # Needed only before the first start. The frozen budget and live
                    # memory/disk guards remain in effect when a part resumes.
                    inode_budget = math.ceil(1.5 * storage['projected_inodes'] * ratio) + 10_000
                    if not (directory / 'cases.sqlite3').exists() and stat.f_favail < inode_budget:
                        raise ValueError('Insufficient free inodes for this partition')
                remaining_projected=max(0,projected-already_allocated)
                if stat.f_bavail*stat.f_frsize < remaining_projected+20*1024**3:
                    raise ValueError('Insufficient storage for stress projection plus 20 GiB reserve')
                if not storage['stress_inodes_plus_10000_reserve_fit']:raise ValueError('Insufficient raw-capture inode headroom')
            by_id={q['query_id']:q for q in selected}
            prior_path=ROOT/'thesis/evidence/cochrane_prior_prepared_sources_2026-11-23.json'
            prior=set(read_json(prior_path)['prior_prepared_study_ids'])
            sources=[Path(__file__),ROOT/'scripts/index_cochrane_full.py',ROOT/'scripts/prepare_cochrane_disk_runtime.py',
                c.config_path,prior_path,pilot/'pilot_validation.json',pilot/'storage_verification.json',
                c.sample_dir/'manifest.json',c.sample_dir/'index_manifest.json',*sorted((ROOT/'src/study_matcher').glob('*.py'))]
            plan={'schema':'cochrane-full-frozen-evaluation-v1','config_hash':c.config_hash,
                'source_hashes':{str(path.relative_to(ROOT)):sha256_file(path) for path in sources},
                'query_ids':[q['query_id'] for q in selected],'query_count':len(selected),
                'prompts':{r:sha256_text(t) for r,t in prompts.items()},'worker_ceiling':4 if args.part else 2,'configured_workers':c.agent.evaluation_workers,
                'paid_embeddings_blocked':True,'raw_capture':'complete lossless content-addressed gzip',
                'export_policy':'Full prediction, trace and audit NDJSON, gzip-compressed without content removal',
                'audit_depth':c.failure_analysis.audit_top_k,'prior_prepared_source_count':len(prior),
                'software':{'python':sys.version,'dependencies':_dependency_versions()},'task_model':{'provider':c.agent.provider,'model':c.agent.model,'base_url':c.agent.base_url},
                'query_rule':raw['query_rule'],'pdf_eligibility_required':False,'full_retrieval_publications':100892,
                'interpretation':'Frozen-system Cochrane generalization evaluation; no optimization. Study-composition uncertainty; known earlier prepared exposures reported separately. No new ablation effect is identified.'}
            if args.limit is None:
                plan['source_hashes'][str(storage_path.relative_to(ROOT))]=sha256_file(storage_path)
                plan['source_hashes'][str(readiness_path.relative_to(ROOT))]=sha256_file(readiness_path)
                plan['source_hashes'][str((c.runs_dir/'cochrane-full-concurrency-pilot-v1/derived_revision.json').relative_to(ROOT))]=sha256_file(c.runs_dir/'cochrane-full-concurrency-pilot-v1/derived_revision.json')
            if args.rq3_pilot:
                plan['sampling'] = {'seed': RQ3_SEED, 'method': 'Proportional allocation by reference class and exact MeSH membership over the full corrected cohort'}
            if args.part:
                plan['retrieval_audit_policy'] = TARGETED_AUDIT_POLICY
                plan['partition'] = {
                    'part': args.part,
                    'seed': PARTITION_SEED,
                    'cohort_count': len(all_queries),
                    'cohort_ids_sha256': cohort_fingerprint(q['query_id'] for q in all_queries),
                }
            path=directory/'plan.json'
            if args.resume_targeted_audit_upgrade and path.exists() and 'retrieval_audit_policy' not in read_json(path):
                if (directory/'diagnostics').exists():
                    raise ValueError('The audit upgrade requires a checkpoint before diagnostics')
            persist_plan(path, plan, durability_upgrade=args.resume_durability_upgrade,
                         timeout_upgrade=args.resume_timeout_upgrade, worker_upgrade=args.resume_worker_upgrade,
                         targeted_audit_upgrade=args.resume_targeted_audit_upgrade)
            if not args.execute:
                state.update(status='ready_not_started',query_count=len(selected),recommended_workers=args.workers);write_json(state_path,state)
                print(json.dumps(state,indent=2),flush=True);return
            ledger=RunLedger(directory);done=ledger.ids()
            if not done<=by_id.keys():raise ValueError('Unexpected recorded query')
            if len(done) < len(selected):
                import requests

                def get_models():
                    response = requests.get(
                        c.agent.base_url.rstrip('/')+'/models',
                        headers={'Authorization':'Bearer '+os.environ[c.agent.api_key_env]},timeout=15,
                    )
                    response.raise_for_status()
                    return response

                response = check_service(get_models, guard, 'Gemma')
                if c.agent.model not in [m['id'] for m in response.json()['data']]:raise ValueError('Configured model unavailable')
            with (directory/'sessions.jsonl').open('a') as f:f.write(canonical_json({'event':'session_started','session_id':session_id,'started_utc':session_started_utc,'workers':args.workers,'rss_limit_mib':guard.rss_limit_mib,'plan_sha256':sha256_file(path),'host':{'platform':platform.platform(),'cpu_count':os.cpu_count()},'git':_git_state(ROOT)})+'\n')
            session_recorded=True;mark_phase('inference')
            state.update(status='inference',query_count=len(selected),completed_cases=len(done),active_workers=args.workers,session_started_utc=utc());write_json(state_path,state)
            def execute(query):
                execution={'run_id':args.run_id,'query_id':query['query_id'],'query_publication_id':query['query_publication_id'],
                    'config_hash':c.config_hash,'manager_sha256':plan['prompts']['main'],'comparison_sha256':plan['prompts']['comparison']}
                result=replay_completed_case(directory,execution)
                if result is None:
                    with recording_case(directory,execution) as capture:
                        result=finish_case(capture,run_query(c,store.publications[query['query_publication_id']],store.studies,
                            store.publications,store,manager_prompt=prompts['main'],comparison_prompt=prompts['comparison']))
                receipt=Path(result['measurement']['event_journal']).with_name('completed.json')
                return result,receipt
            for query,(result,receipt) in bounded_results((q for q in selected if q['query_id'] not in done),execute,args.workers,guard.check):
                ledger.record(query,result,receipt,pdf_available=bool(store.publications[query['query_publication_id']].get('local_pdf')),
                    prior_prepared=query['source_study_id'] in prior)
                done.add(query['query_id']);state.update(completed_cases=len(done),last_checkpoint_utc=utc());write_json(state_path,state)
                print(f'Inference {len(done)}/{len(selected)}: {query["query_id"]} {result["status"]}',flush=True)
                # A request timeout is a case failure. Its receipt and ledger
                # entry are already saved, so the next case can proceed.
                if result['status']!='completed' and str(result.get('error','')).startswith(('APIConnectionError','AuthenticationError','RateLimitError','InternalServerError')):
                    raise Paused('Model transport failed; recorded attempt retained. Review before further cases.')
            mark_phase('diagnostics')
            state.update(status='diagnostics');write_json(state_path,state)
            for qid,receipt,metadata,diagnosis_path in ledger.rows():
                guard.check()
                if diagnosis_path is not None:continue
                relative = Path('diagnostics') / (sha256_text(qid) + '.json.gz')
                diagnostic_path = directory / relative
                if diagnostic_path.exists():
                    with gzip.open(diagnostic_path, 'rt') as handle:
                        diagnostic = json.load(handle)
                    if diagnostic.get('diagnosis', {}).get('query_id') != qid:
                        raise ValueError('Saved diagnostic has the wrong query identity')
                else:
                    result = ledger.result(receipt)
                    diagnostic = diagnose_with_retries(
                        c, store, by_id[qid], result, guard.check,
                        targeted=bool(args.part),
                        on_timeout=lambda attempt, exc: print(
                            f'Diagnostic timeout for {qid} on attempt {attempt}/3 ({type(exc).__name__})', flush=True,
                        ),
                    )
                    atomic_gzip_json(diagnostic_path, diagnostic)
                ledger.cx.execute('UPDATE cases SET diagnosis=? WHERE query_id=?',(str(relative),qid));ledger.cx.commit()
                state.update(last_diagnosed_query=qid,diagnosed_cases=ledger.cx.execute('SELECT count(*) FROM cases WHERE diagnosis IS NOT NULL').fetchone()[0]);write_json(state_path,state)
                print(f'Diagnostics {state["diagnosed_cases"]}/{len(selected)}',flush=True)
            mark_phase('export_and_metrics')
            state.update(status='export_and_metrics');write_json(state_path,state)
            report=export_and_report(ledger,by_id,guard)
            report.update(run_id=args.run_id,cohort_count=len(selected),session_wall_seconds=time.monotonic()-started,
                baseline_always_create_new_accuracy=sum(q['expected_decision']=='create_new' for q in selected)/len(selected),
                frozen_prompts=plan['prompts'],paid_model_cost_usd=0,paid_embedding_calls=0)
            report['all_attempt_wire_usage']=all_attempt_wire_usage(directory)
            report['timing']=session_timing(list(read_jsonl(directory/'sessions.jsonl')),session_id,time.monotonic()-started,session_started_utc,utc())
            report['timing']['current_session_phase_seconds']={**phase_seconds,phase:time.monotonic()-phase_clock}
            if args.part:
                report['partition'] = plan['partition']
                report['retrieval_audit_policy'] = plan['retrieval_audit_policy']
            if args.rq3_pilot:
                samples = list(read_jsonl(directory / 'resources.jsonl'))
                report['rq3_pilot'] = plan['sampling']
                report['resources'] = {
                    'peak_python_rss_bytes': max(row['python_rss_bytes'] for row in samples),
                    'peak_qdrant_cgroup_bytes': max(row.get('qdrant_memory_current', 0) for row in samples),
                    'minimum_vm_available_bytes': min(row['memory_available_bytes'] for row in samples),
                    'minimum_vm_free_disk_bytes': min(row['disk_free_bytes'] for row in samples),
                    'run_directory_allocated_bytes': int(subprocess.run(
                        ['du', '-sk', str(directory)], capture_output=True, text=True, check=True,
                    ).stdout.split()[0]) * 1024,
                }
            write_json(directory/'metrics.json',report)
            write_presentable_report(directory,report)
            if args.part:
                seal_merge_inputs(directory)
            state.update(status='completed',completed_utc=utc(),metrics_path='metrics.json',session_wall_seconds=report['session_wall_seconds']);write_json(state_path,state)
            print(json.dumps(state,indent=2),flush=True)
        except Paused as exc:
            state.update(status='paused',pause_reason=str(exc),updated_utc=utc());write_json(state_path,state)
        except BaseException as exc:
            state.update(status='failed',error_type=type(exc).__name__,updated_utc=utc());write_json(state_path,state);raise
        finally:
            if session_recorded:
                mark_phase('finished')
                with (directory/'sessions.jsonl').open('a') as f:
                    f.write(canonical_json({'event':'session_finished','session_id':session_id,'finished_utc':utc(),'wall_seconds':time.monotonic()-started,'phase_seconds':phase_seconds,'status':state.get('status'),'workers':args.workers})+'\n');f.flush();os.fsync(f.fileno())
            if ledger:ledger.cx.close()
            if store:store.client.close()
            guard.close()


if __name__=='__main__':main()
