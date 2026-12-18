"""Serial, resumable six-query full-corpus C2/C7 pilot with raw captures.

Default is preflight only. --execute permits only these six Gemma evaluations;
it cannot launch the 32,403-query benchmark or create embeddings.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
import tomllib

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_matcher.agent import run_query, effective_manager_prompt, effective_comparison_prompt, agent_publication
from study_matcher.config import load_config
from study_matcher.disk_backed_corpus import DiskStudyVectorStore, DiskEvidenceIndex, Connections, build_corpus
from study_matcher.evidence import _resolve_pdf_path
from study_matcher.execution_capture import recording_case, replay_completed_case, finish_case
from study_matcher.failure_analysis import audit_index, audit_retrieval, _write_diagnosis
from study_matcher.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file, sha256_text, canonical_json
from study_matcher.metrics import evaluate_predictions
from study_matcher.retrieval import PublicationEvidenceIndex
from index_cochrane_full import MemoryGuard, Paused
from prepare_cochrane_disk_runtime import StoredOnly


def utc():return datetime.now(timezone.utc).isoformat()


def select_queries(queries, publications, studies):
    """Selection uses source metadata/PDF availability only, never predictions/ranks."""
    ordered=sorted(queries,key=lambda q:sha256_text('cochrane-pilot-v1:'+q['query_id']))
    selected=[];used=set();info={};categories=set()
    def facts(q):
        if q['query_id'] not in info:
            pub=publications[q['query_publication_id']]
            companions=[pid for pid in studies[q['source_study_id']]['publication_ids'] if pid!=q['query_publication_id']]
            info[q['query_id']]={'incoming_pdf':bool(pub.get('local_pdf')),
                'companion_pdf':any(bool(publications[pid].get('local_pdf')) for pid in companions),
                'companion_count':len(companions),'category_ids':q['category_ids']}
        return info[q['query_id']]
    def pick(kind,reason,predicate):
        pool=[q for q in ordered if q['expected_decision']==kind and q['query_id'] not in used]
        pool.sort(key=lambda q:not bool(set(q['category_ids'])-categories))
        choices=(q for q in pool if predicate(facts(q)))
        chosen=next(choices,None)
        if chosen is None:raise ValueError('Required pilot stratum missing: '+reason)
        used.add(chosen['query_id']);categories.update(chosen['category_ids'])
        selected.append({'query':chosen,'reason':reason,**facts(chosen)})
    pick('match_existing','existing: incoming and companion PDFs',lambda f:f['incoming_pdf'] and f['companion_pdf'])
    pick('match_existing','existing: one side has PDF evidence',lambda f:f['incoming_pdf']!=f['companion_pdf'])
    pick('match_existing','existing: neither side has PDF evidence',lambda f:not f['incoming_pdf'] and not f['companion_pdf'])
    pick('create_new','new: incoming PDF available',lambda f:f['incoming_pdf'])
    pick('create_new','new: incoming PDF unavailable',lambda f:not f['incoming_pdf'])
    pick('create_new','new: remaining category diversity when available',lambda f:True)
    return selected


def verify_storage(store,directory,guard):
    counts={}
    for filename,mapping,key in [('publication_profiles.jsonl',store.publications,'publication_id'),
                                 ('study_profiles.jsonl',store.studies,'study_id')]:
        count=0
        for row in read_jsonl(store.config.sample_dir/filename):
            if count%1000==0:guard.check()
            if mapping[row[key]]!=row:raise ValueError('Disk profile differs from full source evidence')
            count+=1
        if count!=len(mapping):raise ValueError('Disk profile count differs')
        counts[filename]=count
    # Real-source parity sample: both PubMed and WHO, with original algorithms.
    documents=store._evidence_index.documents
    selected=[]
    for kind,limit in [('pubmed_article',50),('who_trial_registration',10)]:
        selected.extend([pid for pid,doc in documents.items() if doc.publication_type==kind][:limit])
    if not selected:raise ValueError('No parity fixtures')
    publications={pid:store.publications[pid] for pid in selected}
    studies={documents[pid].study_id:store.studies[documents[pid].study_id] for pid in selected}
    sample=directory/'parity_fixture';sample.mkdir(exist_ok=True)
    for name,rows in [('publication_profiles.jsonl',publications.values()),('study_profiles.jsonl',studies.values())]:
        write_jsonl(sample/name,rows)
    path=sample/'corpus.sqlite3';build_corpus(sample,path,guard.check)
    baseline=PublicationEvidenceIndex(publications,studies);disk=DiskEvidenceIndex(Connections(path))
    for profile in publications.values():
        guard.check()
        if baseline.lexical_search(profile,publication_limit=50)!=disk.lexical_search(profile,publication_limit=50):
            raise ValueError('Real-source lexical ranking/score parity failed')
        if baseline.identifier_search(profile)!=disk.identifier_search(profile):
            raise ValueError('Real-source identifier parity failed')
    result={'all_source_profiles_equal':counts,'parity_publications':len(publications),
            'lexical_rankings_and_scores_identical':True,'identifier_results_identical':True,
            'publication_types':dict(Counter(p['publication_type'] for p in publications.values()))}
    write_json(directory/'storage_verification.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--run-id',default='cochrane-full-c2-c7-pilot-v1')
    args=parser.parse_args()
    if Path(args.run_id).name!=args.run_id or args.run_id in {'.','..'}:parser.error('Plain run ID required')
    config=load_config(ROOT/'configs/matcher.cochrane-full.toml')
    run_dir=config.runs_dir/args.run_id;run_dir.mkdir(parents=True,exist_ok=True)
    with (run_dir/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stop=threading.Event()
        for sig in [signal.SIGINT,signal.SIGTERM]:signal.signal(sig,lambda *_:stop.set())
        guard=MemoryGuard(run_dir,stop,'/sys/fs/cgroup/system.slice/docker-be9b08aa63bc627c50e34db298d96b7c090f02a843bbf6c97d4699209f73a0f1.scope')
        store=None;state={'status':'preflight','started_utc':utc(),'run_id':args.run_id}
        state_path=run_dir/'pilot_state.json'
        session_start=time.monotonic()
        try:
            guard.start();write_json(state_path,state)
            manifest=read_json(config.sample_dir/'manifest.json')
            if manifest['config_hash']!=config.config_hash:raise ValueError('Prepared config mismatch')
            for name,digest in manifest['outputs'].items():
                if sha256_file(config.sample_dir/name)!=digest:raise ValueError('Prepared source changed: '+name)
            index=read_json(config.sample_dir/'index_manifest.json')
            if index['indexed_publication_count']!=100892:raise ValueError('Full index is not complete')
            raw=tomllib.loads(config.config_path.read_text())['full_evaluation']
            prompts={role:(config.config_path.parent/raw[role+'_prompt']).resolve().read_text() for role in ['main','comparison']}
            for role,text in prompts.items():
                if sha256_text(text)!=raw[role+'_prompt_sha256']:raise ValueError('Frozen prompt changed')
            if effective_manager_prompt(config,prompts['main'])!=prompts['main'] or effective_comparison_prompt(config,prompts['comparison'])!=prompts['comparison']:
                raise ValueError('Effective prompts differ from frozen pair')
            if config.agent.decision_guidelines_enabled or config.evidence.full_text_owner!='comparison':
                raise ValueError('Unexpected task architecture')
            database=config.paths.work_dir/'cochrane_runtime_preflight/corpus.sqlite3'
            build_corpus(config.sample_dir,database,guard.check)  # Validate provenance; reuse completed build.
            store=DiskStudyVectorStore(config,database,embedding_client=StoredOnly())
            live=store.client.get_collection(store.collection_name)
            if live.points_count!=100892 or str(live.status)!='green':raise ValueError('Qdrant is not ready')
            queries=list(read_jsonl(config.sample_dir/'benchmark_queries.jsonl'))
            if len(queries)!=32403:raise ValueError('Incomplete query cohort')
            selection=select_queries(queries,store.publications,store.studies)
            selected=[r['query'] for r in selection]
            identity={'schema':'cochrane-full-pilot-v1','config_hash':config.config_hash,
                'input_hashes':{str(p.relative_to(ROOT)):sha256_file(p) for p in [
                    config.config_path,Path(__file__),*sorted((ROOT/'src/study_matcher').glob('*.py')),
                    config.sample_dir/'manifest.json',config.sample_dir/'index_manifest.json',
                    ROOT/'scripts/index_cochrane_full.py',ROOT/'scripts/prepare_cochrane_disk_runtime.py']},
                'prompts':{r:sha256_text(t) for r,t in prompts.items()},'selection':selection,
                'effective_evaluation_workers':1,'configured_evaluation_workers':config.agent.evaluation_workers,
                'paid_embeddings_blocked':True,'capture_raw':True,
                'interpretation':'Six deliberately stratified infrastructure cases, not a population accuracy estimate.'}
            plan_path=run_dir/'pilot_plan.json'
            if plan_path.exists() and read_json(plan_path)!=identity:raise ValueError('Pilot resume identity mismatch')
            write_json(plan_path,identity)
            verification=verify_storage(store,run_dir,guard)
            print(json.dumps({'storage_verification':verification,'selection':selection}),flush=True)
            checks=[]
            for entry in selection:
                guard.check();query=entry['query'];pid=query['query_publication_id'];profile=store.publications[pid]
                # Exercise all seven actual retrieval routes against the complete corpus.
                routes=store.search_enabled_routes(profile,top_k=10)
                if set(routes)!=set(config.retrieval.enabled_routes()):raise ValueError('Missing search route')
                for route,hits in routes.items():
                    if any(hit['publication_id']==pid for study in hits for hit in study.get('publication_hits',[])):
                        raise ValueError('Incoming publication leaked into search hits')
                view=agent_publication(profile,full_text_enabled=True,full_text_owner='comparison')
                if set(view)&{'expected_study_id','source_study_id','expected_decision','study_id'}:raise ValueError('Reference leakage in incoming payload')
                pdf_path,_,error=_resolve_pdf_path(config,profile)
                if profile.get('local_pdf') and error:raise ValueError('Incoming PDF integrity check failed: '+error)
                checks.append({'query_id':query['query_id'],'route_counts':{r:len(h) for r,h in routes.items()},
                               'incoming_masked_all_routes':True,'incoming_pdf_verified':pdf_path is not None})
            write_json(run_dir/'preflight.json',{'status':'passed','checks':checks,'storage':verification})
            if not args.execute:
                state.update(status='preflight_passed',finished_utc=utc());write_json(state_path,state);return
            import requests
            response=requests.get(config.agent.base_url.rstrip('/')+'/models',headers={'Authorization':'Bearer '+os.environ[config.agent.api_key_env]},timeout=15)
            response.raise_for_status()
            if config.agent.model not in [m['id'] for m in response.json()['data']]:raise ValueError('Configured Gemma model not served')
            predictions_path=run_dir/'predictions.jsonl'
            completed={r['query_id']:r for r in read_jsonl(predictions_path)} if predictions_path.exists() else {}
            if predictions_path.exists() and len(completed)!=sum(1 for _ in read_jsonl(predictions_path)):
                raise ValueError('Duplicate prediction records')
            if not set(completed)<={q['query_id'] for q in selected}:raise ValueError('Unexpected prediction records')
            state.update(status='running',inference_session_started_utc=utc());write_json(state_path,state)
            with predictions_path.open('a') as out:
                for query in selected:
                    guard.check();qid=query['query_id']
                    if qid in completed:continue
                    execution_identity={'run_id':args.run_id,'query_id':qid,'query_publication_id':query['query_publication_id'],
                                        'config_hash':config.config_hash,'manager_sha256':identity['prompts']['main'],
                                        'comparison_sha256':identity['prompts']['comparison']}
                    result=replay_completed_case(run_dir,execution_identity)
                    if result is None:
                        with recording_case(run_dir,execution_identity) as capture:
                            result=finish_case(capture,run_query(config,store.publications[query['query_publication_id']],
                                store.studies,store.publications,store,manager_prompt=prompts['main'],comparison_prompt=prompts['comparison']))
                    row={'query_id':qid,'query_publication_id':query['query_publication_id'],**result}
                    out.write(canonical_json(row)+'\n');out.flush();os.fsync(out.fileno());completed[qid]=row
                    state.update(completed_queries=len(completed),last_checkpoint_utc=utc());write_json(state_path,state)
                    print(f'Pilot {len(completed)}/6: {qid}, status={row["status"]}, seconds={row["latency_seconds"]:.1f}',flush=True)
            predictions=[completed[q['query_id']] for q in selected]
            write_jsonl(run_dir/'traces.jsonl',predictions)
            state.update(status='diagnostics');write_json(state_path,state)
            index_audit=audit_index(selected,store.studies,store.publications,store)
            retrieval_audit=audit_retrieval(selected,store.publications,store,audit_top_k=100)
            diagnosis=_write_diagnosis(config,run_dir,selected,completed,completed,index_audit,retrieval_audit,depth=100,audit_source='fresh_full_corpus_disk_backed')
            metrics=evaluate_predictions(selected,predictions)
            write_json(run_dir/'metrics.json',metrics)
            write_json(run_dir/'run_manifest.json',{'run_id':args.run_id,'query_count':6,'query_ids':[q['query_id'] for q in selected],
                'effective_evaluation_workers':1,'config_hash':config.config_hash,'measurement_format':'matcher-raw-capture-v1',
                'prompts':identity['prompts'],'metrics':metrics,'failure_analysis':diagnosis,
                'session_wall_seconds':time.monotonic()-session_start,'interpretation':identity['interpretation']})
            state.update(status='completed',finished_utc=utc(),metrics=metrics);write_json(state_path,state)
            print(json.dumps(state,indent=2),flush=True)
        except Paused as exc:
            state.update(status='paused',reason=str(exc),updated_utc=utc());write_json(state_path,state);print(json.dumps(state),flush=True)
        except BaseException as exc:
            state.update(status='failed',error_type=type(exc).__name__,updated_utc=utc());write_json(state_path,state);raise
        finally:
            if store:store.client.close()
            guard.close()


if __name__=='__main__':main()
