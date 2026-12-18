"""Read-only cohort/compatibility and VM readiness audit; no model or embedding calls."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import os
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_matcher.agent import agent_publication
from study_matcher.config import load_config
from study_matcher.disk_backed_corpus import DiskStudyVectorStore
from study_matcher.io import read_json,read_jsonl,write_json,sha256_file
from prepare_cochrane_disk_runtime import StoredOnly


def main():
    c=load_config(ROOT/'configs/matcher.cochrane-full.toml')
    work=c.paths.work_dir/'cochrane_runtime_preflight'
    store=DiskStudyVectorStore(c,work/'corpus.sqlite3',embedding_client=StoredOnly())
    try:
        queries=list(read_jsonl(c.sample_dir/'benchmark_queries.jsonl'))
        labels=Counter();categories=defaultdict(Counter);quality=Counter();publication_types=Counter()
        prior=set(read_json(ROOT/'thesis/evidence/cochrane_prior_prepared_sources_2026-11-23.json')['prior_prepared_study_ids'])
        for query in queries:
            profile=store.publications[query['query_publication_id']]
            study=store.studies[query['source_study_id']]
            assert profile['publication_id'] in study['publication_ids']
            companions=[pid for pid in study['publication_ids'] if pid!=profile['publication_id']]
            assert (query['expected_decision']=='match_existing')==bool(companions)
            assert query['expected_study_id']==(query['source_study_id'] if companions else None)
            visible=agent_publication(profile,full_text_enabled=True,full_text_owner='comparison')
            assert not set(visible)&{'expected_study_id','expected_decision','source_study_id','category_ids','study_id'}
            publication_types[profile['publication_type']]+=1
            labels[query['expected_decision']]+=1
            for category in query['category_ids']:categories[category][query['expected_decision']]+=1
            for name in ['title','abstract','authors','year','mesh_terms','registration_ids','doi','local_pdf']:
                quality['query_with_'+name]+=bool(profile.get(name))
            quality['prior_prepared_source']+=query['source_study_id'] in prior
            if companions:
                quality['existing_with_who_companion']+=any(store.publications[pid]['publication_type']=='who_trial_registration' for pid in companions)
                companion_pdf=any(bool(store.publications[pid].get('local_pdf')) for pid in companions)
                quality['existing_both_pdf_sides']+=bool(profile.get('local_pdf')) and companion_pdf
        live=store.client.get_collection(store.collection_name)
        assert len(queries)==32403 and labels=={'match_existing':7771,'create_new':24632}
        assert live.points_count==100892 and str(live.status)=='green'
        first=c.runs_dir/'cochrane-full-c2-c7-pilot-v1'
        parallel=c.runs_dir/'cochrane-full-concurrency-pilot-v1'
        assert read_json(first/'pilot_validation.json')['status']=='passed'
        assert read_json(parallel/'state.json')['status']=='completed'
        budget=read_json(work/'storage_budget.json')
        assert budget['stress_plus_reserve_fits'] and budget['stress_inodes_plus_10000_reserve_fit']
        primary=c.runs_dir/'cochrane-mesh-full-c2-c7-v1'
        assert not (primary/'cases.sqlite3').exists() and not (primary/'raw_capture').exists(), 'Full evaluation already started'
        ablation_path=c.sample_dir/'ablation_sample_v1.json'
        ablation=read_json(ablation_path)
        assert ablation['query_count']==2000 and len({q['source_study_id'] for q in ablation['queries']})==2000
        result={'schema':'cochrane-full-readiness-v1','checked_utc':datetime.now(timezone.utc).isoformat(),
            'status':'ready_not_started','full_evaluation_has_started':False,
            'query_count':len(queries),'reference_labels':dict(labels),'query_publication_types':dict(publication_types),
            'category_labels':{k:dict(v) for k,v in categories.items()},'quality_and_coverage':dict(quality),
            'retrieval_publications':len(store.publications),'retrieval_studies':len(store.studies),
            'profile_schema_compatible':True,'all_query_reference_memberships_validated':True,
            'benchmark_fields_excluded_from_all_query_model_views':True,
            'storage_verification':read_json(first/'storage_verification.json'),
            'serial_pilot_validation':read_json(first/'pilot_validation.json'),
            'concurrency_pilot_state':read_json(parallel/'state.json'),
            'concurrency_pilot_diagnostic_revision':read_json(parallel/'derived_revision.json'),
            'storage_budget':budget,'effective_workers':2,'configured_workers':c.agent.evaluation_workers,
            'planned_ablation_sample':{k:ablation[k] for k in ['query_count','seed','strata','previous_infrastructure_query_ids_in_sample']},
            'source_hashes':{str(path.relative_to(ROOT)):sha256_file(path) for path in [
                c.config_path,Path(__file__),ablation_path,ROOT/'scripts/freeze_cochrane_ablation_sample.py',ROOT/'scripts/run_cochrane_full_evaluation.py',
                ROOT/'src/study_matcher/cochrane_full_run.py',ROOT/'src/study_matcher/disk_backed_corpus.py']},
            'paid_calls':0,'caveats':['Six-case pilot plus two concurrency cases are infrastructure checks, not population estimates.',
                'Known prior-prepared source membership is conservative, not proof of prior execution or universal untouched status.',
                'Existing study-level review summaries/identifiers remain legitimate database evidence; publication masking does not create a fully publication-independent source corpus.',
                'Storage is a class-weighted pilot extrapolation; guards pause rather than lose data if exceeded.']}
        write_json(work/'readiness.json',result)
        print(__import__('json').dumps({k:v for k,v in result.items() if k not in {'serial_pilot_validation','storage_budget','storage_verification','source_hashes'}},indent=2))
    finally:store.client.close()


if __name__=='__main__':main()
