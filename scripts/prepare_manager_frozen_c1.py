"""Prepare end-to-end manager data with the frozen comparison benchmark's exact split."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_matcher.config import load_config
from study_matcher.comparison_dataset import load_comparison_dataset
from study_matcher.dataset import refresh_publication_identifiers
from study_matcher.io import read_json,read_jsonl,write_json,write_jsonl,sha256_file
from study_matcher.prompt_optimization import OPTIMIZATION_SCHEMA_VERSION


def main():
    config=load_config(ROOT/'matcher.alessandro-main-frozen-c1.toml')
    comparison=ROOT/'.cache/study_matcher/comparison_optimization/datasets/alessandro-comparison-1k-withheld76-v2'
    cm, splits=load_comparison_dataset(comparison)
    output=config.optimization_dataset_dir
    if output.exists():
        raise FileExistsError(f'Prepared dataset already exists; preserve it: {output}')
    source=config.paths.work_dir/'samples'/config.prompt_optimization.source_sample
    run=config.runs_dir/config.prompt_optimization.source_run
    paths={'sample_manifest':source/'manifest.json','diagnostic_cases':run/'diagnostic_cases.jsonl',
        'benchmark_queries':source/'benchmark_queries.jsonl','publication_profiles':source/'publication_profiles.jsonl',
        'study_profiles':source/'study_profiles.jsonl'}
    hashes={k:sha256_file(p) for k,p in paths.items()}
    queries=list(read_jsonl(paths['benchmark_queries'])); byquery={r['query_id']:r for r in queries}
    studies=list(read_jsonl(paths['study_profiles'])); excluded=set(cm['excluded_study_ids'])
    removed={pid for s in studies if s['study_id'] in excluded for pid in s['publication_ids']}
    removed.update(q['query_publication_id'] for q in queries if q['source_study_id'] in excluded)
    studies=[s for s in studies if s['study_id'] not in excluded]
    if any(removed & set(s['publication_ids']) for s in studies):
        raise ValueError('Reserved publications shared with retained corpus')
    publications=[refresh_publication_identifiers(p) for p in read_jsonl(paths['publication_profiles']) if p['publication_id'] not in removed]
    pubmap={p['publication_id']:p for p in publications}
    for study in studies:
        study['trial_registration_ids']=sorted(set(study.get('trial_registration_ids') or []) | {
            x for pid in study['publication_ids'] for x in pubmap[pid].get('registration_ids',[])})
    mvp=read_json(config.sample_dir/'manifest.json');held=set(mvp.get('selected_study_ids',[]))
    selected={}
    for split,rows in splits.items():
        selected[split]=[byquery[r['query_id']] for r in rows]
        for r,q in zip(rows,selected[split]):
            if q['source_study_id']!=r['source_study_id'] or q['source_study_id'] in excluded|held:
                raise ValueError('Query membership mismatch or held-out study')
            if (q['expected_decision']=='match_existing') != (r['expected_study_id'] is not None):
                raise ValueError('Reference class mismatch')
            if q['query_publication_id'] not in pubmap:raise ValueError('Missing query evidence')
            # Source membership is retained for benchmark labels and query vectors.
            # Retrieval and candidate_payload exclude the current query at runtime.
            if not any(q['source_study_id']==s['study_id'] and q['query_publication_id'] in s['publication_ids'] for s in studies):
                raise ValueError('Query lacks its source study membership')
    output.mkdir(parents=True)
    summaries={}
    for split,qs in selected.items():
        d=output/split;d.mkdir()
        ids=sorted(q['source_study_id'] for q in qs)
        write_jsonl(d/'publication_profiles.jsonl',publications);write_jsonl(d/'study_profiles.jsonl',studies)
        write_jsonl(d/'benchmark_queries.jsonl',qs)
        summaries[split]={'query_count':len(qs),'existing_study_query_count':sum(q['expected_decision']=='match_existing' for q in qs),
            'new_study_query_count':sum(q['expected_decision']=='create_new' for q in qs)}
        write_json(d/'sample_summary.json',summaries[split])
        write_json(d/'manifest.json',{'schema_version':OPTIMIZATION_SCHEMA_VERSION,'split':split,'selected_study_ids':ids,
            'selected_query_ids':sorted(q['query_id'] for q in qs),'source_sha256':hashes,
            'index_corpus_study_ids':sorted(s['study_id'] for s in studies),'excluded_study_ids':sorted(excluded)})
    write_json(output/'manifest.json',{'schema_version':OPTIMIZATION_SCHEMA_VERSION,'name':config.prompt_optimization.name,
        'config_hash':config.config_hash,'seed':config.prompt_optimization.seed,'source_sample':config.prompt_optimization.source_sample,
        'source_run':config.prompt_optimization.source_run,'source_sha256':hashes,'study_disjoint':True,
        'split_study_ids':{k:sorted(q['source_study_id'] for q in v) for k,v in selected.items()},'split_summaries':summaries,
        'comparison_dataset_manifest_sha256':sha256_file(comparison/'manifest.json'),'comparison_dataset':str(comparison),
        'excluded_study_ids':sorted(excluded),'excluded_publication_count':len(removed),'index_corpus_study_count':len(studies),
        'prepared_by_sha256':sha256_file(Path(__file__)),'requested_optimization_study_count':1000,
        'requested_train_study_count':800,'requested_validation_study_count':200,
        'validation_existing_fraction':.5,'held_out_test_manifest_sha256':sha256_file(config.sample_dir/'manifest.json')})
    print({'dataset':str(output),'splits':summaries,'reserved_studies_excluded':len(excluded),'reserved_publications_excluded':len(removed),
           'corpus_studies':len(studies),'index_ready':False})

if __name__=='__main__':main()
