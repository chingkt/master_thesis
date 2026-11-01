"""Index and run manager-only GEPA with frozen comparison C1 and cached embeddings."""
from datetime import datetime
from pathlib import Path
import argparse
import sys
import os
import subprocess
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_matcher.config import load_config
from study_matcher.io import read_json, read_jsonl, sha256_file
from study_matcher.comparison_dataset import load_comparison_dataset
from study_matcher.prompt_optimization import index_prompt_optimization, run_prompt_optimization


class CachedEmbeddingsOnly:
    def embed_documents(self, texts):
        raise RuntimeError('An embedding is missing from cache. Stopped before making a paid API call.')
    def embed_query(self, text):
        raise RuntimeError('A query vector is missing from the index. Stopped before making a paid API call.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-from', help='Fork and resume a stopped local run ID; preserves the original')
    parser.add_argument('--check-only',action='store_true',help='Validate prepared data without model or index calls')
    args=parser.parse_args()
    config=load_config(ROOT/'matcher.alessandro-main-frozen-c1.toml')
    prompt=ROOT/'prompts/study_matcher/frozen/comparison_v4_c1.txt'
    if sha256_file(prompt)!=read_json(prompt.with_suffix('.json'))['sha256']:
        raise ValueError('Frozen comparison prompt changed')
    manifest=read_json(config.optimization_dataset_dir/'manifest.json')
    if manifest['config_hash']!=config.config_hash:raise ValueError('Prepared dataset config mismatch')
    cm, comparison=load_comparison_dataset(Path(manifest['comparison_dataset']))
    if sha256_file(Path(manifest['comparison_dataset'])/'manifest.json')!=manifest['comparison_dataset_manifest_sha256']:
        raise ValueError('Source comparison dataset changed')
    for split,expected in [('train',800),('validation',200)]:
        qs=list(read_jsonl(config.optimization_dataset_dir/split/'benchmark_queries.jsonl'))
        if len(qs)!=expected or {q['query_id'] for q in qs}!={r['query_id'] for r in comparison[split]}:
            raise ValueError('Prepared queries differ from the frozen 800/200 split')
        studies=list(read_jsonl(config.optimization_dataset_dir/split/'study_profiles.jsonl'))
        if set(cm['excluded_study_ids']) & {s['study_id'] for s in studies}:
            raise ValueError('Reserved study leaked into corpus')
    print('Validated frozen C1 and exact 800/200 split; comparison enabled, analyst/writer high.',flush=True)
    if args.check_only:return
    if args.resume_from:
        if Path(args.resume_from).name!=args.resume_from:raise ValueError('Pass a run ID, not a path')
        source=config.optimization_runs_dir/args.resume_from
        if not (source/'gepa/gepa_state.bin').is_file():raise ValueError('No saved checkpoint')
    print('Building separate retrieval indexes and auditing eligibility. Paid embedding calls are disabled.',flush=True)
    indexed=read_json(config.optimization_dataset_dir/'index_summary.json') if args.resume_from else index_prompt_optimization(config,embedding_client=CachedEmbeddingsOnly())
    for split,expected in [('train',800),('validation',200)]:
        if indexed['splits'][split]['optimization_eligible_query_count']!=expected:
            raise ValueError(f'{split}: eligibility changed; inspect audits before optimizing')
    run_id='alessandro-main-frozen-c1-both-high-'+datetime.now().strftime('%Y%m%d-%H%M%S')
    if args.resume_from:
        from study_matcher.optimization_resume import fork_checkpoint
        processes=subprocess.run(['ps','-axo','pid=,command='],check=True,capture_output=True,text=True)
        for line in processes.stdout.splitlines():
            fields=line.strip().split(None,1)
            if len(fields)!=2 or fields[0]==str(os.getpid()):continue
            argv=fields[1].split()
            if argv and Path(argv[0]).name.startswith('python') and any(Path(arg).name=='run_manager_frozen_c1.py' for arg in argv[1:]):
                raise RuntimeError('Another manager optimization process is alive. Stop it with Ctrl+C before resuming.')
        info=fork_checkpoint(source,config.optimization_runs_dir/run_id)
        print(f'Resuming checkpoint: {info}',flush=True)
    print(f'Starting {run_id}: up to 50 proposals, 10,000 metric calls, replay 32.',flush=True)
    summary=run_prompt_optimization(config,run_id=run_id,comparison_prompt_path=prompt,
        components=('manager',),failure_analysis_enabled=True,regression_replay_size=32,
        reflection_minibatch_size=32,max_metric_calls=10000,resume=bool(args.resume_from))
    print(f"Completed. Artifacts: {config.optimization_runs_dir/run_id}",flush=True)
    print('Token totals: cost_estimate.json; per-call writer usage: proposals/; analyst usage: failure_analysis/',flush=True)

if __name__=='__main__':main()
