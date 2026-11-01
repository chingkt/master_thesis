"""Check the main-agent analyst on saved training traces; no new task or embedding calls."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_matcher.config import load_config
from study_matcher.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from study_matcher.comparison_analyst_model import create_analyst_lm
from study_matcher.optimization_analysis import ArtifactFailureAnalyst, TrainingArtifacts

SOURCE=ROOT/'.cache/study_matcher/prompt_optimization/runs/alessandro-manager-analyst-v8-20261011-171318'
DATASET=ROOT/'.cache/study_matcher/prompt_optimization/datasets/alessandro-hard-mix-1k-manager-direct-v5'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'matcher.alessandro-hard-gepa.toml')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    config=load_config(args.config)
    summary=read_json(SOURCE/'optimization_summary.json')
    parent=summary['best_candidate_sha256']
    provenance=read_json(SOURCE/'provenance_manifest.json')
    context={}
    for key, filename, identity in [('publications','publication_profiles.jsonl','publication_id'),
        ('studies','study_profiles.jsonl','study_id'),('queries','benchmark_queries.jsonl','query_id'),
        ('index','index_audit.jsonl','query_id'),('retrieval','retrieval_audit.jsonl','query_id')]:
        path=DATASET/'train'/filename
        recorded=provenance['input_sha256'].get('train/'+filename)
        if recorded and recorded!=sha256_file(path):
            raise ValueError(f'Source dataset changed: {filename}')
        context[key]={str(r[identity]):r for r in read_jsonl(path)}
    # Avoid using reserved comparison-failure queries as new analyst examples.
    frozen=ROOT/'.cache/study_matcher/comparison_optimization/datasets/alessandro-comparison-1k-withheld76-v2'
    eligible={r['query_id'] for r in read_jsonl(frozen/'train.jsonl')}
    latest={r['query_id']:r for r in read_jsonl(SOURCE/'metric_evaluations.jsonl')
            if r['split']=='train' and r['candidate_sha256']==parent and r['query_id'] in eligible}
    failures=sorted((r for r in latest.values() if r['reflection_feedback']['outcome']!='correct'),
                    key=lambda r:(r['reflection_feedback'].get('failure_cause') or '',r['query_id']))
    # Cover distinct diagnostic categories first, then fill remaining slots.
    chosen=[]; causes=set()
    for r in failures:
        cause=r['reflection_feedback'].get('failure_cause')
        if cause not in causes and len(chosen)<4:
            chosen.append(r);causes.add(cause)
    ids={r['query_id'] for r in chosen}
    chosen += [r for r in failures if r['query_id'] not in ids][:4-len(chosen)]
    successes=sorted((r for r in latest.values() if r['reflection_feedback']['outcome']=='correct'),key=lambda r:r['query_id'])
    chosen+=successes[:2]
    if len(chosen)!=6: raise ValueError('Need four failures and two controls')
    directory=config.paths.work_dir/'development_checks'/('manager-analyst-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    directory.mkdir(parents=True,exist_ok=False)
    for row in chosen:
        old=(SOURCE/row['trace_path']).resolve()
        if not old.is_relative_to((SOURCE/'evaluation_traces').resolve()): raise ValueError('Invalid trace path')
        trace=read_json(old)
        if trace['candidate_sha256']!=parent or trace['query']['query_id']!=row['query_id']:
            raise ValueError('Trace identity mismatch')
        dest=directory/row['trace_path'];dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(old,dest)
    write_jsonl(directory/'metric_evaluations.jsonl',chosen)
    ids={r['query_id'] for r in chosen}
    # Preserve actual historical tool context and prompts; never relabel these as C1 executions.
    prompts=read_json(SOURCE/'best_prompts.json')
    reflection_context=read_json(SOURCE/'reflection_context.json')
    write_json(directory/'provenance.json',{'source_run':str(SOURCE),'dataset':str(DATASET),
        'parent_sha256':parent,'example_ids':sorted(ids),'analyst_reasoning_effort':config.prompt_optimization.analyst_reasoning_effort,
        'max_output_tokens':config.prompt_optimization.analyst_max_output_tokens,'max_calls':config.prompt_optimization.failure_analysis_max_calls,
        'config_sha256':sha256_file(args.config),'script_sha256':sha256_file(Path(__file__)),
        'mode':'dry_run' if args.dry_run else 'live_analyst_only',
        'limitation':'Historical main-agent traces with comparison disabled; tests analyst interface and token usage, not current frozen-C1 end-to-end performance. Training corpus is the historical source corpus.'})
    print(f'Artifacts: {directory}',flush=True)
    if args.dry_run:
        artifacts=TrainingArtifacts(directory,parent,context,ids,{})
        if artifacts.counts["observed_training_cases"]!=6:
            raise ValueError("Expected exactly six observed training cases")
        for row in chosen:
            TrainingArtifacts._evaluation(directory,row)
        print('Prepared six training cases and verified saved traces. No model calls.',flush=True)
        return 0
    lm=create_analyst_lm(config)
    settings=config.prompt_optimization
    analyst=ArtifactFailureAnalyst(lm,directory,context,ids,{},max_calls=settings.failure_analysis_max_calls,
        max_read_chars=settings.failure_analysis_max_read_chars,page_chars=settings.failure_analysis_page_chars)
    try:
        result=analyst.analyze(prompts,parent,1,'manager',reflection_context)
        write_json(directory/'summary.json',result)
    finally:
        write_json(directory/'token_usage.json',{'role':'main_agent_analyst','input_tokens':lm.total_tokens_in,
            'output_tokens':lm.total_tokens_out,'reasoning_output_tokens':getattr(lm,'total_reasoning_tokens',None),
            'cached_input_tokens':getattr(lm,'total_cached_input_tokens',None),
            'cached_usage_reported_calls':getattr(lm,'cached_usage_calls',0),
            'total_tokens':lm.total_tokens_in+lm.total_tokens_out,'calls':getattr(lm,'call_usage',[]),
            'calls_with_reported_usage':sum(call.get('usage') is not None for call in getattr(lm,'call_usage',[])),
            'calls_without_reported_usage':sum(call.get('usage') is None for call in getattr(lm,'call_usage',[])),
            'note':'Reasoning is included in output tokens. Missing cache usage is unknown, not proof of no caching. Counts from this model are a budgeting proxy, not an invoice or an exact prediction for another model.'})
    print(f"Analyst status: {result['status']}; calls: {result['llm_calls']}; usage: {directory/'token_usage.json'}",flush=True)
    return 0 if result['status']=='complete' else 1

if __name__=='__main__':raise SystemExit(main())
