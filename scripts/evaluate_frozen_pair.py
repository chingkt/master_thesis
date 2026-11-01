"""Evaluate original versus frozen prompts on Alessandro MVP, then the 2k sweep."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from study_matcher.cli import evaluate_run
from study_matcher.config import load_config
from study_matcher.failure_analysis import diagnose_run
from study_matcher.io import read_json, read_jsonl, sha256_file, sha256_text, write_json
from study_matcher.runner import run_sample
from study_matcher.statistical_comparison import compare_runs
from study_matcher.vector_store import StudyVectorStore, build_index


class StoredVectorsOnly:
    def embed_documents(self, texts):
        raise RuntimeError('Missing cached vectors; stopped before any paid embedding call.')

    def embed_query(self, text):
        raise RuntimeError('Missing indexed query vector; stopped before any paid embedding call.')


def prepare():
    source = ROOT / '.cache/study_matcher/runs/alessandro-seed-sweep-2k-v1/provenance_manifest.json'
    archived = read_json(source)['prompts']
    baseline = {name: archived[key]['text'] for name, key in [('manager', 'manager'), ('comparison', 'comparison_subagent')]}
    for name, key in [('manager', 'manager'), ('comparison', 'comparison_subagent')]:
        if sha256_text(baseline[name]) != archived[key]['sha256']:
            raise ValueError('Archived baseline prompt hash mismatch')
    frozen = {}
    for name, filename in [('manager', 'manager_frozen_comparison_c4'), ('comparison', 'comparison_v4_c1')]:
        path = ROOT / f'prompts/study_matcher/frozen/{filename}.txt'
        if sha256_file(path) != read_json(path.with_suffix('.json'))['sha256']:
            raise ValueError('Frozen prompt hash mismatch')
        frozen[name] = path.read_text()
    metadata = read_json(ROOT / 'prompts/study_matcher/frozen/manager_frozen_comparison_c4.json')
    if metadata['comparison_sha256'] != sha256_text(frozen['comparison']):
        raise ValueError('Frozen manager/comparison dependency mismatch')
    configs = [load_config(ROOT / name) for name in ['matcher.alessandro.toml', 'matcher.alessandro-sweep-2k.toml']]
    # Identical task settings across datasets and arms; corpus size differs by design.
    if configs[0].agent != configs[1].agent or configs[0].retrieval != configs[1].retrieval or configs[0].evidence != configs[1].evidence:
        raise ValueError('Task settings differ between MVP and sweep')
    for config, count in zip(configs, [100, 2000], strict=True):
        if config.agent.provider != 'openai_compatible' or not config.agent.comparison_enabled or config.evidence.full_text_enabled:
            raise ValueError('Expected compatible task model, comparison enabled and full text disabled')
        queries = list(read_jsonl(config.sample_dir / 'benchmark_queries.jsonl'))
        if len(queries) != count or len({q['query_id'] for q in queries}) != count:
            raise ValueError('Unexpected prepared sample size')
        for name in ['publication_profiles.jsonl', 'study_profiles.jsonl']:
            if not (config.sample_dir / name).is_file():
                raise ValueError(f'Missing prepared input: {name}')
    return configs, {'baseline': baseline, 'frozen': frozen}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-id', help='Reuse this ID to continue the same partial experiment')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    experiment = args.experiment_id or 'frozen-c4-c1-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if Path(experiment).name != experiment or experiment in {'.', '..'}:
        raise ValueError('Use a plain experiment ID')
    configs, arms = prepare()
    print(f'Experiment: {experiment}', flush=True)
    print('100-study MVP, then 2000-study sweep; baseline and frozen pair: 4200 task evaluations.', flush=True)
    print(f'Model: {configs[0].agent.model}; workers: {configs[0].agent.evaluation_workers}. Paid embedding calls blocked.', flush=True)
    if args.dry_run:
        return
    root = configs[0].paths.work_dir / 'frozen_pair_evaluations' / experiment
    plan = {'experiment_id': experiment,
            'config_hashes': [c.config_hash for c in configs],
            'prompt_hashes': {a: {n: sha256_text(p) for n, p in ps.items()} for a, ps in arms.items()},
            'script_sha256': sha256_file(Path(__file__)),
            'interpretation': 'Historical regression evaluation; datasets previously inspected, and sweep overlaps optimization.'}
    if (root / 'plan.json').exists() and read_json(root / 'plan.json') != plan:
        raise ValueError('Existing experiment differs from this plan')
    write_json(root / 'plan.json', plan)
    # Test credentials/reachability before starting thousands of cases. No publication data.
    import os
    import httpx
    config = configs[0]
    key = os.environ.get(config.agent.api_key_env)
    if not key:
        raise ValueError(f'Missing credential: {config.agent.api_key_env}')
    response = httpx.get(config.agent.base_url.rstrip('/') + '/models',
                        headers={'Authorization': f'Bearer {key}'}, timeout=15)
    if response.status_code != 200:
        raise RuntimeError(f'Model endpoint check failed: HTTP {response.status_code}')
    comparisons = []
    for label, config in zip(['mvp100', 'sweep2000'], configs, strict=True):
        print(f'Preparing cached-only index: {label}', flush=True)
        build_index(config, embedding_client=StoredVectorsOnly())
        store = StudyVectorStore(config, embedding_client=StoredVectorsOnly())
        run_ids = {arm: f'{experiment}-{label}-{arm}' for arm in arms}
        summary_file = root / f'{label}-version-summary.json'
        write_json(summary_file, {
            'baseline_run': run_ids['baseline'], 'challenger_run': run_ids['frozen'],
            'baseline_config_hash': config.config_hash, 'challenger_config_hash': config.config_hash,
            'summary': 'Baseline uses the exact original manager and comparison prompts archived in the 2,000-study seed sweep. '
                       'Challenger uses frozen manager C4 and frozen comparison C1. C4 continues candidate inspection after mismatches '
                       'and may override comparison null/conflicts based on support in dimensions it treats as core; comparison C1 '
                       'disallows selected/compatible candidates with conflict assessments. Both arms use identical current model, tools, '
                       'task settings, profiles and corpus within this dataset. This estimates the combined prompt-pair change, '
                       'not separate manager or comparison effects. These are previously inspected regression datasets.'})
        for arm, prompts in arms.items():
            print(f'Starting {run_ids[arm]}', flush=True)
            run_sample(config, run_id=run_ids[arm], vector_store=store, resume=True,
                       manager_prompt=prompts['manager'], comparison_prompt=prompts['comparison'])
            directory = config.runs_dir / run_ids[arm]
            diagnose_run(config, directory, vector_store=store)
            write_json(directory / 'metrics.json', evaluate_run(config, run_ids[arm]))
        comparison_id = f'{experiment}-{label}'
        compare_runs(config, baseline_run=run_ids['baseline'], challenger_run=run_ids['frozen'],
                     comparison_id=comparison_id, version_summary_file=summary_file, bootstrap_resamples=20000)
        comparisons.append(comparison_id)
        print(f'Paired report: {config.paths.work_dir / "comparisons" / comparison_id / "report.md"}', flush=True)
    write_json(root / 'completed.json', {'complete': True, 'comparison_ids': comparisons})
    print(f'Completed. Experiment artifacts: {root}', flush=True)


if __name__ == '__main__':
    main()
