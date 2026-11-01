"""Prepare or run manager-only GEPA with the exact frozen pairwise C3 verifier."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from study_matcher.config import load_config
from study_matcher.io import read_json, read_jsonl, write_json, write_jsonl, sha256_file
from study_matcher.pairwise_dataset import load_pairwise_dataset
from study_matcher.prompt_optimization import (
    OPTIMIZATION_SCHEMA_VERSION, index_prompt_optimization, run_prompt_optimization,
)

PAIRS = ROOT / '.cache/study_matcher/comparison_optimization/datasets/alessandro-pairwise-all-comparison-failures-1k-v3'
VERIFIER = ROOT / 'prompts/study_matcher/frozen/comparison_pairwise_v3_c3.txt'
MANAGER = ROOT / 'prompts/study_matcher/pairwise/manager_seed.txt'


class CachedOnly:
    def embed_documents(self, texts):
        raise RuntimeError('Missing cached embedding; paid embedding calls are blocked')

    def embed_query(self, text):
        raise RuntimeError('Missing stored query vector; paid embedding calls are blocked')


def source_paths(config):
    source = config.paths.work_dir / 'samples' / config.prompt_optimization.source_sample
    run = config.runs_dir / config.prompt_optimization.source_run
    return {
        'sample_manifest': source / 'manifest.json',
        'diagnostic_cases': run / 'diagnostic_cases.jsonl',
        'benchmark_queries': source / 'benchmark_queries.jsonl',
        'publication_profiles': source / 'publication_profiles.jsonl',
        'study_profiles': source / 'study_profiles.jsonl',
    }


def prepare(config, pairs):
    """Preserve exact query split and the sweep's full retrieval corpus and metadata."""
    output = config.optimization_dataset_dir
    if output.exists():
        raise FileExistsError(f'Preserve the existing dataset: {output}')
    paths = source_paths(config)
    byquery = {q['query_id']: q for q in read_jsonl(paths['benchmark_queries'])}
    source_hashes = {k: sha256_file(p) for k, p in paths.items()}
    selected = {}
    for split, rows in pairs.items():
        selected[split] = [byquery[r['query_id']] for r in rows]
        for row, query in zip(rows, selected[split]):
            if row['source_study_id'] != query['source_study_id']:
                raise ValueError('Source study differs from pairwise dataset')
    if {q['source_study_id'] for q in selected['train']} & {q['source_study_id'] for q in selected['validation']}:
        raise ValueError('Training and validation source studies overlap')
    # Keep the same indexed study metadata and publication content as the full sweep.
    # Query masking is performed at runtime, as in the sweep.
    summaries = {}
    for split, queries in selected.items():
        directory = output / split
        directory.mkdir(parents=True)
        for name in ('publication_profiles', 'study_profiles'):
            shutil.copyfile(paths[name], directory / f'{name}.jsonl')
        write_jsonl(directory / 'benchmark_queries.jsonl', queries)
        summaries[split] = {
            'query_count': len(queries),
            'existing_study_query_count': sum(q['expected_decision'] == 'match_existing' for q in queries),
            'new_study_query_count': sum(q['expected_decision'] == 'create_new' for q in queries),
        }
        write_json(directory / 'sample_summary.json', summaries[split])
        write_json(directory / 'manifest.json', {
            'schema_version': OPTIMIZATION_SCHEMA_VERSION, 'split': split,
            'selected_study_ids': sorted(q['source_study_id'] for q in queries),
            'selected_query_ids': sorted(q['query_id'] for q in queries),
            'source_sha256': source_hashes,
        })
    write_json(output / 'manifest.json', {
        'schema_version': OPTIMIZATION_SCHEMA_VERSION,
        'name': config.prompt_optimization.name, 'config_hash': config.config_hash,
        'seed': config.prompt_optimization.seed,
        'source_sample': config.prompt_optimization.source_sample,
        'source_run': config.prompt_optimization.source_run,
        'source_sha256': source_hashes, 'study_disjoint': True,
        'split_study_ids': {s: sorted(q['source_study_id'] for q in qs) for s, qs in selected.items()},
        'split_summaries': summaries,
        'comparison_dataset': str(PAIRS),
        'comparison_dataset_manifest_sha256': sha256_file(PAIRS / 'manifest.json'),
        'frozen_comparison_sha256': sha256_file(VERIFIER),
        'manager_seed_sha256': sha256_file(MANAGER),
        'prepared_by_sha256': sha256_file(Path(__file__)),
        'requested_optimization_study_count': 1000,
        'requested_train_study_count': 800, 'requested_validation_study_count': 200,
        'scope': 'Previously inspected development studies; no independent reserved test. Full matcher labels, not pairwise labels.',
        'prepared_input_sha256': {
            str(p.relative_to(output)): sha256_file(p)
            for s in selected for p in (output / s).iterdir() if p.is_file()
        },
    })


def validate(config, pairs):
    metadata = read_json(config.optimization_dataset_dir / 'manifest.json')
    if metadata['config_hash'] != config.config_hash:
        raise ValueError('Prepared config hash differs')
    if metadata['frozen_comparison_sha256'] != sha256_file(VERIFIER) or metadata['manager_seed_sha256'] != sha256_file(MANAGER):
        raise ValueError('Frozen verifier or manager seed changed')
    if metadata['comparison_dataset_manifest_sha256'] != sha256_file(PAIRS / 'manifest.json'):
        raise ValueError('Source pairwise dataset changed')
    for name, path in source_paths(config).items():
        if sha256_file(path) != metadata['source_sha256'][name]:
            raise ValueError(f'Sweep source changed: {name}')
    for name, digest in metadata['prepared_input_sha256'].items():
        if sha256_file(config.optimization_dataset_dir / name) != digest:
            raise ValueError(f'Prepared input changed: {name}')
    for split, count in [('train', 800), ('validation', 200)]:
        queries = list(read_jsonl(config.optimization_dataset_dir / split / 'benchmark_queries.jsonl'))
        if len(queries) != count or {q['query_id'] for q in queries} != {r['query_id'] for r in pairs[split]}:
            raise ValueError(f'{split}: source split membership differs')
    print(f"Validated full-matcher dataset: {metadata['split_summaries']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-only', action='store_true', help='Prepare locally; no model or index calls')
    modes.add_argument('--check-only', action='store_true', help='Validate existing local data; no network calls')
    parser.add_argument('--run-id')
    args = parser.parse_args()
    config = load_config(ROOT / 'matcher.alessandro-main-pairwise-c3.toml')
    if config.agent.comparison_mode != 'pairwise' or not config.agent.comparison_enabled:
        raise ValueError('Pairwise verification must be enabled')
    if sha256_file(VERIFIER) != read_json(VERIFIER.with_suffix('.json'))['sha256']:
        raise ValueError('Frozen C3 changed')
    _, pairs = load_pairwise_dataset(PAIRS)
    if not (config.optimization_dataset_dir / 'manifest.json').is_file():
        if args.check_only:
            raise FileNotFoundError('Prepare the local dataset first with --prepare-only')
        prepare(config, pairs)
    validate(config, pairs)
    if args.prepare_only or args.check_only:
        return
    run_id = args.run_id or 'alessandro-manager-pairwise-c3-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if Path(run_id).name != run_id or run_id in {'.', '..'}:
        raise ValueError('Use a plain run ID')
    if (config.optimization_runs_dir / run_id).exists():
        raise FileExistsError(f'Run already exists: {run_id}')
    print('Building/auditing split indexes. Paid embedding calls are blocked.', flush=True)
    indexed = index_prompt_optimization(config, embedding_client=CachedOnly())
    for split, count in [('train', 800), ('validation', 200)]:
        if indexed['splits'][split]['optimization_eligible_query_count'] != count:
            raise ValueError(f'{split}: not all intended cases eligible; inspect audits')
    print(f'Starting {run_id}: manager only; frozen C3; analyst/reflection high; replay32; budget10000; 50 iterations.', flush=True)
    result = run_prompt_optimization(
        config, run_id=run_id, components=('manager',), seed_prompt_path=MANAGER,
        comparison_prompt_path=VERIFIER, failure_analysis_enabled=True,
        regression_replay_size=32, reflection_minibatch_size=32, max_metric_calls=10000,
    )
    print(result)
    print(f'Artifacts: {config.optimization_runs_dir / run_id}', flush=True)


if __name__ == '__main__':
    main()
