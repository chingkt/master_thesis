"""Paired frozen seed/C1 evaluation on reserved historical comparison packets."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
from study_matcher.agent import create_chat_model, execute_comparison
from study_matcher.comparison_benchmark import load_reserved_benchmark
from study_matcher.comparison_optimization import ComparisonEvaluator, aggregate, prompt_errors
from study_matcher.config import load_config
from study_matcher.io import read_json, sha256_file, sha256_text, write_json, write_text

DEFAULT_BENCHMARK = ROOT / '.cache/study_matcher/comparison_optimization/benchmarks/alessandro-reserved76-historical-v2'


def prepare(benchmark, max_chars):
    manifest, rows = load_reserved_benchmark(benchmark)
    if not rows:
        raise ValueError('Empty reserved benchmark')
    frozen = ROOT / 'prompts/study_matcher/frozen/comparison_v4_c1.txt'
    metadata = read_json(frozen.with_suffix('.json'))
    source = ROOT / '.cache/study_matcher/comparison_optimization/runs' / metadata['source_run']
    provenance = read_json(source / 'provenance_manifest.json')
    selected = read_json(source / 'optimization_summary.json')
    prompts = {'seed': (source / 'seed_prompt.txt').read_text(), 'c1': frozen.read_text()}
    if sha256_text(prompts['seed']) != provenance['seed_prompt_sha256']:
        raise ValueError('Seed prompt hash mismatch')
    if sha256_text(prompts['c1']) != metadata['sha256'] or metadata['sha256'] != selected['best_sha256']:
        raise ValueError('Frozen C1 hash mismatch')
    for prompt in prompts.values():
        if prompt_errors(prompt, max_chars):
            raise ValueError('Invalid evaluation prompt')
    return manifest, rows, prompts


def summarize(records, examples, repeats):
    """Average repetitions within each source study; bootstrap paired study effects."""
    ids = [r['example_id'] for r in examples]
    values, report = {}, {'paired_studies': len(ids), 'repeats': repeats,
                          'independent_generalization_test': False,
                          'reference_status': 'Original source membership labels; clinical review pending'}
    for name in ('seed', 'c1'):
        arm = [r for r in records if r['phase'].startswith(f'reserved:{name}:')]
        report[name] = aggregate(arm)
        values[name] = []
        for example_id in ids:
            matches = [r for r in arm if r['example_id'] == example_id]
            phases = {r['phase'] for r in matches}
            if len(matches) != repeats or len(phases) != repeats:
                raise ValueError('Incomplete or duplicated paired observations')
            values[name].append([sum(r['outcome'] == 'correct' for r in matches) / repeats,
                                 sum(r['score'] for r in matches) / repeats])
    diff = np.array(values['c1']) - np.array(values['seed'])
    rng = np.random.default_rng(20261016)
    boot = np.zeros((20000, 2))
    for positive in (True, False):
        indices = [i for i, r in enumerate(examples) if (r['expected_study_id'] is not None) == positive]
        if indices:
            boot += diff[rng.choice(indices, (20000, len(indices)), replace=True)].sum(axis=1)
    boot /= len(ids)
    report['paired_study_bootstrap'] = {
        'resamples': 20000, 'random_seed': 20261016,
        'method': 'Average repetitions within study, then paired class-stratified percentile bootstrap',
        'valid_accuracy_difference': float(diff[:, 0].mean()),
        'utility_difference': float(diff[:, 1].mean()),
        'accuracy_95_interval': np.quantile(boot[:, 0], [.025, .975]).tolist(),
        'utility_95_interval': np.quantile(boot[:, 1], [.025, .975]).tolist()}
    report['paired_studies_detail'] = [
        {'example_id': row['example_id'], 'source_study_id': row['source_study_id'],
         'expected_study_id': row['expected_study_id'],
         'seed_valid_accuracy': values['seed'][i][0], 'c1_valid_accuracy': values['c1'][i][0],
         'accuracy_difference': float(diff[i, 0]), 'utility_difference': float(diff[i, 1])}
        for i, row in enumerate(examples)]
    return report


def run_jobs(config, rows, prompts, directory, repeats, workers, *, model=None, runner=execute_comparison):
    evaluator = ComparisonEvaluator(config, directory, model=model, runner=runner)
    jobs = [(name, repetition, row) for repetition in range(repeats) for row in rows for name in prompts]
    random.Random(20261016).shuffle(jobs)
    stopped = threading.Event()

    def run(job):
        if stopped.is_set():
            return False
        name, repetition, row = job
        _, feedback = evaluator.evaluate(prompts[name], row, phase=f'reserved:{name}:{repetition}')
        # Avoid spending the full benchmark on a broken connection/authentication.
        error = ' '.join(map(str, feedback['errors'])).casefold()
        if feedback['outcome'] == 'execution_failure' and any(word in error for word in (
            'apiconnectionerror', 'apitimeouterror', 'authenticationerror', 'unauthorized',
            'connection refused', 'connecttimeout', 'readtimeout', '401', '403')):
            stopped.set()
        return True

    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, job) for job in jobs]
        for future in as_completed(futures):
            if future.result():
                completed += 1
                if completed % 10 == 0 or completed == len(jobs):
                    print(f'Evaluated {completed}/{len(jobs)}', flush=True)
    if stopped.is_set():
        raise RuntimeError('Connection/authentication failure: stopped pending jobs; partial evaluations saved. Restore the connection and start a new run.')
    return evaluator.records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'matcher.alessandro-hard-gepa.toml')
    parser.add_argument('--benchmark', type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--workers', type=int, default=4, choices=range(1, 9))
    parser.add_argument('--run-id', default=None)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    config = load_config(args.config)
    manifest, rows, prompts = prepare(args.benchmark, config.prompt_optimization.max_prompt_chars)
    run_id = args.run_id or 'reserved76-seed-c1-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if not run_id or Path(run_id).name != run_id or run_id in {'.', '..'}:
        parser.error('--run-id must be a plain directory name')
    directory = config.paths.work_dir / 'comparison_optimization/evaluations' / run_id
    print(f'{len(rows)} studies × 2 prompts × {args.repeats} repetitions = {len(rows) * 2 * args.repeats} task evaluations', flush=True)
    print('Original source labels; clinical review pending. No analyst, reflection or embedding calls.', flush=True)
    print(f'Artifacts: {directory}', flush=True)
    if args.dry_run:
        return
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f'Evaluation already exists: {directory}')
    write_json(directory / 'provenance_manifest.json', {
        'benchmark': str(args.benchmark.resolve()), 'benchmark_manifest_sha256': sha256_file(args.benchmark / 'manifest.json'),
        'benchmark_summary': manifest['summary'], 'prompt_hashes': {n: sha256_text(p) for n, p in prompts.items()},
        'config_hash': config.config_hash, 'model': config.agent.model,
        'repeats': args.repeats, 'workers': args.workers, 'independent_generalization_test': False,
        'script_sha256': sha256_file(Path(__file__)),
        'evaluator_sha256': sha256_file(ROOT / 'src/study_matcher/comparison_optimization.py'),
        'agent_sha256': sha256_file(ROOT / 'src/study_matcher/agent.py'),
        'review_status': 'unreviewed_source_labels', 'ordering_seed': 20261016})
    try:
        records = run_jobs(config, rows, prompts, directory, args.repeats, args.workers,
                           model=create_chat_model(config))
        report = summarize(records, rows, args.repeats)
    except BaseException as exc:
        write_json(directory / 'status.json', {'complete': False, 'error_type': type(exc).__name__, 'error': str(exc)})
        raise
    write_json(directory / 'summary.json', report)
    write_json(directory / 'status.json', {'complete': True})
    write_text(directory / 'report.md', '# Reserved comparison: seed versus C1\n\n'
               'Failure-selected historical cases; original labels remain clinically unreviewed.\n\n'
               '```json\n' + json.dumps(report, indent=2) + '\n```\n')
    print(json.dumps({n: report[n] for n in ('seed', 'c1', 'paired_study_bootstrap')}, indent=2))


if __name__ == '__main__':
    main()
