"""Stage binary verifier development: evaluate 2k, mine pairs, then optimize."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from study_matcher.config import load_config
from study_matcher.io import read_json, read_jsonl, write_json, write_jsonl
from study_matcher.runner import run_sample
from study_matcher.vector_store import build_index, StudyVectorStore
from study_matcher.failure_analysis import diagnose_run
from study_matcher.cli import evaluate_run
from study_matcher.pairwise_dataset import load_pairwise_dataset
from study_matcher.pairwise_failure_training import prepare_failure_training_pairs
from study_matcher.pairwise_optimization import judge_pair
from study_matcher.comparison_optimization import optimize_comparison


class CachedOnly:
    def embed_documents(self, texts):
        raise RuntimeError('Missing embedding cache entry; paid embedding calls are disabled')

    def embed_query(self, text):
        raise RuntimeError('Missing stored query vector; paid embedding calls are disabled')


def export_pair_outcomes(config, run_dir):
    """Audit actual calls, retaining source study IDs for clustered analysis."""
    queries = {r['query_id']: r for r in read_jsonl(config.sample_dir / 'benchmark_queries.jsonl')}
    rows = []
    for trace in read_jsonl(run_dir / 'traces.jsonl'):
        query = queries[trace['query_id']]
        for event in trace.get('provenance', {}).get('events', []):
            d = event.get('details', {})
            if event.get('event_type') != 'tool_execution' or d.get('tool') != 'verify_candidate_study' or not d.get('input'):
                continue
            packet, output = d['input'], d.get('result')
            expected = packet['candidate_study']['study_id'] == query.get('expected_study_id')
            example = {'input': packet, 'expected_same_study': expected}
            judgment = judge_pair(example, output)
            if isinstance(output, dict) and output.get('error'):
                judgment = {**judgment, 'outcome': 'execution_failure', 'errors': [output.get('error_type', output['error'])]}
            rows.append({'query_id': query['query_id'], 'source_study_id': query['source_study_id'],
                         'sequence': event['sequence'], 'expected_same_study': expected,
                         'input': packet, 'output': output, **judgment})
    write_jsonl(run_dir / 'pair_verifications.jsonl', rows)
    write_jsonl(run_dir / 'pair_failures.jsonl', [r for r in rows if r['outcome'] != 'correct'])
    from collections import Counter
    summary = {'verification_calls': len(rows), 'unique_query_studies': len({r['source_study_id'] for r in rows}),
               'outcomes': dict(Counter(r['outcome'] for r in rows)),
               'interpretation': 'Observed calls selected by the search policy; repeated calls are not independent studies. Errors are not negative decisions.'}
    write_json(run_dir / 'pair_summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['evaluate', 'prepare', 'optimize'], default='evaluate')
    parser.add_argument('--run-id')
    parser.add_argument('--config', type=Path, default=ROOT / 'matcher.alessandro-pairwise.toml')
    parser.add_argument('--comparison-prompt', type=Path, help='Override verifier prompt for full-matcher evaluation only')
    parser.add_argument('--sweep-run', help='Completed new pairwise sweep ID, required for prepare')
    parser.add_argument('--dataset', type=Path, default=ROOT / '.cache/study_matcher/comparison_optimization/datasets/alessandro-pairwise-all-comparison-failures-1k-v3')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.comparison_prompt and args.stage != 'evaluate':
        parser.error('--comparison-prompt is supported only with --stage evaluate')
    config = load_config(args.config)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_id = args.run_id or f'alessandro-pairwise-{args.stage}-{stamp}'
    if Path(run_id).name != run_id or run_id in {'.', '..'}:
        raise ValueError('Use a plain run ID')
    prompts = ROOT / 'prompts/study_matcher/pairwise'
    manager = (prompts / 'manager_seed.txt').read_text()
    verifier_path = args.comparison_prompt or prompts / 'verification_seed.txt'
    verifier = verifier_path.read_text()
    if not verifier.strip():
        raise ValueError('Comparison prompt must not be empty')
    if config.agent.comparison_mode != 'pairwise' or not config.agent.comparison_enabled:
        raise ValueError('Enable the pairwise tool')
    if args.stage == 'evaluate':
        queries = list(read_jsonl(config.sample_dir / 'benchmark_queries.jsonl'))
        expected_count = 100 if config.sample.name == 'alessandro-mvp' else 2000
        if len(queries) != expected_count:
            raise ValueError(f'Expected {expected_count} prepared cases')
        from hashlib import sha256
        print(f'Run: {run_id}; {len(queries)} full matcher cases, {config.agent.evaluation_workers} workers. Manager seed; verifier: {verifier_path}; SHA256: {sha256(verifier.encode()).hexdigest()}. No GEPA or paid embeddings.', flush=True)
        if args.dry_run:
            return
        build_index(config, embedding_client=CachedOnly())
        store = StudyVectorStore(config, embedding_client=CachedOnly())
        run_sample(config, run_id=run_id, vector_store=store, manager_prompt=manager, comparison_prompt=verifier)
        directory = config.runs_dir / run_id
        diagnose_run(config, directory, vector_store=store)
        write_json(directory / 'metrics.json', evaluate_run(config, run_id))
        print(export_pair_outcomes(config, directory))
        print(f'Artifacts: {directory}', flush=True)
        if expected_count == 2000:
            print(f'Next: .venv/bin/python scripts/run_pairwise_pipeline.py --stage prepare --sweep-run {run_id}', flush=True)
        else:
            print('MVP complete. Review results before the 2000-case sweep.', flush=True)
    elif args.stage == 'prepare':
        if not args.sweep_run or Path(args.sweep_run).name != args.sweep_run or args.sweep_run in {'.', '..'}:
            parser.error('--sweep-run requires the completed pairwise sweep ID')
        if args.dry_run:
            print(f'Would mine training pairs from {args.sweep_run}; no files changed.')
            return
        source = ROOT / '.cache/study_matcher/comparison_optimization/datasets/alessandro-pairwise-hard-1k-withheld-v2'
        result = prepare_failure_training_pairs(config.sample_dir, config.runs_dir / args.sweep_run, source, args.dataset)
        print(result['splits'])
        print('All current comparison failures are development cases; no reserved test is created.')
        print('Selection:', result['selection'])
        import shlex
        print(f'Ready: .venv/bin/python scripts/run_pairwise_pipeline.py --stage optimize --dataset {shlex.quote(str(args.dataset))}')
    else:
        manifest, splits = load_pairwise_dataset(args.dataset)
        print(f'Binary GEPA: {len(splits["train"])} train / {len(splits["validation"])} validation; analyst/writer high; replay32; run {run_id}', flush=True)
        if args.dry_run:
            return
        result = optimize_comparison(config, dataset=args.dataset, run_id=run_id,
                                     seed_prompt=prompts / 'verification_seed.txt',
                                     budget=10000, minibatch=32, iterations=50, replay_size=32, analyze=True)
        print(result)


if __name__ == '__main__':
    main()
