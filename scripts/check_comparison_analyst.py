"""Small training-only analyst check using saved task outputs; no task/embedding calls."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from study_matcher.comparison_feedback import TaskEvidenceAnalyst, technical_diagnostics
from study_matcher.comparison_analyst_model import create_analyst_lm
from study_matcher.comparison_optimization import OBJECTIVE
from study_matcher.config import load_config
from study_matcher.io import sha256_text, write_json

DEFAULT_RUN = ROOT / '.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v2-analyst-on-20261012-210537'
REGRESSION_CASE = 'train:query:bibliographic_report:34721'


def select_cases(source: Path, parent_hash: str, *, failure_cases=2, control_cases=2, excluded=None, case_set='technical') -> list[dict]:
    excluded = set(excluded or [])
    # One prompt only; latest observation per case, as in the real analyst.
    # Retain file offsets, not hundreds of large evidence/trace records in RAM.
    latest = {}
    with (source / 'metric_evaluations.jsonl').open() as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            row = json.loads(line)
            if row['split'] == 'train' and row['candidate_sha256'] == parent_hash and row['example_id'] not in excluded:
                latest[row['example_id']] = {"example_id": row['example_id'], "outcome": row['outcome'], "offset": offset}
    categories = ['invalid_output'] if case_set == 'technical' else ['false_support', 'missed_match', 'reference_candidate_rejected']
    buckets = {kind: sorted((r for r in latest.values() if r['outcome'] == kind),
                key=lambda r: (r['example_id'] != REGRESSION_CASE, r['example_id'])) for kind in categories}
    failures = []
    # Round-robin balances failure categories, deterministically, without duplicates.
    while any(buckets.values()):
        for kind in categories:
            if buckets[kind]:
                failures.append(buckets[kind].pop(0))
    controls = sorted((r for r in latest.values() if r['outcome'] == 'correct'), key=lambda r: r['example_id'])
    if len(failures) < failure_cases or len(controls) < control_cases:
        raise ValueError(f'Need {failure_cases} {case_set} failures and {control_cases} correct training controls after exclusions')
    selected = failures[:failure_cases] + controls[:control_cases]
    if case_set == 'technical' and not excluded and selected[0]['example_id'] != REGRESSION_CASE:
        raise ValueError('The historical E17 regression case is unavailable as an invalid-output case')
    records = []
    with (source / 'metric_evaluations.jsonl').open() as stream:
        for row in selected:
            stream.seek(row['offset'])
            records.append(json.loads(stream.readline()))
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'matcher.alessandro-hard-gepa.toml')
    parser.add_argument('--source-run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--max-calls', type=int, default=10)
    parser.add_argument('--dry-run', action='store_true', help='Prepare and validate inputs without any model call')
    parser.add_argument('--failure-cases', type=int, default=2, choices=range(1, 5))
    parser.add_argument('--control-cases', type=int, default=2, choices=range(1, 3))
    parser.add_argument('--exclude-check', type=Path, action='append', default=[], help='Prior check directory whose cases must be excluded; repeatable')
    parser.add_argument('--case-set', choices=['technical', 'identity'], default='technical')
    parser.add_argument('--exclude-prior-checks', action='store_true', help='Exclude cases from all completed live analyst checks')
    args = parser.parse_args(argv)
    if not 2 <= args.max_calls <= 10:
        parser.error('--max-calls must be between 2 and 10 for this small check')
    config = load_config(args.config)
    prompt = (args.source_run / 'best_prompt.txt').read_text()
    summary = json.loads((args.source_run / 'optimization_summary.json').read_text())
    if sha256_text(prompt) != summary['best_sha256']:
        raise ValueError('Saved selected prompt hash changed')
    config = replace(config, prompt_optimization=replace(config.prompt_optimization,
                     failure_analysis_max_calls=args.max_calls))
    excluded = set()
    previous_checks = list(args.exclude_check)
    if args.exclude_prior_checks:
        previous_checks += [p.parent for p in (config.paths.work_dir / 'development_checks').glob('comparison-analyst-*/summary.json')]
    for previous in previous_checks:
        excluded.update(json.loads((previous / 'provenance.json').read_text())['example_ids'])
    print(f'Selecting {args.failure_cases + args.control_cases} saved training cases; excluding {len(excluded)} prior examples. No task-model calls.', flush=True)
    records = select_cases(args.source_run, sha256_text(prompt), failure_cases=args.failure_cases,
                           control_cases=args.control_cases, excluded=excluded, case_set=args.case_set)
    directory = config.paths.work_dir / 'development_checks' / ('comparison-analyst-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / 'selected_training_cases.json', records)
    provenance = {'mode': 'dry_run' if args.dry_run else 'live_analyst_only',
                  'source_run': str(args.source_run.resolve()), 'parent_sha256': sha256_text(prompt),
                  'example_ids': [r['example_id'] for r in records], 'splits': sorted({r['split'] for r in records}),
                  'reflection_model': config.prompt_optimization.reflection_model,
                  'analyst_reasoning_effort': config.prompt_optimization.analyst_reasoning_effort,
                  'analyst_max_output_tokens': config.prompt_optimization.analyst_max_output_tokens,
                  'max_analyst_calls': args.max_calls, 'task_calls': 0, 'embedding_calls': 0,
                  'writer_calls': 0, 'config_hash': config.config_hash, 'excluded_example_ids': sorted(excluded),
                  'case_set': args.case_set, 'selected_outcomes': [r['outcome'] for r in records],
                  'failure_cases': args.failure_cases, 'control_cases': args.control_cases}
    write_json(directory / 'provenance.json', provenance)
    print(f'Artifacts: {directory}', flush=True)
    if args.dry_run:
        print(f'Dry run passed: {args.failure_cases} {args.case_set} failures + {args.control_cases} successes, training only. No model contacted.')
        return 0
    lm = create_analyst_lm(config)
    calls = 0
    def tracked(request):
        nonlocal calls
        calls += 1
        print(f'Analyst call {calls}/{args.max_calls} ({len(request):,} input characters)', flush=True)
        result = lm(request)
        for attr in ('total_tokens_in', 'total_tokens_out', 'total_reasoning_tokens', 'call_usage'):
            setattr(tracked, attr, getattr(lm, attr, None) if attr != 'call_usage' else getattr(lm, attr, []))
        write_json(directory / 'lm_usage.json', {'completed_calls': calls,
                   'input_tokens': lm.total_tokens_in, 'output_tokens': lm.total_tokens_out,
                   'reasoning_tokens': getattr(lm, 'total_reasoning_tokens', None),
                   'calls_with_reported_reasoning_usage': getattr(lm, 'reasoning_usage_calls', None),
                   'per_call_usage': getattr(lm, 'call_usage', []),
                   'reported_cost_usd': lm.total_cost,
                   'note': 'Usage/cost as exposed by GEPA LM; zero may mean unavailable pricing/usage.'})
        return result
    for attr in ('total_tokens_in', 'total_tokens_out', 'total_reasoning_tokens', 'call_usage'):
        setattr(tracked, attr, getattr(lm, attr, None) if attr != 'call_usage' else getattr(lm, attr, []))
    evaluator = SimpleNamespace(config=config, directory=directory, records=records)
    report = TaskEvidenceAnalyst(tracked, evaluator).analyze(prompt, 1, OBJECTIVE)
    facts = {r['example_id']: technical_diagnostics(r['feedback']['input'], r['output'], r['errors']) for r in records}
    result = {'analyst': report, 'deterministic_case_facts': facts,
              'interpretation': 'Inspect findings against deterministic facts. A complete report is not proof of correct diagnosis. Clinical claims need human review.',
              'task_calls': 0, 'embedding_calls': 0, 'writer_calls': 0}
    write_json(directory / 'summary.json', result)
    findings = (report.get('analysis') or {}).get('findings', [])
    lines = ['# Small training-only analyst check', '', f"Status: {report['status']}; investigation complete: {report['investigation_complete']}; calls: {report['llm_calls']}; actionable findings: {report['actionable_findings']}.",
             '', f'{args.failure_cases} saved {args.case_set} training failures and {args.control_cases} correct controls. No new matcher, embedding or reflection-writer calls.',
             '', 'Review the exact transcript and read coverage in `analysis/001.json`, full saved inputs in `selected_training_cases.json`, and deterministic facts in `summary.json`.',
             '', 'Completion is not diagnosis accuracy. For identity cases, independently review clinical evidence, abstentions and source-label ambiguity. For citation errors, check actual publication ownership.', '']
    for i, finding in enumerate(findings, 1):
        lines.extend([f'## Finding {i}', '', '```json', json.dumps(finding, ensure_ascii=False, indent=2), '```', ''])
    (directory / 'report.md').write_text('\n'.join(lines))
    print(f"Done: {report['status']}; actionable findings: {report['actionable_findings']}.\nReport: {directory / 'report.md'}", flush=True)
    return 0 if report['status'] == 'complete' and report['investigation_complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
