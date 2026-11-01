"""Paired training-only writer check: identical saved requests, default vs high reasoning."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from study_matcher.comparison_analyst_model import CompatibleAnalystLM
from study_matcher.comparison_dataset import load_comparison_dataset
from study_matcher.comparison_optimization import ComparisonEvaluator, aggregate, prompt_errors
from study_matcher.config import load_config
from study_matcher.io import canonical_json, sha256_file, sha256_text, write_json
from study_matcher.optimization_strategy import parse_reflection_response, proposal_quality

DEFAULT_RUN = ROOT / '.cache/study_matcher/comparison_optimization/runs/alessandro-comparison-v3-analyst-high-20261013-201227'


def select_ids(decision, count):
    """Freeze failure/success controls before generating either new prompt."""
    pairs = list(zip(decision['minibatch_ids'], decision['parent_scores'], strict=True))
    if any(not i.startswith('train:') for i, _ in pairs):
        raise ValueError('Only training cases allowed')
    failures = sorted(i for i, score in pairs if score != 1)
    successes = sorted(i for i, score in pairs if score == 1)
    chosen = failures[:count // 2] + successes[:count // 2]
    chosen += sorted(set(i for i, _ in pairs) - set(chosen))[:count-len(chosen)]
    if len(chosen) != count or len(set(chosen)) != count:
        raise ValueError('Insufficient distinct training cases')
    return chosen


def check_response(raw, parent, request, max_chars):
    parsed, normalizations = parse_reflection_response(raw)
    prompt = parsed['prompt'].strip()
    quality = proposal_quality(parent, prompt, request)
    errors = prompt_errors(prompt, max_chars) + quality['reasons']
    return {'parsed': parsed, 'prompt': prompt, 'quality': quality,
            'errors': errors, 'eligible': not errors, 'normalizations': normalizations}


def paired(before, after):
    a = {r['example_id']: r for r in before}
    b = {r['example_id']: r for r in after}
    if set(a) != set(b):
        raise ValueError('Paired evaluation case IDs differ')
    return {'cases': len(a), 'utility_delta': sum(b[i]['score']-a[i]['score'] for i in a)/len(a),
            'fixes': [i for i in sorted(a) if a[i]['outcome'] != 'correct' and b[i]['outcome'] == 'correct'],
            'regressions': [i for i in sorted(a) if a[i]['outcome'] == 'correct' and b[i]['outcome'] != 'correct']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'matcher.alessandro-hard-gepa.toml')
    parser.add_argument('--source-run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--proposals', type=int, nargs='+', default=[6, 11, 29])
    parser.add_argument('--cases', type=int, default=16, choices=[8, 16, 32])
    parser.add_argument('--workers', type=int, default=4, choices=range(1, 9))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if config.agent.provider != 'openai_compatible' or config.prompt_optimization.reflection_model != f'openai/{config.agent.model}':
        raise ValueError('This controlled probe requires the configured matching Gemma endpoint')
    source = args.source_run
    provenance = json.loads((source/'provenance_manifest.json').read_text())
    dataset = Path(provenance['dataset_dir'])
    _, splits = load_comparison_dataset(dataset)
    train = {r['example_id']: r for r in splits['train']}
    seed = (source/'seed_prompt.txt').read_text()
    decisions = [json.loads(l) for l in (source/'proposal_decisions.jsonl').read_text().splitlines()]
    directory = config.paths.work_dir/'development_checks'/('comparison-reflection-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    proposal_numbers = [int(p.stem) for p in sorted((source/'proposals').glob('*.json'))]
    if len(proposal_numbers) != len(decisions):
        raise ValueError('Proposal/decision counts differ; cannot align saved minibatches')
    decision_by_proposal = dict(zip(proposal_numbers, decisions, strict=True))
    packets = []
    for number in args.proposals:
        saved = json.loads((source/'proposals'/f'{number:03d}.json').read_text())
        if saved['parent_sha256'] != sha256_text(seed):
            raise ValueError('Probe expects seed-parent proposals')
        request = saved['reflection_input']
        feedback = json.loads(request.split('\nTRAINING FEEDBACK\n', 1)[1].rsplit('\nReturn JSON', 1)[0])
        if any(r.get('split') != 'train' for r in feedback):
            raise ValueError('Non-training reflection input')
        ids = select_ids(decision_by_proposal[number], args.cases)
        packets.append({'proposal': number, 'request': request, 'request_sha256': sha256_text(request),
                        'examples': [train[i] for i in ids]})
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory/'frozen_inputs.json', packets)
    write_json(directory/'provenance.json', {'source_run': str(source), 'dataset': str(dataset),
        'config_sha256': sha256_file(args.config), 'script_sha256': sha256_file(Path(__file__)),
        'seed_sha256': sha256_text(seed), 'model': config.agent.model, 'efforts': ['default','high'],
        'max_output_tokens': 16384, 'task_reasoning_effort': config.agent.reasoning_effort,
        'proposals': args.proposals, 'cases_per_proposal': args.cases, 'workers': args.workers,
        'max_reflection_calls': 2*len(packets), 'max_task_evaluations': 3*args.cases*len(packets),
        'mode': 'dry_run' if args.dry_run else 'live',
        'selection': 'Preselected proposal themes: citation scope, competing identity rules, protocol/project scope. Half historical failures/half successes where available.',
        'limitations': 'Exploratory training-only check; cases were visible in reflection feedback; one generation per effort/input; no statistical or generalization claim.'})
    print(f'Artifacts: {directory}', flush=True)
    if args.dry_run:
        print('Validated frozen inputs; no model calls.', flush=True)
        return 0
    report = []
    for block, packet in enumerate(packets):
        number = packet['proposal']
        prompts = {'seed': seed}
        generations = {}
        # Counterbalance call order; identical transport and allowance in both arms.
        arms = ['default','high'] if block % 2 == 0 else ['high','default']
        for arm in arms:
            lm_config = replace(config, prompt_optimization=replace(config.prompt_optimization,
                analyst_reasoning_effort=None if arm == 'default' else 'high', analyst_max_output_tokens=16384))
            lm = CompatibleAnalystLM(lm_config)
            result = {'effort': arm, 'request_sha256': packet['request_sha256']}
            print(f'Proposal {number}: generating {arm}', flush=True)
            try:
                raw = lm(packet['request'])
                result['raw_response'] = raw
                result.update(check_response(raw, seed, packet['request'], config.prompt_optimization.max_prompt_chars))
                if result['eligible']:
                    prompts[arm] = result['prompt']
            except Exception as exc:
                result.update(eligible=False, error=f'{type(exc).__name__}: {exc}')
            result['usage'] = lm.call_usage
            generations[arm] = result
            write_json(directory/f'proposal-{number:03d}-{arm}.json', result)
        evaluator = ComparisonEvaluator(config, directory/f'evaluation-{number:03d}')
        jobs = [(name, ex) for ex in packet['examples'] for name in prompts]
        random.Random(20261014+number).shuffle(jobs)
        def evaluate(job):
            name, example = job
            evaluator.evaluate(prompts[name], example, phase=name)
        print(f'Proposal {number}: evaluating {len(jobs)} paired training tasks', flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for completed, _ in enumerate(pool.map(evaluate, jobs), 1):
                if completed % 8 == 0:
                    print(f'Proposal {number}: {completed}/{len(jobs)} evaluations complete', flush=True)
        rows = {name: [r for r in evaluator.records if r['phase']==name] for name in prompts}
        entry = {'proposal': number, 'generation_eligible': {k:v['eligible'] for k,v in generations.items()},
                 'metrics': {name: aggregate(records) for name,records in rows.items()},
                 'versus_seed': {name: paired(rows['seed'], rows[name]) for name in rows if name!='seed'},
                 'high_versus_default': paired(rows['default'],rows['high']) if 'default' in rows and 'high' in rows else None}
        report.append(entry)
        write_json(directory/'summary.json', {'complete':len(report)==len(packets), 'results':report})
    lines = ['# Reflection reasoning check', '', 'Exploratory training-only comparison; one generation per arm/input. No independent test.', '',
             '| Source proposal | Arm | Utility | Valid correct | False support | Valid output |', '|---|---|---:|---:|---:|---:|']
    for entry in report:
        for arm,m in entry['metrics'].items():
            lines.append(f"| {entry['proposal']} | {arm} | {m['mean_utility']:.3f} | {m['valid_decision_accuracy']:.1%} | {m['false_support_rate']:.1%} | {m['valid_output_rate']:.1%} |")
    (directory/'report.md').write_text('\n'.join(lines)+'\n')
    print(f'Completed: {directory / "report.md"}', flush=True)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
