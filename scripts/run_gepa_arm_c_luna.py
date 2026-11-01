"""Prepare/run arm C: Gemma analyst, GPT-6 Luna reflector, same shared spending ledger."""
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from study_matcher.config import load_config
from study_matcher.comparison_optimization import optimize_comparison
from study_matcher.four_arm_pilot import validate_pilot, open_ledger
from study_matcher.optimizer_roles import RoleSettings, create_optimizer_role
from study_matcher.io import read_json, write_json, sha256_file

EXPERIMENT = ROOT / '.cache/study_matcher/four_arm_experiments/binary-comparison-v1'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', help='Launch the pilot with a fresh run ID; omit to prepare/check without API requests')
    args = parser.parse_args(argv)
    spec = validate_pilot(EXPERIMENT)
    config = load_config(Path(spec['task_config']))
    if config.config_hash != spec['task_config_hash'] or config.evidence.full_text_enabled:
        raise ValueError('Expected frozen full-text-disabled task configuration')
    ledger = open_ledger(EXPERIMENT)
    analyst = RoleSettings(**spec['arms']['C']['analyst'])
    reflector = replace(RoleSettings(**spec['arms']['C']['reflection']), model='gpt-6-luna')
    plan = {'base_experiment_sha256': sha256_file(EXPERIMENT / 'experiment.json'),
            'dataset': spec['dataset'], 'dataset_manifest_sha256': spec['dataset_manifest_sha256'],
            'arm': 'C', 'analyst': asdict(analyst), 'reflection': asdict(reflector),
            'optimization': spec['optimization'], 'budget': spec['budget'],
            'pricing': {'input_usd_per_million': .1, 'output_usd_per_million': .5,
                        'cache_write_usd_per_million': .125,
                        'source': 'https://developers.openai.com/api/docs/models/gpt-6-luna',
                        'verified_on': '2026-10-23'},
            'note': 'Model variant of arm C; prior Sol check receipts remain in the same shared ledger.'}
    frozen = EXPERIMENT / 'arm-c-gpt6-luna-v1.json'
    if frozen.exists() and read_json(frozen) != plan:
        raise ValueError('Frozen Luna plan changed; do not silently modify an experiment')
    if not frozen.exists():
        write_json(frozen, plan)
    print('Arm C: Gemma analyst, GPT-6 Luna reflector, high reasoning; Gemma task model.', flush=True)
    print('200 training pairs (100 positive/100 negative); 200 selection-validation pairs; full text disabled.', flush=True)
    print('10 iterations; minibatch 32; replay 32; metric budget 4000.', flush=True)
    print(f'Shared accounted spend: ${ledger.snapshot()["accounted_usd"]:.6f}/$10; arm C cap $2.50.', flush=True)
    if not args.run_id:
        print('Prepared and checked locally. Supply --run-id to launch; no API requests made.', flush=True)
        return
    if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in {'.', '..'}:
        raise ValueError('Use a plain fresh run ID')
    directory = config.paths.work_dir / 'comparison_optimization/runs' / args.run_id
    if directory.exists() and any(directory.iterdir()):
        raise ValueError('Run already exists; choose a new run ID')
    roles = {name: create_optimizer_role(config, settings, role=name, arm='C', ledger=ledger)
             for name, settings in [('analyst', analyst), ('reflection', reflector)]}
    settings = spec['optimization']
    try:
        result = optimize_comparison(config, dataset=Path(spec['dataset']), run_id=args.run_id,
            seed_prompt=Path(spec['dataset']) / 'seed_prompt.txt', budget=settings['metric_budget'],
            minibatch=settings['minibatch'], iterations=settings['iterations'], replay_size=settings['replay_size'],
            analyze=True, reflection_lm=roles['reflection'], analyst_lm=roles['analyst'])
        print(result, flush=True)
    finally:
        write_json(EXPERIMENT / 'budget_status.json', ledger.snapshot())
        if directory.exists():
            write_json(directory / 'paid_arm_plan.json', plan)


if __name__ == '__main__':
    main()
