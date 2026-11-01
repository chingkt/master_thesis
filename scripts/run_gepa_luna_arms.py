"""Run selected Gemma/OpenAI optimizer arms sequentially, sharing the $10 ledger."""
import argparse
from dataclasses import replace, asdict
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from study_matcher.config import load_config
from study_matcher.four_arm_pilot import validate_pilot, open_ledger
from study_matcher.optimizer_roles import RoleSettings, create_optimizer_role
from study_matcher.optimizer_budget import BudgetStop
from study_matcher.comparison_optimization import optimize_comparison
from study_matcher.io import write_json, sha256_file, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', nargs='+', choices=['A', 'B', 'C', 'D'], default=['A', 'B', 'C', 'D'])
    parser.add_argument('--check-only', action='store_true', help='Validate locally without any model calls')
    parser.add_argument('--paid-model', choices=['gpt-6-luna', 'gpt-6-sol'], default='gpt-6-luna')
    args = parser.parse_args()
    if len(set(args.arms)) != len(args.arms):
        parser.error('Do not repeat an arm')
    experiment = ROOT / '.cache/study_matcher/four_arm_experiments/binary-comparison-v1'
    spec = validate_pilot(experiment)
    config = load_config(Path(spec['task_config']))
    if config.config_hash != spec['task_config_hash'] or config.evidence.full_text_enabled:
        raise ValueError('Expected frozen full-text-disabled configuration')
    ledger = open_ledger(experiment)
    settings = spec['optimization']
    plans = {}
    for arm in args.arms:
        roles = {name: RoleSettings(**value) for name, value in spec['arms'][arm].items()}
        roles = {name: replace(role, model=args.paid_model) if role.provider == 'openai' else role
                 for name, role in roles.items()}
        plans[arm] = roles
        print(f'{arm}: analyst={roles["analyst"].model}; reflector={roles["reflection"].model}', flush=True)
    print('Each arm: same 200 training/200 validation pairs and frozen seed; high reasoning; no full text.', flush=True)
    print(settings, flush=True)
    print(f'Shared budget accounted: ${ledger.snapshot()["accounted_usd"]:.6f}/$10.', flush=True)
    if args.check_only:
        print('Local checks passed; no model calls.', flush=True)
        return
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    for arm, role_settings in plans.items():
        tag = 'sol' if args.paid_model == 'gpt-6-sol' else 'luna'
        run_id = f'binary-arm-{arm.lower()}-{tag}-factorial-{stamp}'
        directory = config.paths.work_dir / 'comparison_optimization/runs' / run_id
        if directory.exists():
            raise ValueError('Run directory already exists')
        plan = {'base_experiment_sha256': sha256_file(experiment / 'experiment.json'),
                'arm': arm, 'roles': {name: asdict(value) for name, value in role_settings.items()},
                'dataset': spec['dataset'], 'optimization': settings, 'budget': spec['budget'],
                'paid_model': args.paid_model, 'full_text': False,
                'pricing_source': f'https://developers.openai.com/api/docs/models/{args.paid_model}',
                'note': 'Fresh sequential run. All previous charges remain in the shared ledger.'}
        print(f'Starting {run_id}', flush=True)
        roles = {name: create_optimizer_role(config, value, role=name, arm=arm, ledger=ledger)
                 for name, value in role_settings.items()}
        try:
            optimize_comparison(config, dataset=Path(spec['dataset']), run_id=run_id,
                seed_prompt=Path(spec['dataset']) / 'seed_prompt.txt', budget=settings['metric_budget'],
                minibatch=settings['minibatch'], iterations=settings['iterations'], replay_size=settings['replay_size'],
                analyze=True, reflection_lm=roles['reflection'], analyst_lm=roles['analyst'])
        except BudgetStop as exc:
            # A per-arm limit must not silently prevent the other arms from
            # being attempted. Unknown charges remain a global fail-closed halt.
            status = ledger.snapshot()
            if directory.exists():
                write_json(directory / 'paid_budget_stop.json', {'reason': str(exc), 'budget': status,
                    'complete': False, 'note': 'Budget stop is not a task-model failure.'})
            print(f'Incomplete {run_id}: {exc}', flush=True)
            if status['flags'].get('halted'):
                print('Shared ledger halted; no further arms will run.', flush=True)
                break
            continue
        finally:
            write_json(experiment / 'budget_status.json', ledger.snapshot())
            if directory.exists():
                write_json(directory / 'paid_arm_plan.json', plan)
        print(f'Completed {run_id}', flush=True)


if __name__ == '__main__':
    main()
