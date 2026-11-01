"""Gemma-only control for the frozen 200/200 paid-model pilot."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from study_matcher.config import load_config
from study_matcher.four_arm_pilot import validate_pilot, open_ledger, run_prepared_arm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', help='Fresh run ID; omit to check locally without model calls')
    args = parser.parse_args()
    experiment = ROOT / '.cache/study_matcher/four_arm_experiments/binary-comparison-v1'
    spec = validate_pilot(experiment)
    config = load_config(Path(spec['task_config']))
    if config.config_hash != spec['task_config_hash'] or config.evidence.full_text_enabled:
        raise ValueError('Expected frozen full-text-disabled configuration')
    if any(role['provider'] != 'gemma' for role in spec['arms']['A'].values()):
        raise ValueError('Arm A must be Gemma-only')
    open_ledger(experiment)
    print('Arm A: Gemma analyst and reflector; frozen 200/200 cohort, seed and optimization settings.', flush=True)
    print(spec['optimization'], flush=True)
    if not args.run_id:
        print('Local check passed; no model calls.', flush=True)
        return
    if Path(args.run_id).name != args.run_id or args.run_id in {'.', '..'}:
        raise ValueError('Use a plain fresh run ID')
    directory = config.paths.work_dir / 'comparison_optimization/runs' / args.run_id
    if directory.exists() and any(directory.iterdir()):
        raise ValueError('Run already exists; choose a new run ID')
    run_prepared_arm(config, experiment, 'A', run_id=args.run_id)


if __name__ == '__main__':
    main()
