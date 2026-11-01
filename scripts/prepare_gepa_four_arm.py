"""Prepare/check the four-arm comparison pilot locally. Never calls an API."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from study_matcher.config import load_config
from study_matcher.four_arm_pilot import prepare_pilot, validate_pilot, open_ledger, tighten_pilot_budget
from study_matcher.io import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--tighten-budget', action='store_true', help='Lower the existing shared budget to $10; preserve all charges; no API calls')
    args = parser.parse_args()
    experiment = ROOT / '.cache/study_matcher/four_arm_experiments/binary-comparison-v1'
    config = load_config(ROOT / 'matcher.alessandro-pairwise.toml')
    if args.tighten_budget:
        tighten_pilot_budget(experiment)
        spec = validate_pilot(experiment)
    elif args.check_only:
        spec = validate_pilot(experiment)
        if spec['task_config_hash'] != config.config_hash:
            raise ValueError('Current task config differs from frozen experiment')
    else:
        spec = prepare_pilot(config,
            source=ROOT / '.cache/study_matcher/comparison_optimization/datasets/alessandro-pairwise-all-comparison-failures-1k-v3',
            output=ROOT / '.cache/study_matcher/comparison_optimization/datasets/alessandro-pairwise-paid-pilot-200-v1',
            seed_prompt=ROOT / 'prompts/study_matcher/pairwise/verification_seed.txt', experiment=experiment)
    budget = open_ledger(experiment).snapshot()
    write_json(experiment / 'budget_status.json', budget)
    print(f'Frozen pilot: {spec["dataset"]}; 200 train / 200 validation; shared seed; four role configurations.')
    print(f'Experiment: {experiment}')
    print(f'Accounted budget: ${budget["accounted_usd"]:.2f} / ${spec["budget"]["total_usd"]:.2f}. No model, Qdrant or embedding requests made.')


if __name__ == '__main__':
    main()
