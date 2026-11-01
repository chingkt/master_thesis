"""Small live check of the real binary GEPA analyst/reflector; shared $10 ledger.

Uses only saved training observations. No task-model, retrieval or embedding calls.
"""
from __future__ import annotations

import argparse
from dataclasses import replace, asdict
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from check_comparison_analyst import select_cases
from study_matcher.comparison_optimization import ComparisonReflection
from study_matcher.config import load_config
from study_matcher.four_arm_pilot import validate_pilot, open_ledger
from study_matcher.io import read_json, read_jsonl, write_json, sha256_text, sha256_file
from study_matcher.optimizer_budget import BudgetStop
from study_matcher.optimizer_roles import RoleSettings, create_optimizer_role
from study_matcher.pairwise_optimization import PairwiseEvaluator

EXPERIMENT = ROOT / '.cache/study_matcher/four_arm_experiments/binary-comparison-v1'
SOURCE = ROOT / '.cache/study_matcher/comparison_optimization/runs/alessandro-pairwise-all-failures-v3-gepa'


class RecordedRole:
    """Record exact text exchanges without changing the production role interface."""
    def __init__(self, lm, directory, role):
        self.lm, self.directory, self.role, self.calls = lm, directory, role, 0

    def __getattr__(self, name):
        return getattr(self.lm, name)

    def __call__(self, request):
        self.calls += 1
        path = self.directory / 'exchanges' / f'{self.role}-{self.calls:02d}.json'
        record = {'role': self.role, 'input': request, 'status': 'prepared'}
        write_json(path, record)
        print(f'{self.role}: call {self.calls}', flush=True)
        try:
            result = self.lm(request)
            record.update(status='completed', output=result)
            return result
        except BaseException as exc:
            record.update(status='failed', error_type=type(exc).__name__)
            raise
        finally:
            record['usage_receipts'] = self.lm.call_usage
            write_json(path, record)


def prepare_records(source, pilot):
    prompt = (source / 'seed_prompt.txt').read_text()
    provenance = read_json(source / 'provenance_manifest.json')
    if sha256_text(prompt) != provenance['seed_prompt_sha256']:
        raise ValueError('Historical seed hash differs')
    train = {r['example_id']: r for r in read_jsonl(pilot / 'train.jsonl')}
    # Exclude everything except pilot training IDs before selecting observations.
    all_ids = {r['example_id'] for r in read_jsonl(Path(provenance['dataset_dir']) / 'train.jsonl')}
    rows = select_cases(source, sha256_text(prompt), failure_cases=2, control_cases=1,
                        excluded=all_ids - set(train), case_set='identity')
    for row in rows:
        example = train[row['example_id']]
        if row['split'] != 'train' or row['packet_sha256'] != example['packet_sha256']:
            raise ValueError('Training observation does not match the frozen pilot')
        if row['feedback']['input'] != example['input'] or example['input'].get('targeted_full_text_evidence'):
            raise ValueError('Expected unchanged full-text-disabled training evidence')
    return prompt, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--arm-c-luna', action='store_true',
                        help='Use Gemma analyst and GPT-6 Luna reflector; charge shared arm C allowance')
    args = parser.parse_args(argv)
    spec = validate_pilot(EXPERIMENT)
    config = load_config(Path(spec['task_config']))  # Loads .env without printing credentials.
    if config.config_hash != spec['task_config_hash'] or config.evidence.full_text_enabled:
        raise ValueError('Expected the frozen full-text-disabled task configuration')
    ledger = open_ledger(EXPERIMENT)
    arm = 'C' if args.arm_c_luna else 'D'
    role_settings = {name: RoleSettings(**value) for name, value in spec['arms'][arm].items()}
    if args.arm_c_luna:
        role_settings['reflection'] = replace(role_settings['reflection'], model='gpt-6-luna')
    prompt, records = prepare_records(SOURCE, Path(spec['dataset']))
    directory = config.paths.work_dir / 'development_checks' / (
        'openai-optimizer-interfaces-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / 'selected_training_cases.json', records)
    write_json(directory / 'provenance.json', {
        'source_run': str(SOURCE), 'experiment': str(EXPERIMENT), 'arm': arm,
        'parent_sha256': sha256_text(prompt), 'script_sha256': sha256_file(Path(__file__)),
        'example_ids': [r['example_id'] for r in records], 'outcomes': [r['outcome'] for r in records],
        'roles': {name: asdict(value) for name, value in role_settings.items()},
        'max_analyst_calls': 10, 'max_reflection_calls': 1,
        'task_calls': 0, 'embedding_calls': 0, 'full_text': False,
        'limitations': 'Training-only interface check; no candidate performance or generalization measurement.',
        'budget_before': ledger.snapshot(), 'dry_run': args.dry_run})
    print(f'Artifacts: {directory}', flush=True)
    if args.dry_run:
        print('Validated two failures and one success; no API calls.', flush=True)
        return 0
    roles = {name: create_optimizer_role(config, settings, role=name, arm=arm, ledger=ledger)
             for name, settings in role_settings.items()}
    tracked = {name: RecordedRole(lm, directory, name) for name, lm in roles.items()}
    # Same analysis protocol as production; a small training-only observation pool.
    config = replace(config, prompt_optimization=replace(config.prompt_optimization,
                     failure_analysis_max_calls=10))
    evaluator = PairwiseEvaluator(config, directory)
    evaluator.records = records
    summary = {'status': 'started', 'compatibility_passed': False}
    try:
        reflection = ComparisonReflection(tracked['reflection'], evaluator, analyst=tracked['analyst'])
        reflection.reflect({'current_candidate': prompt},
                           {'current_candidate': [r['feedback'] for r in records]}, ['current_candidate'])
        proposal = read_json(directory / 'proposals/001.json')
        analysis = read_json(directory / 'analysis/001.json')['result']
        summary.update(status='completed', analyst_status=analysis.get('status'),
                       analyst_investigation_complete=analysis.get('investigation_complete'),
                       reflection_error=proposal['error'],
                       proposal_eligible=proposal['accepted_for_evaluation'],
                       prompt_changed=proposal['candidate_sha256'] != sha256_text(prompt))
        summary['compatibility_passed'] = (analysis.get('status') == 'complete'
            and analysis.get('investigation_complete') is True and proposal['error'] is None)
    except (Exception, BudgetStop) as exc:
        summary.update(status='stopped', error_type=type(exc).__name__, error=str(exc))
    finally:
        summary['roles'] = {name: {'calls': lm.calls, 'usage': lm.call_usage,
            'accounted_cost_usd': lm.total_cost, 'provenance': lm.provenance} for name, lm in tracked.items()}
        summary['budget_after'] = ledger.snapshot()
        write_json(directory / 'summary.json', summary)
        write_json(EXPERIMENT / 'budget_status.json', summary['budget_after'])
    print(f'Status: {summary["status"]}; compatibility passed: {summary["compatibility_passed"]}', flush=True)
    print(f'Accounted experiment budget: ${summary["budget_after"]["accounted_usd"]:.4f} / $10', flush=True)
    return 0 if summary['compatibility_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
