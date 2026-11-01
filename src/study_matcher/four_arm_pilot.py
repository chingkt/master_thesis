"""Freeze a shared comparison pilot and independent role specifications locally."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import shutil

from .io import read_json, write_json, write_jsonl, sha256_file, sha256_text, canonical_json
from .pairwise_dataset import load_pairwise_dataset
from .optimizer_budget import BudgetLedger, BudgetStop
from .optimizer_roles import RoleSettings, create_optimizer_role

SELECTION_SEED = 'binary-four-arm-training-200-v1'


def stratum(row):
    return f"{'positive' if row['expected_same_study'] else 'negative'}:{row['provenance']['historical_call_outcome']}"


def select_training(rows, *, per_class=100):
    """Proportional largest-remainder allocation within each binary class."""
    selected = []
    for positive in (True, False):
        groups = {}
        for row in rows:
            if row['expected_same_study'] is positive:
                groups.setdefault(stratum(row), []).append(row)
        total = sum(map(len, groups.values()))
        if total < per_class:
            raise ValueError('Insufficient training cases for balanced pilot')
        quotas = {k: len(v) * per_class // total for k, v in groups.items()}
        remainder = per_class - sum(quotas.values())
        priority = sorted(groups, key=lambda k: (-(len(groups[k]) * per_class % total), k))
        for k in priority[:remainder]:
            quotas[k] += 1
        for k in sorted(groups):
            ordered = sorted(groups[k], key=lambda r: sha256_text(SELECTION_SEED + ':' + r['example_id']))
            selected.extend(ordered[:quotas[k]])
    return sorted(selected, key=lambda r: sha256_text(SELECTION_SEED + ':order:' + r['example_id']))


def prepare_pilot(config, *, source: Path, output: Path, seed_prompt: Path, experiment: Path):
    source, output, seed_prompt, experiment = map(Path, (source, output, seed_prompt, experiment))
    if output.exists() or experiment.exists():
        raise FileExistsError('Preserve frozen pilot artifacts; use --check-only to validate them')
    _, splits = load_pairwise_dataset(source)
    if len(splits['train']) != 800 or len(splits['validation']) != 200:
        raise ValueError('Expected frozen 800/200 source cohort')
    chosen = select_training(splits['train'])
    if len(chosen) != 200:
        raise ValueError('Wrong pilot training size')
    if config.agent.comparison_mode != 'pairwise' or config.agent.provider != 'openai_compatible':
        raise ValueError('Pilot task must use the configured binary Gemma setup')
    output.mkdir(parents=True)
    write_jsonl(output / 'train.jsonl', chosen)
    shutil.copyfile(source / 'validation.jsonl', output / 'validation.jsonl')
    shutil.copyfile(seed_prompt, output / 'seed_prompt.txt')
    write_json(output / 'selection.json', {
        'seed': SELECTION_SEED, 'policy': 'largest-remainder proportions within positive/negative classes; stable hash order; historical outcomes only',
        'selected_training_ids': [r['example_id'] for r in chosen],
        'unselected_training_ids': sorted({r['example_id'] for r in splits['train']} - {r['example_id'] for r in chosen}),
        'source_training_strata': dict(Counter(map(stratum, splits['train']))),
        'pilot_training_strata': dict(Counter(map(stratum, chosen))),
        'validation_policy': 'Exact source file copied; no selection or new mining based on validation scores',
    })
    manifest = {
        'schema_version': 'binary-study-pairs-v1', 'reconstruction_recipe': 'four-arm-shared-pilot-v1',
        'source_dataset': str(source.resolve()),
        'source_files': {name: sha256_file(source / name) for name in ('manifest.json', 'train.jsonl', 'validation.jsonl')},
        'excluded_study_ids': [], 'new_embedding_calls': 0,
        'splits': {split: {'studies': len(rows), 'positive': sum(r['expected_same_study'] for r in rows),
                           'negative': sum(not r['expected_same_study'] for r in rows),
                           'historical_call_outcomes': dict(Counter(r['provenance']['historical_call_outcome'] for r in rows))}
                   for split, rows in [('train', chosen), ('validation', splits['validation'])]},
        'files': {name: sha256_file(output / name) for name in ('train.jsonl', 'validation.jsonl', 'selection.json', 'seed_prompt.txt')},
        'limitations': ['Previously inspected development cohort, not independent test data.',
                       'Source-query studies disjoint across splits; contextual candidate evidence may overlap.',
                       'Reference labels and known source ambiguities unchanged.']}
    write_json(output / 'manifest.json', manifest)
    gemma = asdict(RoleSettings('gemma', config.agent.model, api_key_env=config.agent.api_key_env))
    paid = asdict(RoleSettings('openai', 'gpt-6.1-sol'))
    roles = {'A': (gemma, gemma), 'B': (paid, gemma), 'C': (gemma, paid), 'D': (paid, paid)}
    specification = {
        'schema_version': 'gepa-four-arm-pilot-v1', 'name': 'binary-comparison-four-arm-v1',
        'stage': 'prepared_offline; calibration and live optimization not started',
        'dataset': str(output.resolve()), 'dataset_manifest_sha256': sha256_file(output / 'manifest.json'),
        'seed_prompt_sha256': sha256_file(output / 'seed_prompt.txt'), 'task_config': str(config.config_path.resolve()),
        'task_config_hash': config.config_hash, 'task_model': config.agent.model,
        'task_policy': 'Gemma fixed; no embeddings, retrieval or main agent in component experiment',
        'optimization': {'iterations': 10, 'metric_budget': 4000, 'minibatch': 32, 'replay_size': 32,
                         'analysis_enabled': True, 'engine_seed': 20261012},
        'effort_policy': 'Provisional high for all roles; any calibration-driven change requires a new frozen specification before comparing arms.',
        'arms': {a: {'analyst': first, 'reflection': second} for a, (first, second) in roles.items()},
        'budget': {'total_usd': 10, 'alert_usd': 8, 'arm_caps': {'A': 0, 'B': 2.5, 'C': 2.5, 'D': 5},
                   'ledger': str((experiment / 'spending.sqlite3').resolve()),
                   'calibration': 'All paid pilot/calibration calls must share this ledger; charge them to the relevant arm. No extra budget.'},
        'paid_policy': {'model': 'gpt-6.1-sol', 'processing': 'standard/default', 'mode': 'standard',
                        'input_usd_per_million': 2, 'output_usd_per_million': 10,
                        'cache_write_usd_per_million': 2.5, 'context_uplift_input_threshold': 272000,
                        'source': 'https://developers.openai.com/api/docs/models/gpt-6.1-sol', 'verified_on': '2026-10-21'},
    }
    experiment.mkdir(parents=True)
    write_json(experiment / 'experiment.json', specification)
    # External receipt detects accidental edits; no credentials or model evidence in ledger.
    write_json(experiment / 'freeze.json', {'experiment_sha256': sha256_file(experiment / 'experiment.json')})
    validate_pilot(experiment)
    ledger = open_ledger(experiment, initialize=True)
    write_json(experiment / 'budget_status.json', ledger.snapshot())
    return specification


def validate_pilot(experiment: Path):
    path = Path(experiment) / 'experiment.json'
    if sha256_file(path) != read_json(path.with_name('freeze.json'))['experiment_sha256']:
        raise ValueError('Frozen experiment specification changed')
    spec = read_json(path)
    output = Path(spec['dataset'])
    if sha256_file(output / 'manifest.json') != spec['dataset_manifest_sha256']:
        raise ValueError('Frozen pilot manifest changed')
    manifest, splits = load_pairwise_dataset(output)
    source = Path(manifest['source_dataset'])
    for name, digest in manifest['source_files'].items():
        if sha256_file(source / name) != digest:
            raise ValueError('Source development cohort changed')
    if sha256_file(output / 'seed_prompt.txt') != spec['seed_prompt_sha256']:
        raise ValueError('Frozen seed changed')
    _, originals = load_pairwise_dataset(source)
    if splits['train'] != select_training(originals['train']) or splits['validation'] != originals['validation']:
        raise ValueError('Pilot differs from frozen proportional selection or validation')
    if (output / 'validation.jsonl').read_bytes() != (source / 'validation.jsonl').read_bytes():
        raise ValueError('Validation file is not byte-identical')
    for arm in spec['arms'].values():
        for settings in arm.values():
            RoleSettings(**settings)
    return spec


def open_ledger(experiment: Path, *, initialize=False):
    spec = validate_pilot(experiment)
    settings = spec['budget']
    if not initialize and not Path(settings['ledger']).is_file():
        raise BudgetStop('Frozen experiment ledger is missing; refuse to silently create a fresh spending allowance')
    return BudgetLedger(Path(settings['ledger']), experiment_id=sha256_text(canonical_json(spec)),
                        total_usd=settings['total_usd'], arm_caps=settings['arm_caps'], alert_usd=settings['alert_usd'])


def tighten_pilot_budget(experiment: Path):
    """Lower the existing experiment to $10 without granting a fresh allowance."""
    experiment = Path(experiment)
    spec = validate_pilot(experiment)
    old_id = sha256_text(canonical_json(spec))
    before = spec['budget'].copy()
    spec['budget'] = {**before, 'total_usd': 10, 'alert_usd': 8,
                      'arm_caps': {'A': 0, 'B': 2.5, 'C': 2.5, 'D': 5}}
    if before == spec['budget']:
        return open_ledger(experiment).snapshot()
    receipt = experiment / 'budget_before_10usd.json'
    if receipt.exists():
        raise ValueError('Prior migration receipt exists; reconcile rather than reset')
    write_json(receipt, {'experiment': validate_pilot(experiment),
                         'freeze': read_json(experiment / 'freeze.json')})
    ledger = BudgetLedger.tighten_existing(Path(before['ledger']), expected_experiment_id=old_id,
        experiment_id=sha256_text(canonical_json(spec)), total_usd=10,
        arm_caps=spec['budget']['arm_caps'], alert_usd=8)
    write_json(experiment / 'experiment.json', spec)
    write_json(experiment / 'freeze.json', {'experiment_sha256': sha256_file(experiment / 'experiment.json')})
    status = ledger.snapshot()
    write_json(experiment / 'budget_status.json', status)
    return status


def create_arm_roles(config, experiment: Path, arm: str, *, clients=None):
    """Dependency injection for calibration/optimization; this function does not call models."""
    spec = validate_pilot(experiment)
    if config.config_hash != spec['task_config_hash'] or config.agent.model != spec['task_model']:
        raise ValueError('Task configuration differs from frozen experiment')
    if arm not in spec['arms']:
        raise ValueError('Unknown arm')
    ledger = open_ledger(experiment)
    return {role: create_optimizer_role(config, RoleSettings(**settings), role=role, arm=arm,
                                       ledger=ledger, client=(clients or {}).get(role))
            for role, settings in spec['arms'][arm].items()}


def run_prepared_arm(config, experiment: Path, arm: str, *, run_id: str):
    """Explicit future launch boundary; preparation/check commands never call this."""
    from .comparison_optimization import optimize_comparison
    spec = validate_pilot(experiment)
    roles = create_arm_roles(config, experiment, arm)
    settings = spec['optimization']
    try:
        return optimize_comparison(config, dataset=Path(spec['dataset']), run_id=run_id,
            seed_prompt=Path(spec['dataset']) / 'seed_prompt.txt', budget=settings['metric_budget'],
            minibatch=settings['minibatch'], iterations=settings['iterations'], replay_size=settings['replay_size'],
            analyze=settings['analysis_enabled'], reflection_lm=roles['reflection'], analyst_lm=roles['analyst'])
    finally:
        write_json(Path(experiment) / 'budget_status.json', open_ledger(experiment).snapshot())
