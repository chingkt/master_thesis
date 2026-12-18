"""Frozen main-agent Luna-reflector plan with a separate, persistent $5 ledger."""
from dataclasses import asdict
from pathlib import Path

from .io import canonical_json, read_json, sha256_file, sha256_text, write_json
from .main_fulltext import validate_index_readiness, validate_smoke_readiness
from .optimizer_budget import BudgetLedger, BudgetStop, model_cost
from .optimizer_roles import RoleSettings

ARM = 'main_reflector'


def experiment_plan(config, *, baseline, main, comparison):
    s = config.prompt_optimization
    if (config.agent.provider != 'openai_compatible' or 'gemma' not in config.agent.model.lower()
            or config.agent.comparison_mode != 'pairwise' or not config.agent.comparison_enabled
            or not config.evidence.full_text_enabled or s.failure_analysis_enabled):
        raise ValueError('Preserve Gemma matcher, pairwise C6, full text on and analyst off')
    if (s.train_studies, s.validation_studies, s.reflection_minibatch_size,
            s.max_candidate_proposals, s.regression_replay_size, s.require_full_train_coverage,
            s.reflection_reasoning_effort, s.reflection_max_output_tokens) != (800, 200, 5, 160, 32, True, 'high', 16384):
        raise ValueError('Preserve 800/200, minibatch 5, iterations 160, replay 32 and high reasoning')
    validate_index_readiness(config)
    validate_smoke_readiness(config)
    old = read_json(baseline / 'provenance_manifest.json')
    result = read_json(baseline / 'optimization_summary.json')
    if result['status'] != 'completed' or old['config_hash'] != config.config_hash:
        raise ValueError('Expected completed guarded Gemma baseline with identical configuration')
    if old['manager_seed_prompt_sha256'] != sha256_file(main) or old['comparison_prompt_sha256'] != sha256_file(comparison):
        raise ValueError('Original seed or fixed comparison C6 changed')
    for name, digest in old['optimizer_source_sha256'].items():
        if name != 'prompt_optimization.py' and sha256_file(Path(__file__).with_name(name)) != digest:
            raise ValueError(f'Task/feedback implementation changed from baseline: {name}')
    role = RoleSettings('openai', 'gpt-6-luna', reasoning_effort='high', max_output_tokens=16384)
    usage = result['estimated_cost']['reflection_model']
    calls = read_json(baseline / 'main_checkpoint.json')['model_usage']['reflection']['call_usage']
    estimate = sum(model_cost(role.model, u['usage']['prompt_tokens'], u['usage']['completion_tokens'])
                   for u in calls if u.get('usage')) / 1e9
    return {'schema_version': 'main-agent-luna-reflector-v1', 'config_hash': config.config_hash,
        'baseline_run': str(baseline.resolve()), 'baseline_summary_sha256': sha256_file(baseline / 'optimization_summary.json'),
        'dataset': str(config.optimization_dataset_dir),
        'dataset_manifest_sha256': sha256_file(config.optimization_dataset_dir / 'manifest.json'),
        'index_readiness_sha256': sha256_file(config.optimization_dataset_dir / 'index_readiness.json'),
        'main_seed': str(main.resolve()), 'main_seed_sha256': sha256_file(main),
        'comparison': str(comparison.resolve()), 'comparison_sha256': sha256_file(comparison),
        'role': asdict(role), 'analyst': None,
        'task_model': old['task_model'], 'full_text_enabled': True,
        'optimization': {'train': 800, 'validation': 200, 'minibatch': 5, 'iterations': 160, 'replay': 32,
                         'metric_budget': s.max_metric_calls},
        'budget': {'total_usd': 5, 'alert_usd': 4, 'arm_caps': {ARM: 5}},
        'cost_proxy': {'input_tokens': usage['input_tokens'], 'output_tokens': usage['output_tokens'],
                       'usd': estimate, 'interpretation': 'Gemma-token repricing; not a forecast or completion guarantee.'},
        'pricing': {'model': 'gpt-6-luna', 'input_usd_per_million': .10, 'output_usd_per_million': .50,
                    'cache_write_usd_per_million': .125, 'checked': '2026-11-05',
                    'source': 'https://developers.openai.com/api/docs/models/gpt-6-luna'},
        'source_sha256': {name: sha256_file(Path(__file__).with_name(name)) for name in
            ['main_paid_reflection.py', 'prompt_optimization.py', 'optimization_feedback.py', 'optimization_strategy.py',
             'optimizer_roles.py', 'optimizer_budget.py', 'main_resume.py']}}


def prepare_experiment(config, *, experiment, baseline, main, comparison, initialize=False):
    plan = experiment_plan(config, baseline=baseline, main=main, comparison=comparison)
    path = experiment / 'experiment.json'
    if path.exists():
        if read_json(path) != plan:
            raise ValueError('Frozen paid experiment changed; do not reset its plan or allowance')
    elif initialize:
        experiment.mkdir(parents=True, exist_ok=False)
        write_json(path, plan)
        b = plan['budget']
        BudgetLedger(experiment / 'spending.sqlite3', experiment_id=sha256_text(canonical_json(plan)),
                     total_usd=b['total_usd'], arm_caps=b['arm_caps'], alert_usd=b['alert_usd'])
    else:
        raise ValueError('Prepare this paid experiment first with --prepare-only')
    if not (experiment / 'spending.sqlite3').is_file():
        raise BudgetStop('Ledger missing; refuse to recreate or reset the allowance')
    b = plan['budget']
    ledger = BudgetLedger(experiment / 'spending.sqlite3', experiment_id=sha256_text(canonical_json(plan)),
                          total_usd=b['total_usd'], arm_caps=b['arm_caps'], alert_usd=b['alert_usd'])
    return plan, ledger
