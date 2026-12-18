"""Frozen full-cohort Sol-reflector experiment with its own authorized $10 ledger."""
from dataclasses import asdict
from pathlib import Path

from .io import canonical_json, read_json, sha256_file, sha256_text, write_json
from .optimizer_budget import BudgetLedger, BudgetStop, model_cost
from .optimizer_roles import RoleSettings
from .pairwise_dataset import load_pairwise_dataset

ARM = 'reflector_only'


def experiment_plan(config, *, dataset: Path, seed: Path, baseline: Path):
    if (config.agent.provider != 'openai_compatible' or config.agent.comparison_mode != 'pairwise'
            or not config.agent.comparison_enabled or config.evidence.full_text_enabled
            or config.prompt_optimization.failure_analysis_enabled):
        raise ValueError('Gemma binary task, analyst off and full text off required')
    cfg = config.prompt_optimization
    if cfg.reflection_model != 'openai/gpt-6-sol' or cfg.reflection_reasoning_effort != 'high':
        raise ValueError('This experiment requires GPT-6 Sol reflector at high reasoning')
    manifest, splits = load_pairwise_dataset(dataset)
    if (len(splits['train']), len(splits['validation']), cfg.reflection_minibatch_size,
            cfg.max_candidate_proposals, cfg.regression_replay_size) != (800, 200, 5, 160, 32):
        raise ValueError('Preserve the full-cohort 800/200, minibatch 5, 160 iterations, replay 32 design')
    if not cfg.require_full_train_coverage or cfg.comparison_reflection_feedback != 'complete':
        raise ValueError('Full training coverage and deduplicated complete feedback required')
    old = read_json(baseline/'provenance_manifest.json')
    result = read_json(baseline/'optimization_summary.json')
    if result['status'] != 'completed' or old['task_model'] != config.agent.model:
        raise ValueError('Expected completed Gemma baseline with the identical task model')
    if old['dataset_files'] != manifest['files'] or old['seed_prompt_sha256'] != sha256_file(seed):
        raise ValueError('Dataset or seed differs from Gemma baseline')
    if old['analysis_enabled'] or old['comparison_reflection_feedback_format'] != 'comparison-feedback-deduplicated-v2':
        raise ValueError('Baseline must use analyst-off deduplicated feedback v2')
    for key, actual in [('budget',cfg.max_metric_calls),('iterations',cfg.max_candidate_proposals),
                        ('minibatch',cfg.reflection_minibatch_size),('replay_size',cfg.regression_replay_size)]:
        if old[key] != actual:
            raise ValueError(f'Optimization setting differs from baseline: {key}')
    # Prove all task/optimizer config fields are unchanged except reflector model.
    from .config import load_config
    gemma = load_config(config.config_path.parent/'matcher.alessandro-binary-broad.toml')
    raw = {**config.raw, 'prompt_optimization': {**config.raw['prompt_optimization'],
                                               'reflection_model': gemma.raw['prompt_optimization']['reflection_model']}}
    if raw != gemma.raw or gemma.config_hash != old['config_hash']:
        raise ValueError('Only the reflector model may change from the completed baseline configuration')
    usage = read_json(baseline/'comparison_checkpoint.json')['model_usage']['reflection']
    # Price each request independently: summing tokens first would incorrectly
    # trigger the long-context rate for the entire experiment.
    estimate = sum(model_cost('gpt-6-sol', u['usage']['prompt_tokens'], u['usage']['completion_tokens'])
                   for u in usage['call_usage'] if u.get('usage'))/1e9
    role = RoleSettings('openai','gpt-6-sol',reasoning_effort='high',max_output_tokens=cfg.reflection_max_output_tokens)
    return {'schema_version':'broad-sol-reflector-v1','config_path':str(config.config_path),
            'config_sha256':sha256_file(config.config_path),'config_hash':config.config_hash,
            'dataset':str(dataset.resolve()), 'dataset_manifest_sha256':sha256_file(dataset/'manifest.json'),
            'dataset_files':manifest['files'],'seed_prompt':str(seed.resolve()),'seed_prompt_sha256':sha256_file(seed),
            'task_model':config.agent.model,'task_base_url':config.agent.base_url,
            'baseline_run':str(baseline.resolve()),'baseline_summary_sha256':sha256_file(baseline/'optimization_summary.json'),
            'role':asdict(role),'analyst':None,
            'optimization':{'train':800,'validation':200,'iterations':160,'minibatch':5,'replay':32,'metric_budget':cfg.max_metric_calls},
            'budget':{'total_usd':10,'alert_usd':8,'arm_caps':{ARM:10},
                      'authorization':'User approved a new, separate $10 cap for this experiment on 2026-11-03.'},
            'cost_proxy':{'input_tokens':usage['total_tokens_in'],'output_tokens':usage['total_tokens_out'],
                          'estimated_usd':estimate,'source':'Gemma baseline reflector usage; not an OpenAI token forecast.',
                          'note':'Reasoning is included in output. No cache savings assumed. The cap can stop before full coverage.'},
            'pricing':{'source':'https://developers.openai.com/api/docs/models/gpt-6-sol','checked':'2026-11-03',
                       'input_usd_per_million':2,'output_usd_per_million':10,'cache_write_usd_per_million':2.5}}


def open_experiment_ledger(experiment: Path, plan):
    path = experiment/'spending.sqlite3'
    if not path.is_file():
        raise BudgetStop('Experiment ledger missing; refuse to recreate/reset the allowance')
    budget=plan['budget']
    return BudgetLedger(path,experiment_id=sha256_text(canonical_json(plan)),total_usd=budget['total_usd'],
                        arm_caps=budget['arm_caps'],alert_usd=budget['alert_usd'])


def prepare_experiment(config, *, experiment: Path, dataset: Path, seed: Path, baseline: Path, initialize=False):
    plan=experiment_plan(config,dataset=dataset,seed=seed,baseline=baseline)
    path=experiment/'experiment.json'
    if path.exists():
        if read_json(path) != plan:
            raise ValueError('Frozen paid experiment changed; preserve its config, dataset and ledger')
    elif initialize:
        experiment.mkdir(parents=True,exist_ok=False)
        write_json(path,plan)
        budget=plan['budget']
        BudgetLedger(experiment/'spending.sqlite3',experiment_id=sha256_text(canonical_json(plan)),
                     total_usd=budget['total_usd'],arm_caps=budget['arm_caps'],alert_usd=budget['alert_usd'])
    else:
        raise ValueError('Prepare this authorized experiment with --prepare-only first')
    return plan,open_experiment_ledger(experiment,plan)
