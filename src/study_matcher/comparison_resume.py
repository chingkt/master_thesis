"""Coherent, iteration-boundary pause/resume for local comparison GEPA runs."""
from collections import Counter
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import fcntl
import random
import signal
import json
from copy import deepcopy

from .io import read_json, read_jsonl, sha256_file, sha256_text, write_json, write_jsonl


def locked_run(function):
    @wraps(function)
    def call(config, *args, **kwargs):
        run_id = kwargs['run_id']
        if not run_id or Path(run_id).name != run_id or run_id in {'.', '..'}:
            raise ValueError('Use a plain run ID')
        path = config.paths.work_dir / 'comparison_optimization' / 'locks' / f'{run_id}.lock'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError('This run is already active in another process') from None
            return function(config, *args, **kwargs)
    return call


class PauseControl:
    def __init__(self, directory):
        self.directory = directory
        self.requested = False

    def __call__(self, state=None):
        return self.requested or any((self.directory / p).exists() for p in ('PAUSE', 'gepa/gepa.stop'))

    @contextmanager
    def signals(self):
        handlers = {}
        def request(signum, frame):
            self.requested = True
            print('Pause requested. Finishing the current GEPA iteration and saving; keep internet connected until "Paused safely".', flush=True)
        try:
            for sig in (signal.SIGINT, signal.SIGTERM):
                handlers[sig] = signal.signal(sig, request)
            yield
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


def _tuple(value):
    return tuple(_tuple(v) for v in value) if isinstance(value, list) else value


class ComparisonCheckpoint:
    """Save custom state alongside each native GEPA checkpoint, checking hashes."""
    def __init__(self, directory, evaluator, reflection, replay, sampler, rng, models):
        self.directory, self.evaluator = directory, evaluator
        self.reflection, self.replay, self.sampler, self.rng = reflection, replay, sampler, rng
        self.models = models
        self.iterations = 0

    def save(self, state):
        self.iterations = state.i + 1
        usage_fields = ('total_tokens_in', 'total_tokens_out', 'total_reasoning_tokens',
                        'total_cached_input_tokens', 'cached_usage_calls', 'reasoning_usage_calls',
                        'total_cost', 'call_usage')
        data = {'schema_version': 'comparison-resume-v1', 'iterations': self.iterations,
                'gepa_sha256': sha256_file(self.directory / 'gepa/gepa_state.bin'),
                'evaluations_sha256': sha256_file(self.directory / 'metric_evaluations.jsonl'),
                'evaluation_count': len(self.evaluator.records),
                'proposal_number': self.reflection.number, 'seen_prompts': sorted(self.reflection.seen),
                'replay_fixes': sorted(self.replay.fixes), 'replay_successes': sorted(self.replay.successes),
                'rng': self.rng.getstate(),
                'sampler': {key: getattr(self.sampler, key) for key in (
                    'shuffled_ids', 'epoch', 'id_freqs', 'last_trainset_size', '_current_iteration', '_calls_in_iteration')},
                'model_usage': {name: {key: getattr(lm, key) for key in usage_fields if hasattr(lm, key)}
                                for name, lm in self.models.items() if lm is not None}}
        target = self.directory / 'comparison_checkpoint.json'
        temporary = target.with_suffix('.tmp')
        write_json(temporary, data)
        temporary.replace(target)

    def on_state_saved(self, event):
        from gepa.core.state import GEPAState
        self.save(GEPAState.load(str(self.directory / 'gepa')))

    def on_optimization_end(self, event):
        self.save(event['final_state'])

    def restore(self):
        data = read_json(self.directory / 'comparison_checkpoint.json')
        if data['schema_version'] != 'comparison-resume-v1':
            raise ValueError('Unsupported resume checkpoint')
        for name, key in [('gepa/gepa_state.bin', 'gepa_sha256'), ('metric_evaluations.jsonl', 'evaluations_sha256')]:
            if sha256_file(self.directory / name) != data[key]:
                raise ValueError(f'Checkpoint mismatch: {name}; resume requires a coherent graceful-pause checkpoint')
        if len(self.evaluator.records) != data['evaluation_count']:
            raise ValueError('Saved evaluator record count differs from checkpoint')
        self.iterations = data['iterations']
        self.reflection.number = data['proposal_number']
        self.reflection.seen = set(data['seen_prompts'])
        self.replay.fixes = set(data['replay_fixes'])
        self.replay.successes = set(data['replay_successes'])
        self.rng.setstate(_tuple(data['rng']))
        for key, value in data['sampler'].items():
            setattr(self.sampler, key, Counter(value) if key == 'id_freqs' else value)
        for name, fields in data['model_usage'].items():
            lm = self.models.get(name)
            if lm is not None:
                for key, value in fields.items():
                    setattr(lm, key, value)


def resumable_sampling(minibatch):
    from gepa.strategies.batch_sampler import EpochShuffledBatchSampler
    from gepa.strategies.candidate_selector import ParetoCandidateSelector
    rng = random.Random(20261012)
    return rng, EpochShuffledBatchSampler(minibatch, rng=rng), ParetoCandidateSelector(rng=rng)


def import_seed_records(config, source, target, provenance, validation):
    """Reuse only compatible seed-validation outcomes; preserve the source run."""
    old = read_json(source / 'provenance_manifest.json')
    for key in ('dataset_manifest_sha256', 'dataset_files', 'seed_prompt_sha256', 'task_model', 'objective'):
        if old[key] != provenance[key]:
            raise ValueError(f'Seed reuse mismatch: {key}')
    # Reconstruct the old config allowing only the two optimizer-only changes
    # made after the interrupted run; all task settings must still hash exactly.
    raw = deepcopy(config.raw)
    raw['prompt_optimization']['failure_analysis_enabled'] = old['analysis_enabled']
    if 'comparison_reflection_feedback' not in old:
        raw['prompt_optimization'].pop('comparison_reflection_feedback', None)
    else:
        raw['prompt_optimization']['comparison_reflection_feedback'] = old['comparison_reflection_feedback']
    old_hash = sha256_text(json.dumps(raw, sort_keys=True, separators=(',', ':')))
    if old_hash != old['config_hash']:
        raise ValueError('Seed reuse task configuration differs')
    for name in ('agent.py', 'models.py', 'pairwise_contract.py', 'pairwise_optimization.py', 'full_text_contract.py'):
        if old['source_hashes'][name] != provenance['source_hashes'][name]:
            raise ValueError(f'Seed reuse task code differs: {name}')
    role = old.get('optimizer_roles', {}).get('reflection') or {}
    if role.get('base_url') != config.agent.base_url:
        raise ValueError('Seed reuse Gemma endpoint differs')
    by_id = {row['example_id']: row for row in validation}
    rows, seen = [], set()
    for r in read_jsonl(source / 'metric_evaluations.jsonl'):
        if r['split'] != 'validation' or r['candidate_sha256'] != provenance['seed_prompt_sha256']:
            continue
        q = by_id.get(r['example_id'])
        if q is None or q['packet_sha256'] != r['packet_sha256']:
            raise ValueError('Seed reuse query packet differs')
        if r['example_id'] in seen:
            raise ValueError('Duplicate source seed validation record')
        seen.add(r['example_id'])
        if r['outcome'] in {'execution_failure', 'invalid_prompt'}:
            continue
        rows.append({**r, 'reuse_origin': str(source.resolve())})
    write_jsonl(target / 'metric_evaluations.jsonl', rows)
    write_json(target / 'seed_reuse.json', {'source': str(source.resolve()), 'reused_validation_cases': len(rows),
                                          'source_evaluations_sha256': sha256_file(source / 'metric_evaluations.jsonl'),
                                          'scope': 'Reused seed task outcomes only; no optimizer state imported; source unchanged.'})
    print(f'Reusing {len(rows)} compatible saved seed-validation results; other cases will execute normally.', flush=True)
    return rows
