"""Iteration-boundary main-agent checkpoints, including sampler and custom GEPA state."""
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import fcntl
import random

from .io import read_json, sha256_file, write_json

MAIN_CHECKPOINT_FORMAT = 'main-agent-resume-v1'


@contextmanager
def main_run_lock(config, run_id):
    if not run_id or Path(run_id).name != run_id or run_id in {'.','..'}:
        raise ValueError('Use a plain run ID')
    path = config.paths.work_dir / 'prompt_optimization/locks' / (run_id + '.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        try: fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise ValueError('Main-agent run already active') from None
        try: yield
        finally: fcntl.flock(handle, fcntl.LOCK_UN)


def main_sampling(minibatch, seed):
    from gepa.strategies.batch_sampler import EpochShuffledBatchSampler
    from gepa.strategies.candidate_selector import ParetoCandidateSelector
    rng = random.Random(seed)
    return rng, EpochShuffledBatchSampler(minibatch, rng=rng), ParetoCandidateSelector(rng=rng)


class MainCheckpoint:
    def __init__(self, directory, evaluator, reflection, acceptance, sampler, rng, models):
        self.directory, self.evaluator, self.reflection = directory, evaluator, reflection
        self.acceptance, self.sampler, self.rng, self.models = acceptance, sampler, rng, models
        self.iterations = 0

    def save(self, state):
        self.iterations = state.i + 1
        names = ['gepa/gepa_state.bin','metric_evaluations.jsonl','proposal_hypotheses.jsonl','proposal_decisions.jsonl']
        usage_fields = ['total_tokens_in','total_tokens_out','total_reasoning_tokens','total_cached_input_tokens',
                        'cached_usage_calls','reasoning_usage_calls','total_cost','call_usage']
        write_json(self.directory / 'main_checkpoint.json', {
            'format':MAIN_CHECKPOINT_FORMAT, 'iterations':self.iterations,
            'files':{name:sha256_file(self.directory / name) if (self.directory / name).is_file() else None for name in names},
            'proposal_count':self.reflection.proposal_count, 'seen_replacements':sorted(self.reflection.seen_replacements),
            'replay_fixes':sorted(self.acceptance.fixes), 'replay_successes':sorted(self.acceptance.successes),
            'rng':self.rng.getstate(),
            'sampler':{key:getattr(self.sampler,key) for key in ['shuffled_ids','epoch','id_freqs','last_trainset_size','_current_iteration','_calls_in_iteration']},
            'model_usage':{name:{key:getattr(lm,key) for key in usage_fields if hasattr(lm,key)} for name,lm in self.models.items() if lm is not None}})

    def on_state_saved(self, event):
        from gepa.core.state import GEPAState
        self.save(GEPAState.load(str(self.directory / 'gepa')))

    def on_optimization_end(self, event):
        self.save(event['final_state'])

    def restore(self):
        data = read_json(self.directory / 'main_checkpoint.json')
        if data['format'] != MAIN_CHECKPOINT_FORMAT: raise ValueError('Unsupported main-agent checkpoint format')
        for name,digest in data['files'].items():
            actual = sha256_file(self.directory / name) if (self.directory / name).is_file() else None
            if actual != digest:
                raise ValueError(f'Incoherent main-agent checkpoint: {name}; preserve interrupted work rather than silently resuming it')
        self.iterations = data['iterations']
        self.reflection.proposal_count = data['proposal_count']
        self.reflection.seen_replacements = {tuple(row) for row in data['seen_replacements']}
        self.acceptance.fixes = set(data['replay_fixes'])
        self.acceptance.successes = set(data['replay_successes'])
        def tuples(value): return tuple(tuples(v) for v in value) if isinstance(value,list) else value
        self.rng.setstate(tuples(data['rng']))
        for key,value in data['sampler'].items(): setattr(self.sampler,key,Counter(value) if key == 'id_freqs' else value)
        for name,fields in data['model_usage'].items():
            if self.models.get(name) is not None:
                for key,value in fields.items():setattr(self.models[name],key,value)
