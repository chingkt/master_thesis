"""Fork a trusted local GEPA checkpoint, preserving interrupted work for cost/audit."""
from __future__ import annotations
import json
from pathlib import Path
import shutil
from .io import read_json, read_jsonl, write_json, write_jsonl


def fork_checkpoint(source: Path, target: Path) -> dict:
    from gepa.core.state import GEPAState
    checkpoint=source/'gepa/gepa_state.bin'
    if not checkpoint.is_file():raise ValueError('No saved GEPA checkpoint to resume')
    if target.exists():raise FileExistsError(target)
    state=GEPAState.load(str(source/'gepa'))
    cutoff=checkpoint.stat().st_mtime_ns
    # Checkpoint and logs must not change while this copy is being made.
    signature=(checkpoint.stat().st_size,cutoff)
    shutil.copytree(source,target)
    if signature!=(checkpoint.stat().st_size,checkpoint.stat().st_mtime_ns):
        raise RuntimeError('Checkpoint changed during copy; stop the source process before resuming')
    kept=[];interrupted=[]
    for row in read_jsonl(target/'metric_evaluations.jsonl'):
        trace=target/row['trace_path']
        (kept if trace.stat().st_mtime_ns<=cutoff else interrupted).append(row)
    write_jsonl(target/'metric_evaluations.jsonl',kept)
    previous_interrupted = list(read_jsonl(target/'interrupted_evaluations.jsonl')) if (target/'interrupted_evaluations.jsonl').exists() else []
    write_jsonl(target/'interrupted_evaluations.jsonl',previous_interrupted+interrupted)
    # Disk fitness results written after the checkpoint can contain outage failures.
    removed=0
    for cache in (target/'gepa/fitness_cache').glob('*'):
        if cache.is_file() and cache.stat().st_mtime_ns>cutoff:
            cache.unlink();removed+=1
    # Keep proposal/analyst artifacts (and their actual spending); continue numbering.
    decisions=target/'proposal_decisions.jsonl'
    if decisions.exists():
        rows=list(read_jsonl(decisions));committed=[r for r in rows if r['iteration']<=state.i+1]
        write_jsonl(decisions,committed)
        write_jsonl(target/'interrupted_proposal_decisions.jsonl',[r for r in rows if r['iteration']>state.i+1])
    info={'source_run':str(source.resolve()),'checkpoint_iteration':state.i,'checkpoint_metric_calls':state.total_num_evals,
          'retained_evaluations':len(kept),'interrupted_evaluations':len(interrupted),
          'removed_post_checkpoint_cache_entries':removed,
          'interpretation':'Continue saved GEPA state; interrupted evaluations are excluded from learning and retained for spending/audit. Source is untouched.'}
    write_json(target/'resume_origin.json',info)
    return info


def restore_strategy(strategy, acceptance, run_dir: Path):
    proposals=[]
    for path in sorted((run_dir/'proposals').glob('*.json')):
        r=read_json(path);proposals.append(r)
        name='manager' if r['component']=='manager' else r['component']
        # Legacy single-manager GEPA uses current_candidate rather than manager.
        parent=r.get('candidate_prompts',{})
        if parent and name in parent:
            strategy.seen_replacements.add((name,json.dumps({k:v for k,v in parent.items() if k!=name},ensure_ascii=False,sort_keys=True,separators=(',',':')),' '.join(parent[name].split())))
    strategy.proposal_count=max((r['proposal_number'] for r in proposals),default=0)
    path=run_dir/'proposal_decisions.jsonl'
    if path.exists():
        for r in read_jsonl(path):
            acceptance.successes.update(x['example_id'] for x in r['paired_scores'] if x['parent']==1)
            replay=r.get('replay') or {}
            acceptance.successes.update(i for i,s in zip(replay.get('example_ids',[]),replay.get('parent_scores',[])) if s==1)
            if r['accepted']:
                acceptance.fixes.update(r['fixed_ids']);acceptance.fixes.update(replay.get('fixed_ids',[]))
                acceptance.successes.update(x['example_id'] for x in r['paired_scores'] if x['candidate']==1)
                acceptance.successes.update(i for i,s in zip(replay.get('example_ids',[]),replay.get('candidate_scores',[])) if s==1)


def restore_lm_usage(lm, receipts):
    for entry in receipts:
        usage=entry.get('usage') or {}
        lm.total_tokens_in+=usage.get('prompt_tokens',0) or 0
        lm.total_tokens_out+=usage.get('completion_tokens',0) or 0
        lm.total_reasoning_tokens+=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens',0) or 0
        cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens')
        if cached is not None:lm.total_cached_input_tokens+=cached;lm.cached_usage_calls+=1
        lm.call_usage.append(entry)
