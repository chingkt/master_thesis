"""Offline counterfactual output-validation audit; never makes model calls.

Rescore only saved retry-exhausted records using the first schema-valid saved
response under the repaired transport. Preserve original records and GEPA state.
This does not rerun optimization or infer an unobserved validation winner.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from study_matcher.agent import _candidate_comparison_from_content, _comparison_object_without_schema_metadata
from study_matcher.models import StudyVerification
from study_matcher.pairwise_optimization import judge_pair, pair_prompt_errors
from study_matcher.io import read_json, read_jsonl, write_json, sha256_file


def recover(row):
    for event in row['trace_events']:
        if event['event_type'] != 'model_attempt':
            continue
        for step in event['details'].get('observable_model_steps', []):
            if step.get('message_type') != 'model_response':
                continue
            calls = step.get('tool_calls') or []
            if calls:
                if len(calls) != 1 or calls[0].get('name') != 'StudyVerification':
                    continue
                value, removed = _comparison_object_without_schema_metadata(calls[0].get('args'), StudyVerification)
                try:
                    result = StudyVerification.model_validate(value)
                except ValueError:
                    continue
            else:
                result, _ = _candidate_comparison_from_content(step.get('content'), schema=StudyVerification)
                removed = []
            if result is not None:
                return result.model_dump(mode='json'), event['details']['attempt'], removed
    return None, None, []


def audit(directory):
    summary = read_json(directory / 'optimization_summary.json')
    counts = Counter()
    recovered_outcomes = Counter()
    failures_by_prompt = Counter()
    examples = []
    utility_gain = 0
    for row in read_jsonl(directory / 'metric_evaluations.jsonl'):
        counts[row['outcome']] += 1
        if row['outcome'] != 'execution_failure':
            continue
        failures_by_prompt[row['candidate_sha256']] += 1
        output, attempt, removed = recover(row)
        entry = {'example_id': row['example_id'], 'candidate_sha256': row['candidate_sha256'],
                 'phase': row['phase'], 'split': row['split'], 'recovered': output is not None}
        if output is not None:
            packet = next(e['details']['input'] for e in row['trace_events'] if e['event_type'] == 'comparison_started')
            judgment = judge_pair({'input': packet, 'expected_same_study': row['expected_study_id'] is not None}, output)
            recovered_outcomes[judgment['outcome']] += 1
            utility_gain += judgment['score'] - row['score']
            entry.update(attempt=attempt, removed_schema_annotations=removed, output=output, judgment=judgment)
        examples.append(entry)
    rejected = []
    for path in sorted((directory / 'proposals').glob('*.json')):
        proposal = read_json(path)
        if proposal.get('error') and 'analysis/evaluation-only' in proposal['error']:
            rejected.append({'proposal': path.stem, 'previous_error': proposal['error'],
                'new_prompt_errors': pair_prompt_errors(proposal['proposed_prompt'], 100000),
                'note': 'Eligibility only; no new evaluation or promotion.'})
    repaired = {(r['candidate_sha256'], r['example_id']): r['judgment']['score']
                for r in examples if r['recovered']}
    minibatches = []
    proposals = sorted((directory / 'proposals').glob('*.json'))
    decisions = list(read_jsonl(directory / 'proposal_decisions.jsonl'))
    if len(proposals) != len(decisions):
        raise ValueError('Cannot align saved proposals and decisions')
    for path, decision in zip(proposals, decisions, strict=True):
        proposal = read_json(path)
        before = sum(decision['candidate_scores'])
        after = sum(repaired.get((proposal['candidate_sha256'], ident), score)
                    for ident, score in zip(decision['minibatch_ids'], decision['candidate_scores'], strict=True))
        if before != after:
            minibatches.append({'proposal': path.stem, 'parent_sum': sum(decision['parent_scores']),
                'original_candidate_sum': before, 'repaired_candidate_sum': after,
                'now_beats_minibatch_parent': after > sum(decision['parent_scores']),
                'original_decision': decision['reason'],
                'caution': 'Unobserved replay/validation still required; no acceptance inferred.'})
    return {'run': str(directory.resolve()), 'source_evaluations_sha256': sha256_file(directory / 'metric_evaluations.jsonl'),
            'original_outcomes': dict(counts), 'failure_records_by_prompt': dict(failures_by_prompt),
            'recovered_outcomes': dict(recovered_outcomes), 'recovered_records': sum(recovered_outcomes.values()),
            'unrecoverable_records': counts['execution_failure'] - sum(recovered_outcomes.values()),
            'saved_record_utility_sum_increase': utility_gain,
            'selected_prompt_had_execution_failures': summary['best_sha256'] in failures_by_prompt,
            'minibatch_counterfactuals': minibatches,
            'proposal_revalidation': rejected, 'records': examples,
            'api_calls': 0, 'cost_usd': 0,
            'limitations': ['Counterfactual transport/scoring audit of existing responses, not a new model evaluation.',
                'Includes repeated cases across candidate prompts and phases; counts are not unique studies.',
                'Earlier acceptance could alter later GEPA prompts and minibatches; no revised optimization trajectory inferred.',
                'Original summaries, prompts and GEPA state remain unchanged.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/luna_output_recovery_audit_2026-10-23.json')
    args = parser.parse_args()
    directories = sorted((ROOT / '.cache/study_matcher/comparison_optimization/runs').glob('binary-arm-*'))
    results = [audit(p) for p in directories if (p / 'optimization_summary.json').exists()]
    write_json(args.output, {'runs': results, 'api_calls': 0, 'cost_usd': 0})
    for r in results:
        print(Path(r['run']).name, 'original:', r['original_outcomes'].get('execution_failure', 0),
              'recovered:', r['recovered_records'], 'outcomes:', r['recovered_outcomes'],
              'remaining:', r['unrecoverable_records'], flush=True)
    print(f'Offline audit: {args.output}', flush=True)


if __name__ == '__main__':
    main()
