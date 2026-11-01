"""Offline GEPA closeout audit. Reads saved artifacts; never calls a model.

Run from the repository root. Historical experiment artifacts stay untouched.
"""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import statistics

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.cache/study_matcher'
OUT = ROOT / 'docs/gepa_closeout_audit_2026-10-24.json'


def read(path):
    return json.loads(path.read_text())


def lines(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def after(text, marker):
    return json.JSONDecoder().raw_decode(text.split(marker, 1)[1].lstrip())[0]


def compact(values):
    return dict(Counter(values))


def distribution(values):
    return {'min': min(values), 'median': statistics.median(values), 'max': max(values)} if values else None


def main():
    result = {'scope': 'Read-only retrospective audit; no new inference or clinical adjudication',
              'inventory': [], 'sol_detail': {}, 'source_hashes': {}}
    for group in ('prompt_optimization', 'comparison_optimization'):
        for directory in sorted((CACHE / group / 'runs').iterdir()):
            if not directory.is_dir():
                continue
            summary = directory / 'optimization_summary.json'
            props = sorted((directory / 'proposals').glob('*.json'))
            decisions = lines(directory / 'proposal_decisions.jsonl')
            entry = {'family': group, 'run': directory.name, 'summary_present': summary.exists(),
                     'saved_proposals': len(props), 'gate_decisions': compact(d.get('reason') for d in decisions)}
            if summary.exists():
                data = read(summary)
                entry['summary_path'] = str(summary.relative_to(ROOT))
                entry['summary_sha256'] = hashlib.sha256(summary.read_bytes()).hexdigest()
                for key in ('seed', 'best', 'seed_sha256', 'best_sha256', 'candidate_count', 'training_coverage',
                            'recorded_evaluations', 'total_metric_calls', 'independent_test_evaluated'):
                    if key in data:
                        entry[key] = data[key]
            if directory.name == 'alessandro-hard-mix-1k-v1':
                entry['validity'] = 'INVALIDATED: training/validation cache-ID collision; summary presence is not validity'
            elif not summary.exists():
                entry['validity'] = 'No completed summary; do not treat as a completed efficacy experiment'
            result['inventory'].append(entry)

    seed_runs = {}
    best_runs = {}
    roots = CACHE / 'comparison_optimization/runs'
    for arm in 'abcd':
        directory = roots / f'binary-arm-{arm}-sol-factorial-20261023T220221157900Z'
        records = lines(directory / 'metric_evaluations.jsonl')
        summary = read(directory / 'optimization_summary.json') if (directory / 'optimization_summary.json').exists() else None
        seed_sha = summary['seed_sha256'] if summary else records[0]['candidate_sha256']
        seed = {r['example_id']: r for r in records if r['split'] == 'validation' and r['candidate_sha256'] == seed_sha}
        seed_runs[arm] = seed
        if summary:
            best_runs[arm] = {r['example_id']: r for r in records if r['split'] == 'validation' and r['candidate_sha256'] == summary['best_sha256']}
        props = [read(p) for p in sorted((directory / 'proposals').glob('*.json'))]
        analyses = [read(p) for p in sorted((directory / 'analysis').glob('*.json'))]
        groups = defaultdict(list)
        for row in records:
            if row['split'] == 'train':
                groups[(row['candidate_sha256'], row['packet_sha256'])].append(row)
        repeated = [rs for rs in groups.values() if len(rs) > 1]
        assessment_sources = defaultdict(set)
        assessment_counts = Counter()
        for analysis in analyses:
            for item in (analysis['result'].get('analysis') or {}).get('assessments', []):
                source = analysis['case_sources'][item['case']]
                assessment_sources['all'].add(source)
                assessment_counts[source] += 1
        truncations, feedback_outcomes = Counter(), Counter()
        for proposal in props:
            feedback = after(proposal['reflection_input'], 'TRAINING FEEDBACK\n')
            for row in feedback:
                feedback_outcomes[row['outcome']] += 1
                truncations['packets'] += 1
                truncations['query_truncated'] += bool(row['evidence']['query']['truncated'])
                truncations['output_truncated'] += bool(row['output']['truncated'])
                truncations['any_candidate_truncated'] += any(c['evidence']['truncated'] for c in row['evidence']['candidates'])
        dec = lines(directory / 'proposal_decisions.jsonl')
        starts = [event for row in records for event in row.get('trace_events', [])
                  if event.get('event_type') == 'comparison_started']
        result['sol_detail'][arm] = {
            'run': directory.name, 'complete': summary is not None,
            'saved_records': len(records), 'phases': compact((r['split'] + ':' + r['phase']) for r in records),
            'outcomes': compact(r['outcome'] for r in records),
            'comparison_started_events': len(starts),
            'task_input_compactions': sum(bool(e.get('details', {}).get('model_input_compaction')) for e in starts),
            'seed_correct': sum(r['outcome'] == 'correct' for r in seed.values()),
            'proposal_errors': compact(p.get('error') or 'none' for p in props),
            'gate_decisions': compact(d['reason'] for d in dec),
            'replay_regression_events': sum(len((d.get('replay') or {}).get('regressed_ids', [])) for d in dec),
            'reflection_input_chars': distribution([len(p['reflection_input']) for p in props]),
            'proposed_prompt_chars': distribution([len(p['proposed_prompt']) for p in props if p.get('proposed_prompt')]),
            'reflection_feedback': dict(feedback_outcomes), 'reflection_truncations': dict(truncations),
            'analyst_status': compact(a['result']['status'] for a in analyses),
            'analyst_investigation_complete': sum(a['result'].get('investigation_complete') is True for a in analyses),
            'analyst_unique_assessed_training_cases': len(assessment_sources['all']),
            'analyst_total_case_assessments': sum(assessment_counts.values()),
            'analyst_assessment_cases': sorted(assessment_sources['all']),
            'repeated_same_prompt_packet_training_groups': len(repeated),
            'repeated_groups_with_score_variation': sum(len({r['score'] for r in rs}) > 1 for rs in repeated),
            'note_on_repeats': 'Opportunistic repeats, not a random repeatability sample; unchanged prompt and packet only.',
            'proposals': [{'number': p['proposal_number'], 'error': p['error'], 'hypothesis': p['hypothesis'],
                           'parent_sha256': p['parent_sha256'], 'candidate_sha256': p['candidate_sha256']}
                          for p in props],
        }
    ids = set.intersection(*(set(v) for v in seed_runs.values()))
    assert len(ids) == 200
    assert all(len({seed_runs[a][i]['packet_sha256'] for a in 'abcd'}) == 1 for i in ids)
    assert len({r['candidate_sha256'] for v in seed_runs.values() for r in v.values()}) == 1
    result['sol_identical_seed_repeats'] = {
        'cases': len(ids), 'runs': 4,
        'correct_in_all_four': sum(all(seed_runs[a][i]['outcome'] == 'correct' for a in 'abcd') for i in ids),
        'wrong_in_all_four': sum(all(seed_runs[a][i]['outcome'] != 'correct' for a in 'abcd') for i in ids),
        'correctness_changes_across_runs': sum(len({seed_runs[a][i]['outcome'] == 'correct' for a in 'abcd'}) > 1 for i in ids),
        'score_changes_across_runs': sum(len({seed_runs[a][i]['score'] for a in 'abcd'}) > 1 for i in ids),
        'note': 'Same seed and packet hashes, four sequential executions; cannot separate server/inference/transport effects.'}
    result['sol_selected_common_errors'] = {
        'arms': list(best_runs),
        'wrong_in_all_completed_arms': sorted(i for i in ids if all(v[i]['outcome'] != 'correct' for v in best_runs.values())),
        'correct_in_all_completed_arms': sum(all(v[i]['outcome'] == 'correct' for v in best_runs.values()) for i in ids)}
    dataset_path = CACHE / 'comparison_optimization/datasets/alessandro-pairwise-paid-pilot-200-v1/validation.jsonl'
    dataset = {r['example_id']: r for r in lines(dataset_path)}
    common_errors = result['sol_selected_common_errors']['wrong_in_all_completed_arms']
    result['sol_selected_common_errors']['reference_labels'] = compact(dataset[i]['expected_same_study'] for i in common_errors)
    result['sol_selected_common_errors']['historical_outcomes'] = compact(dataset[i]['provenance']['historical_call_outcome'] for i in common_errors)
    result['reviewed_case_evidence'] = {}
    for suffix in ('1260', '18969', '28660', '32229', '33443', '35706'):
        key = f'validation:query:bibliographic_report:{suffix}'
        result['reviewed_case_evidence'][suffix] = {
            'packet': dataset[key],
            'selected_outputs': {arm: {k: row[key][k] for k in ('candidate_sha256', 'outcome', 'score', 'errors', 'output')}
                                 for arm, row in best_runs.items()},
            'review_scope': 'Saved-packet evidence audit; no new domain adjudication or label changes'}
    result['source_hashes'][str(dataset_path.relative_to(ROOT))] = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    for file in ('agent.py', 'comparison_optimization.py', 'comparison_feedback.py', 'pairwise_contract.py',
                 'pairwise_optimization.py', 'optimization_feedback.py', 'optimization_analysis.py'):
        path = ROOT / 'src/study_matcher' / file
        result['source_hashes'][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(OUT)
    print(json.dumps(result['sol_identical_seed_repeats']))
    for arm, detail in result['sol_detail'].items():
        print(arm, json.dumps({k: v for k, v in detail.items() if k not in ('proposals', 'analyst_assessment_cases')}))


if __name__ == '__main__':
    main()
