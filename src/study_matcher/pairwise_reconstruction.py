"""Reproduce failure enrichment, reconstruction and comparison-failure withholding."""
from collections import Counter
from copy import deepcopy
from pathlib import Path

from .agent import agent_publication, agent_study
from .comparison_benchmark import alias_packet, review_flags
from .io import canonical_json, read_json, read_jsonl, sha256_file, sha256_text, write_json, write_jsonl
from .pairwise_dataset import RECIPE, load_pairwise_dataset, validate_pair

QUESTION = 'Does the incoming publication belong to this candidate study?'


def _rank(seed, value):
    return sha256_text(f'{seed}:{value}')


def select_cohort(queries, failures, excluded, hard_negatives, *, size=1000, seed='pairwise-reconstructed-v2'):
    """Keep every eligible final failure; add hard negatives and successful controls.

    Forced hard negatives are training only. Validation is failure-enriched development
    selection data, never an unbiased or unseen final test.
    """
    if size % 10:
        raise ValueError('Cohort size must be divisible by ten')
    eligible = [q for q in queries if q['source_study_id'] not in excluded]
    if len({q['source_study_id'] for q in queries}) != len(queries):
        raise ValueError('One query per source study is required')
    result = {'train': [], 'validation': []}
    for label in [True, False]:
        pool = [q for q in eligible if (q['expected_decision'] == 'match_existing' and q['query_id'] not in hard_negatives) == label]
        required = [q for q in pool if q['query_id'] in failures or q['query_id'] in hard_negatives]
        count = size // 2
        if len(required) > count:
            raise ValueError('Too many failures for the requested balanced cohort; increase size')
        controls = sorted([q for q in pool if q not in required], key=lambda q: _rank(seed, q['query_id']))
        chosen = required + controls[:count - len(required)]
        if len(chosen) != count:
            raise ValueError('Insufficient eligible source studies')
        # Stratify validation by end-to-end failure status, with hard negatives forced to train.
        candidates = [q for q in chosen if q['query_id'] not in hard_negatives]
        failed = sorted([q for q in candidates if q['query_id'] in failures], key=lambda q: _rank(seed+'val-fail', q['query_id']))
        success = sorted([q for q in candidates if q['query_id'] not in failures], key=lambda q: _rank(seed+'val-success', q['query_id']))
        val_size = size // 10
        val = failed[:min(round(len(failed) * .2), val_size)]
        val += success[:val_size-len(val)]
        if len(val) < val_size:
            val += [q for q in failed if q not in val][:val_size-len(val)]
        if len(val) != val_size:
            raise ValueError('Insufficient validation cases after forced training exclusions')
        val_ids = {q['query_id'] for q in val}
        result['validation'].extend((q, label) for q in val)
        result['train'].extend((q, label) for q in chosen if q['query_id'] not in val_ids)
    for split in result:
        result[split].sort(key=lambda q: _rank(seed+split, q[0]['query_id']))
    return result


def _row(packet, query, candidate, split, **provenance):
    temporary = deepcopy(packet)
    temporary['candidate_studies'] = [temporary.pop('candidate_study')]
    aliased, aliases = alias_packet(temporary)
    aliased['candidate_study'] = aliased.pop('candidate_studies')[0]
    positive = candidate == query['source_study_id']
    row = {'example_id': f'{split}:{query["query_id"]}', 'split': split,
           'query_id': query['query_id'], 'source_study_id': query['source_study_id'],
           'input': aliased, 'expected_same_study': positive,
           'expected_study_id': aliased['candidate_study']['study_id'] if positive else None,
           'packet_sha256': sha256_text(canonical_json(aliased)),
           'provenance': {'aliases': aliases, 'candidate_source_study_id': candidate, **provenance}}
    validate_pair(row)
    return row


def prepare_reconstructed_pairs(sample: Path, run: Path, previous_dataset: Path, output: Path, *, size=1000):
    """Entirely offline: reconstructed development evidence + actual-call reserved benchmark."""
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Dataset already exists: {output}')
    manifest = read_json(run / 'run_manifest.json')
    provenance = read_json(run / 'provenance_manifest.json')
    if provenance.get('execution', {}).get('comparison_mode') != 'pairwise':
        raise ValueError('Expected a pairwise sweep')
    source_names = ['benchmark_queries.jsonl', 'publication_profiles.jsonl', 'study_profiles.jsonl']
    for name in source_names:
        expected = next((v for k, v in provenance['input_sha256'].items() if Path(k).name == name), None)
        if not expected or expected != sha256_file(sample / name):
            raise ValueError(f'Archived sweep input mismatch: {name}')
    queries = list(read_jsonl(sample / 'benchmark_queries.jsonl'))
    by_query = {q['query_id']: q for q in queries}
    if len(by_query) != len(queries) or manifest['prediction_count'] != len(queries) or manifest['query_count'] != len(queries):
        raise ValueError('Sweep must be complete and query-unique')
    predictions = list(read_jsonl(run / 'predictions.jsonl'))
    if len(predictions) != len(queries) or {p['query_id'] for p in predictions} != set(by_query):
        raise ValueError('Missing or duplicate predictions')
    failures = {r['query_id']: r for r in read_jsonl(run / 'failure_cases.jsonl')}
    prior = read_json(previous_dataset / 'manifest.json')
    old_reserved = set(prior['excluded_study_ids'])
    current_reserved = {by_query[q]['source_study_id'] for q, f in failures.items() if f['primary_cause'] == 'comparison_failure'}
    excluded = old_reserved | current_reserved
    pubs = {p['publication_id']: p for p in read_jsonl(sample / 'publication_profiles.jsonl')}
    studies = {s['study_id']: s for s in read_jsonl(sample / 'study_profiles.jsonl')}
    excluded_pubs = {p for sid in excluded for p in studies.get(sid, {}).get('publication_ids', [])}
    excluded_pubs.update(q['query_publication_id'] for q in queries if q['source_study_id'] in excluded)
    calls = {}
    for row in read_jsonl(run / 'pair_verifications.jsonl'):
        q = by_query[row['query_id']]
        sid = row['input']['candidate_study']['study_id']
        if row['expected_same_study'] != (sid == q['source_study_id']):
            raise ValueError('Recorded pair label disagrees with source membership')
        calls.setdefault(row['query_id'], []).append(row)
    hard_negatives = {}
    for qid, rows in calls.items():
        if by_query[qid]['source_study_id'] in excluded:
            continue
        eligible = [r for r in rows if r['outcome'] == 'false_support' and r['input']['candidate_study']['study_id'] not in excluded]
        if eligible:
            hard_negatives[qid] = min(eligible, key=lambda r: (_rank('hardnegative', r['input']['candidate_study']['study_id']), r['sequence']))
    selected = select_cohort(queries, failures, excluded, hard_negatives, size=size)
    audits = {r['query_id']: r for r in read_jsonl(run / 'retrieval_audit.jsonl')}

    def visible(sid, pid):
        return [agent_publication(pubs[p]) for p in studies.get(sid, {}).get('publication_ids', [])
                if p != pid and p not in excluded_pubs and p in pubs]

    outputs = {}
    for split, selected_rows in selected.items():
        rows = []
        for q, positive in selected_rows:
            qid, pid = q['query_id'], q['query_publication_id']
            if positive:
                sid = q['source_study_id']
            elif qid in hard_negatives:
                if split != 'train':
                    raise ValueError('Hard-negative mining leaked into validation')
                sid = hard_negatives[qid]['input']['candidate_study']['study_id']
            else:
                if not audits[qid].get('query_publication_excluded'):
                    raise ValueError('Retrieval audit did not mask query')
                sid = next((s['study_id'] for s in audits[qid]['ranked_candidates']
                            if s['study_id'] != q['source_study_id'] and s['study_id'] not in excluded
                            and visible(s['study_id'], pid)), None)
            publications = visible(sid, pid)
            if not sid or not publications:
                raise ValueError(f'No eligible candidate evidence for {qid}')
            candidate = {**agent_study(studies[sid]), 'publications': publications,
                         'publication_count_available': len(publications),
                         'missing_publication_ids': [p for p in studies[sid]['publication_ids'] if p != pid and p not in pubs],
                         'evidence_note': 'All available linked metadata; incoming and reserved publications excluded. Missing fields are unknown.'}
            packet = {'identity_question': QUESTION, 'query_publication': agent_publication(pubs[pid]),
                      'candidate_study': candidate, 'targeted_full_text_evidence': {}}
            historical = failures.get(qid, {})
            row = _row(packet, q, sid, split, origin='reconstructed_profiles_and_retrieval_audit',
                       source_outcome=historical.get('outcome', 'correct'),
                       source_failure_cause=historical.get('primary_cause'),
                       mining_rule='observed_false_positive_training_only' if qid in hard_negatives else 'reference_inserted' if positive else 'highest_ranked_eligible_distractor',
                       mining_sequence=hard_negatives[qid]['sequence'] if qid in hard_negatives else None,
                       review_flags=review_flags({**packet, 'candidate_studies': [candidate]}, sid if positive else None),
                       training_sweep_outcome=None)
            rows.append(row)
        outputs[split] = rows

    # One actually failed recorded call per current comparison-failure source study.
    benchmark = []
    for qid, f in sorted(failures.items()):
        if f['primary_cause'] != 'comparison_failure':
            continue
        rows = calls.get(qid, [])
        if not rows:
            raise ValueError(f'Reserved case has no recorded verifier call: {qid}')
        desired = 'false_support' if f['subtype'] == 'comparison_false_support' else 'missed_match'
        relevant = [r for r in rows if r['outcome'] == desired]
        chosen = max(relevant or rows, key=lambda r: r['sequence'])
        sid = chosen['input']['candidate_study']['study_id']
        benchmark.append(_row(chosen['input'], by_query[qid], sid, 'reserved',
                              origin='actual_recorded_verifier_call', source_outcome=f['outcome'],
                              source_failure_cause=f['primary_cause'], historical_call_outcome=chosen['outcome'],
                              selected_sequence=chosen['sequence'],
                              review_flags=review_flags({**chosen['input'], 'candidate_studies': [chosen['input']['candidate_study']]}, sid if chosen['expected_same_study'] else None)))
    paths = [sample/n for n in source_names] + [run/n for n in ['run_manifest.json', 'provenance_manifest.json', 'predictions.jsonl', 'failure_cases.jsonl', 'pair_verifications.jsonl', 'retrieval_audit.jsonl']] + [previous_dataset/'manifest.json']
    for split, rows in outputs.items():
        write_jsonl(output / f'{split}.jsonl', rows)
    write_jsonl(output / 'reserved.jsonl', benchmark)
    report = {'schema_version': RECIPE, 'reconstruction_recipe': 'failure-enriched-reconstructed-withheld-comparison-v2',
              'size': size, 'seed': 'pairwise-reconstructed-v2', 'sweep_run': str(run.resolve()),
              'excluded_study_ids': sorted(excluded), 'excluded_publication_ids': sorted(excluded_pubs),
              'reservation': {'previous': len(old_reserved), 'current': len(current_reserved), 'union': len(excluded),
                              'current_source_study_ids': sorted(current_reserved),
                              'benchmark_cases': len(benchmark), 'benchmark_positives': sum(r['expected_same_study'] for r in benchmark)},
              'selection': {'sweep_failures': len(failures), 'eligible_failures': sum(q['source_study_id'] not in excluded for q in queries if q['query_id'] in failures),
                            'hard_negative_training_queries': len(hard_negatives)},
              'splits': {s: {'studies': len(rs), 'positive': sum(r['expected_same_study'] for r in rs),
                              'negative': sum(not r['expected_same_study'] for r in rs),
                              'source_outcomes': dict(Counter(r['provenance']['source_outcome'] for r in rs)),
                              'source_failure_causes': dict(Counter(r['provenance']['source_failure_cause'] or 'correct' for r in rs)),
                              'mining_rules': dict(Counter(r['provenance']['mining_rule'] for r in rs)),
                              'review_flagged': sum(bool(r['provenance']['review_flags']) for r in rs)} for s, rs in outputs.items()},
              'files': {f'{s}.jsonl': sha256_file(output/f'{s}.jsonl') for s in [*outputs, 'reserved']},
              'source_hashes': {str(p.resolve()): sha256_file(p) for p in paths},
              'builder_sha256': sha256_file(Path(__file__)), 'new_embedding_calls': 0,
              'limitations': ['Previously inspected failure-enriched development data; new split is not independent of earlier experiments.',
                              'All current comparison-failure queries reserved, plus the original 76; excluded from candidate evidence too.',
                              'One pair per source study; background candidates may overlap across train/validation.',
                              'Positive references inserted independent of retrieval; conditional verification, not end-to-end search performance.',
                              'Source membership is not clinical adjudication. Historical outputs were not rerun on reconstructed aliased evidence.',
                              'Hard-negative selection is training-only; validation is still enriched for known end-to-end failures.',
                              'Reserved benchmark is one selected historical failing call per query, not the full matcher or independent generalization.']}
    write_json(output/'manifest.json', report)
    load_pairwise_dataset(output)
    return report
