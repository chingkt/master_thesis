"""Offline, query-first development cohort retaining every end-to-end failure."""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import shutil

from .agent import agent_publication, agent_study
from .io import canonical_json, read_json, read_jsonl, sha256_file, write_json, write_jsonl
from .pairwise_dataset import RECIPE, load_pairwise_dataset
from .pairwise_reconstruction import QUESTION, _rank, _row

SEED = 'binary-all-end-to-end-failures-1k-v1'


def select_queries(queries, failures, *, size=1000):
    """Balanced query labels; all failures; stratify failures by primary cause."""
    if size % 10 or len({q['query_id'] for q in queries}) != len(queries):
        raise ValueError('Need unique queries and a cohort size divisible by ten')
    if len({q['source_study_id'] for q in queries}) != len(queries):
        raise ValueError('Need one query per source study')
    if not set(failures) <= {q['query_id'] for q in queries}:
        raise ValueError('Failure is absent from source queries')
    splits = {'train': [], 'validation': []}
    for decision in ('match_existing', 'create_new'):
        pool = [q for q in queries if q['expected_decision'] == decision]
        failed = [q for q in pool if q['query_id'] in failures]
        count = size // 2
        if len(failed) > count:
            raise ValueError('Increase cohort size to retain every failure')
        controls = sorted((q for q in pool if q['query_id'] not in failures),
                          key=lambda q: _rank(SEED + 'controls', q['query_id']))
        chosen = failed + controls[:count - len(failed)]
        if len(chosen) != count:
            raise ValueError('Not enough controls')
        groups = defaultdict(list)
        for q in failed:
            groups[failures[q['query_id']]['primary_cause']].append(q)
        validation = []
        for cause, group in sorted(groups.items()):
            group.sort(key=lambda q: _rank(SEED + 'validation' + cause, q['query_id']))
            validation.extend(group[:round(len(group) * .2)])
        val_count = size // 10
        if len(validation) > val_count:
            raise ValueError('Failure strata exceed validation capacity')
        selected_controls = [q for q in chosen if q['query_id'] not in failures]
        validation.extend(selected_controls[:val_count - len(validation)])
        if len(validation) != val_count:
            raise ValueError('Not enough validation controls')
        val_ids = {q['query_id'] for q in validation}
        splits['validation'].extend(validation)
        splits['train'].extend(q for q in chosen if q['query_id'] not in val_ids)
    for split, rows in splits.items():
        rows.sort(key=lambda q: _rank(SEED + split, q['query_id']))
    return splits


def prepare_broad_dataset(sample: Path, previous: Path, output: Path):
    """Canonical query splits plus one conditional comparison pair per query.

    Preserve all 166 actual comparison-failure packets. Other categories remain
    query failures, not claimed comparison failures. No model or retrieval calls.
    """
    if output.exists():
        raise FileExistsError(f'Preserve existing dataset: {output}')
    prior, old_splits = load_pairwise_dataset(previous)
    if prior.get('reconstruction_recipe') != 'all-comparison-failures-actual-calls-v3':
        raise ValueError('Expected the audited all-comparison-failure cohort')
    for path, digest in prior['source_hashes'].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError(f'Archived source changed: {path}')
    run = Path(prior['sweep_run'])
    queries = list(read_jsonl(sample / 'benchmark_queries.jsonl'))
    failures = {r['query_id']: r for r in read_jsonl(run / 'failure_cases.jsonl')}
    predictions = list(read_jsonl(run / 'predictions.jsonl'))
    if len(predictions) != len(queries) or {p['query_id'] for p in predictions} != {q['query_id'] for q in queries}:
        raise ValueError('Incomplete sweep')
    for name in ('benchmark_queries', 'publication_profiles', 'study_profiles'):
        path = sample / f'{name}.jsonl'
        if prior['source_hashes'].get(str(path.resolve())) != sha256_file(path):
            raise ValueError(f'Sample differs from sweep: {name}')
    selected = select_queries(queries, failures)
    pubs = {p['publication_id']: p for p in read_jsonl(sample / 'publication_profiles.jsonl')}
    studies = {s['study_id']: s for s in read_jsonl(sample / 'study_profiles.jsonl')}
    audits = {r['query_id']: r for r in read_jsonl(run / 'retrieval_audit.jsonl')}
    calls = defaultdict(list)
    for row in read_jsonl(run / 'pair_verifications.jsonl'):
        calls[row['query_id']].append(row)
    old = {r['query_id']: r for rows in old_splits.values() for r in rows}
    required = {qid for qid, f in failures.items() if f['primary_cause'] == 'comparison_failure'}
    if not required <= set(old):
        raise ValueError('Missing original comparison-failure packets')

    def reconstruct(q):
        pid = q['query_publication_id']
        if not audits[q['query_id']]['query_publication_excluded']:
            raise ValueError('Unmasked retrieval audit')
        def visible(sid):
            return [agent_publication(pubs[p]) for p in studies[sid]['publication_ids']
                    if p != pid and p in pubs]
        if q['expected_decision'] == 'match_existing':
            sid = q['expected_study_id']
            rule = 'reference_supplied_conditional_comparison'
        else:
            sid = next((r['study_id'] for r in audits[q['query_id']]['ranked_candidates']
                        if r['study_id'] != q['source_study_id'] and visible(r['study_id'])), None)
            rule = 'highest_ranked_visible_distractor'
        if sid is None or not visible(sid):
            raise ValueError(f'No candidate evidence: {q["query_id"]}')
        candidate = {**agent_study(studies[sid]), 'publications': visible(sid),
                     'publication_count_available': len(visible(sid)),
                     'missing_publication_ids': [p for p in studies[sid]['publication_ids'] if p != pid and p not in pubs],
                     'evidence_note': 'All available linked metadata; incoming publication excluded. Missing fields are unknown.'}
        packet = {'identity_question': QUESTION, 'query_publication': agent_publication(pubs[pid]),
                  'candidate_study': candidate, 'targeted_full_text_evidence': {}}
        return packet, sid, rule

    outputs = {}
    for split, qs in selected.items():
        outputs[split] = []
        for q in qs:
            qid = q['query_id']
            diagnosis = failures.get(qid, {})
            if qid in required:
                row = deepcopy(old[qid])
                row.update(example_id=f'{split}:{qid}', split=split)
                row['provenance']['previous_split'] = old[qid]['split']
                row['provenance']['mining_rule'] = 'preserved_actual_comparison_failure'
            else:
                positive = q['expected_decision'] == 'match_existing'
                eligible = [r for r in calls[qid] if r['expected_same_study'] == positive
                            and r.get('outcome') == 'correct']
                if eligible:
                    chosen = min(eligible, key=lambda r: r['sequence'])
                    packet = chosen['input']
                    sid = packet['candidate_study']['study_id']
                    rule = 'actual_correct_call_on_selected_query'
                    extra = {'selected_sequence': chosen['sequence'],
                             'historical_call_outcome': chosen['outcome'], 'origin': 'actual_recorded_verifier_call'}
                else:
                    packet, sid, rule = reconstruct(q)
                    extra = {'historical_call_outcome': None, 'origin': 'reconstructed_profiles_and_retrieval_audit'}
                row = _row(packet, q, sid, split, mining_rule=rule, **extra)
            row['provenance'].update(source_failure_cause=diagnosis.get('primary_cause'),
                                     source_outcome=diagnosis.get('outcome', 'correct'),
                                     source_expected_decision=q['expected_decision'])
            outputs[split].append(row)
    # Verify reused call packets against the actual execution trace, including
    # controls not present in the old comparison-only cohort.
    expected_calls = {(r['query_id'], r['provenance']['selected_sequence']): r
                      for rs in outputs.values() for r in rs
                      if r['provenance']['origin'] == 'actual_recorded_verifier_call'}
    receipts = set()
    for trace in read_jsonl(run / 'traces.jsonl'):
        for event in trace.get('provenance', {}).get('events', []):
            key = (trace['query_id'], event['sequence'])
            if key not in expected_calls or event.get('event_type') != 'tool_execution':
                continue
            details = event['details']
            saved = next(r for r in calls[key[0]] if r['sequence'] == key[1])
            if (details.get('tool') != 'verify_candidate_study' or details.get('model_input_compaction')
                    or canonical_json(details.get('input')) != canonical_json(saved['input'])):
                raise ValueError(f'Recorded verifier packet differs from actual call: {key}')
            receipts.add(key)
    if receipts != set(expected_calls):
        raise ValueError('Missing exact trace receipt for selected verifier call')
    # Check everything before writing the versioned output.
    ids = [{q['source_study_id'] for q in selected[s]} for s in ('train', 'validation')]
    if ids[0] & ids[1]:
        raise ValueError('Query source-study overlap')
    sources = [sample / f'{n}.jsonl' for n in ('benchmark_queries', 'publication_profiles', 'study_profiles')]
    sources += [previous / 'manifest.json', previous / 'train.jsonl', previous / 'validation.jsonl']
    sources += [run / f'{n}.jsonl' for n in ('failure_cases', 'predictions', 'pair_verifications', 'retrieval_audit', 'traces')]
    for split, qs in selected.items():
        write_jsonl(output / f'{split}.jsonl', outputs[split])
        directory = output / 'queries' / split
        write_jsonl(directory / 'benchmark_queries.jsonl', qs)
        for name in ('publication_profiles.jsonl', 'study_profiles.jsonl'):
            shutil.copyfile(sample / name, directory / name)
    report = {'schema_version': RECIPE, 'reconstruction_recipe': SEED, 'seed': SEED,
              'sweep_run': str(run.resolve()), 'previous_dataset': str(previous.resolve()),
              'size': sum(map(len, selected.values())), 'excluded_study_ids': [], 'excluded_publication_ids': [],
              'source_sha256': {str(p.resolve()): sha256_file(p) for p in sources},
              'builder_sha256': sha256_file(Path(__file__)),
              'selection': {'all_sweep_failures': len(failures), 'comparison_primary': len(required),
                            'other_failures': len(failures) - len(required), 'successful_controls': 1000 - len(failures),
                            'exact_call_trace_receipts': len(receipts)},
              'splits': {s: {'studies': len(qs), 'query_labels': dict(Counter(q['expected_decision'] for q in qs)),
                             'source_failure_causes': dict(Counter(failures.get(q['query_id'], {}).get('primary_cause', 'correct') for q in qs)),
                             'positive_pairs': sum(r['expected_same_study'] for r in outputs[s]),
                             'negative_pairs': sum(not r['expected_same_study'] for r in outputs[s]),
                             'pair_origins': dict(Counter(r['provenance']['origin'] for r in outputs[s]))} for s, qs in selected.items()},
              'new_embedding_calls': 0, 'independent_test_evaluated': False,
              'limitations': ['Previously inspected, failure-enriched development queries; not an independent test.',
                              'Failure categories describe the historical full matcher, not guaranteed comparison errors.',
                              'Reconstructed positive pairs supply the reference despite historical retrieval/inspection failure.',
                              'One pair per query; query labels balanced, binary pair labels need not be.',
                              'Source-disjoint query splits share the background corpus; source membership is not clinical adjudication.'],
              'files': {f'{s}.jsonl': sha256_file(output / f'{s}.jsonl') for s in outputs},
              'query_files': {str(p.relative_to(output)): sha256_file(p) for p in (output / 'queries').rglob('*.jsonl')}}
    write_json(output / 'manifest.json', report)
    load_pairwise_dataset(output)
    return report
