"""Build a balanced binary cohort after the new end-to-end sweep has completed."""
from pathlib import Path
from collections import Counter
from copy import deepcopy

from .comparison_dataset import load_comparison_dataset
from .comparison_benchmark import alias_packet
from .io import canonical_json, read_json, read_jsonl, sha256_file, sha256_text, write_json, write_jsonl
from .pairwise_optimization import judge_pair

RECIPE = 'binary-study-pairs-v1'


def validate_pair(row):
    packet = row['input']
    if set(packet) != {'identity_question', 'query_publication', 'candidate_study', 'targeted_full_text_evidence'}:
        raise ValueError('Binary input must have exactly one candidate_study')
    study = packet['candidate_study']
    if not study.get('publications'):
        raise ValueError('Candidate has no visible publications')
    if any(p['publication_id'] == packet['query_publication']['publication_id'] for p in study['publications']):
        raise ValueError('Incoming publication leaked into candidate')
    if type(row['expected_same_study']) is not bool:
        raise ValueError('Expected binary reference')
    expected = study['study_id'] if row['expected_same_study'] else None
    if row['expected_study_id'] != expected:
        raise ValueError('Inconsistent binary/reference label')
    if sha256_text(canonical_json(packet)) != row['packet_sha256']:
        raise ValueError('Pair packet hash mismatch')


def prepare_pairwise_dataset(source_dataset: Path, sweep_run: Path, output: Path):
    if output.exists() and any(output.iterdir()):
        raise ValueError('Pair dataset already exists')
    source_manifest, splits = load_comparison_dataset(source_dataset)
    if source_manifest['schema_version'] == RECIPE:
        raise ValueError('Use the original withheld76 comparison cohort')
    run = read_json(sweep_run / 'run_manifest.json')
    if run.get('query_count') != 2000 or run.get('prediction_count') != 2000:
        raise ValueError('Complete the 2000-query sweep before preparing optimization')
    provenance = read_json(sweep_run / 'provenance_manifest.json')
    if provenance.get('execution', {}).get('comparison_mode') != 'pairwise':
        raise ValueError('Source must be a recorded pairwise sweep')
    wanted = {r['query_id'] for rs in splits.values() for r in rs}
    observed = {}
    for trace in read_jsonl(sweep_run / 'traces.jsonl'):
        qid = trace['query_id']
        if qid not in wanted:
            continue
        calls = []
        for event in trace.get('provenance', {}).get('events', []):
            details = event.get('details', {})
            if event.get('event_type') == 'tool_execution' and details.get('tool') == 'verify_candidate_study' and details.get('input'):
                if not details.get('model_input_compaction'):
                    calls.append({'input': details['input'], 'output': details.get('result'), 'sequence': event['sequence']})
        observed[qid] = calls
    if set(observed) != wanted:
        raise ValueError('Sweep traces do not cover the frozen development cohort')
    output_rows = {}
    excluded = set(source_manifest.get('excluded_study_ids', []))
    for split, originals in splits.items():
        rows = []
        for old in originals:
            aliases = old['provenance']['aliases']
            inverse = {v: k for k, v in aliases.items()}
            positive = old['expected_study_id'] is not None
            source_id = old['source_study_id']
            eligible = [c for c in observed[old['query_id']] if
                        (c['input']['candidate_study']['study_id'] == source_id) == positive and
                        c['input']['candidate_study']['study_id'] not in excluded]
            def priority(c):
                target = c['input']['candidate_study']['study_id'] if positive else None
                judgment = judge_pair({'input': c['input'], 'expected_same_study': positive, 'expected_study_id': target}, c['output'])
                # Never mine validation errors. Failure preference applies only to training.
                return (0 if split == 'train' and judgment['outcome'] != 'correct' else 1,
                        sha256_text(canonical_json(c['input'])), c['sequence'])
            if eligible:
                chosen = sorted(eligible, key=priority)[0]
                packet = deepcopy(chosen['input'])
                original_candidate = packet['candidate_study']['study_id']
                historical = judge_pair({'input': packet, 'expected_same_study': positive}, chosen['output'])['outcome'] if split == 'train' else None
                # Reuse the existing ID aliaser on a temporary single-element list.
                temp = deepcopy(packet)
                temp['candidate_studies'] = [temp.pop('candidate_study')]
                renamed, alias_map = alias_packet(temp)
                packet = {k: v for k, v in renamed.items() if k != 'candidate_studies'}
                packet['candidate_study'] = renamed['candidate_studies'][0]
                origin = 'observed_sweep_verification'
            else:
                candidates = old['input']['candidate_studies']
                study = next(s for s in candidates if s['study_id'] == old['expected_study_id']) if positive else min(candidates, key=lambda s: sha256_text(canonical_json(s)))
                packet = {'identity_question': 'Does the incoming publication belong to this candidate study?',
                          'query_publication': deepcopy(old['input']['query_publication']),
                          'candidate_study': deepcopy(study), 'targeted_full_text_evidence': {}}
                original_candidate = inverse[study['study_id']]
                alias_map, historical, origin = aliases, None, 'frozen_packet_fallback_unobserved_pair'
            row = {'example_id': f'{split}:{old["query_id"]}', 'split': split, 'query_id': old['query_id'],
                   'source_study_id': source_id, 'input': packet, 'expected_same_study': positive,
                   'expected_study_id': packet['candidate_study']['study_id'] if positive else None,
                   'packet_sha256': sha256_text(canonical_json(packet)),
                   'provenance': {'aliases': alias_map, 'candidate_source_study_id': original_candidate,
                                  'origin': origin, 'training_sweep_outcome': historical}}
            validate_pair(row)
            rows.append(row)
        output_rows[split] = rows
    for split, rows in output_rows.items():
        write_jsonl(output / f'{split}.jsonl', rows)
    manifest = {'schema_version': RECIPE, 'excluded_study_ids': sorted(excluded),
                'source_dataset': str(source_dataset.resolve()), 'sweep_run': str(sweep_run.resolve()),
                'splits': {s: {'studies': len(rs), 'positive': sum(r['expected_same_study'] for r in rs),
                               'negative': sum(not r['expected_same_study'] for r in rs),
                               'origins': dict(Counter(r['provenance']['origin'] for r in rs)),
                               'training_sweep_outcomes': dict(Counter(r['provenance']['training_sweep_outcome'] or 'unobserved' for r in rs))}
                           for s, rs in output_rows.items()},
                'files': {f'{s}.jsonl': sha256_file(output / f'{s}.jsonl') for s in output_rows},
                'source_hashes': {str(p.resolve()): sha256_file(p) for p in [source_dataset / 'manifest.json', sweep_run / 'traces.jsonl', sweep_run / 'run_manifest.json', sweep_run / 'provenance_manifest.json']},
                'builder_sha256': sha256_file(Path(__file__)), 'new_embedding_calls': 0,
                'limitations': ['One pair per source study; source-query split retained, background candidates may overlap.',
                                'Training negatives prefer observed failures; validation selection never uses observed output scores.',
                                'Missing suitable observed calls use the frozen evidence packet and are explicitly flagged.',
                                'Development source membership labels, not clinical adjudication; 76 reserved sources excluded.']}
    write_json(output / 'manifest.json', manifest)
    load_pairwise_dataset(output)
    return manifest


def load_pairwise_dataset(directory):
    manifest = read_json(directory / 'manifest.json')
    if manifest.get('schema_version') != RECIPE:
        raise ValueError('Wrong pair dataset recipe')
    for name, digest in manifest['files'].items():
        if Path(name).name != name:
            raise ValueError('Invalid dataset artifact name')
        if name not in {'train.jsonl', 'validation.jsonl', 'reserved.jsonl'} and sha256_file(directory / name) != digest:
            raise ValueError('Pair dataset artifact hash mismatch')
    splits, seen = {}, set()
    query_ids, example_ids = set(), set()
    excluded = set(manifest['excluded_study_ids'])
    excluded_pubs = set(manifest.get('excluded_publication_ids', []))
    for split in ['train', 'validation']:
        path = directory / f'{split}.jsonl'
        if sha256_file(path) != manifest['files'][path.name]:
            raise ValueError('Pair dataset hash mismatch')
        rows = list(read_jsonl(path))
        if not rows:
            raise ValueError('Empty pair split')
        for row in rows:
            validate_pair(row)
            if row['split'] != split or row['source_study_id'] in seen | excluded:
                raise ValueError('Overlapping/excluded source study or wrong split')
            if row['provenance']['candidate_source_study_id'] in excluded:
                raise ValueError('Reserved candidate study in training evidence')
            if (excluded | excluded_pubs) & set(row['provenance'].get('aliases', {})):
                raise ValueError('Reserved identity in aliased training evidence')
            if (row['provenance']['candidate_source_study_id'] == row['source_study_id']) != row['expected_same_study']:
                raise ValueError('Source membership disagrees with binary label')
            if row['query_id'] in query_ids or row['example_id'] in example_ids:
                raise ValueError('Duplicate query/example in pair cohort')
            query_ids.add(row['query_id'])
            example_ids.add(row['example_id'])
            seen.add(row['source_study_id'])
        if sum(r['expected_same_study'] for r in rows) * 2 != len(rows):
            raise ValueError('Primary pair cohort must be class balanced')
        splits[split] = rows
    if manifest.get('reconstruction_recipe') == 'all-comparison-failures-actual-calls-v3':
        all_rows = [r for rs in splits.values() for r in rs]
        actual = {r['query_id'] for r in all_rows if r['provenance'].get('mining_rule') == 'comparison_failure_required'}
        if actual != set(manifest['comparison_failure_query_ids']):
            raise ValueError('Not every required comparison failure is included')
        mining = list(read_jsonl(directory / 'mining_records.jsonl'))
        expected = {(r['example_id'], r['split'], r['query_id']) for r in all_rows}
        if len(mining) != len(all_rows) or {(r['example_id'],r['split'],r['query_id']) for r in mining} != expected:
            raise ValueError('Mining records do not match dataset cases')
    if 'reserved.jsonl' in manifest['files']:
        path = directory / 'reserved.jsonl'
        if sha256_file(path) != manifest['files']['reserved.jsonl']:
            raise ValueError('Reserved benchmark hash mismatch')
        rows = list(read_jsonl(path))
        reserved_sources = set()
        for row in rows:
            validate_pair(row)
            sid = row['source_study_id']
            if row['split'] != 'reserved' or sid not in excluded or sid in seen | reserved_sources:
                raise ValueError('Reserved benchmark overlaps development or has duplicate source')
            reserved_sources.add(sid)
        if reserved_sources != set(manifest['reservation']['current_source_study_ids']):
            raise ValueError('Reserved benchmark source coverage mismatch')
    return manifest, splits
