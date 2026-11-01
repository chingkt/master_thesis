"""Train on every current comparison-primary failure, using actual verifier inputs."""
from collections import Counter
from pathlib import Path

from .comparison_benchmark import review_flags
from .io import canonical_json, read_json, read_jsonl, sha256_file, sha256_text, write_json, write_jsonl
from .pairwise_dataset import RECIPE, load_pairwise_dataset
from .pairwise_reconstruction import _rank, _row

SEED = 'pairwise-all-comparison-failures-v3'


def prepare_failure_training_pairs(sample: Path, run: Path, previous_dataset: Path,
                                   output: Path, *, size=1000):
    """166 mined failures + successful-query/correct-call controls; no model calls.

    The old reserved source exclusions are explicitly retired in this new cohort.
    Reference labels remain source-derived; already-reviewed conflicts are retained.
    """
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Dataset already exists: {output}')
    if size % 10:
        raise ValueError('Cohort size must be divisible by ten')
    prior, _ = load_pairwise_dataset(previous_dataset)
    if prior.get('reconstruction_recipe') != 'failure-enriched-reconstructed-withheld-comparison-v2':
        raise ValueError('Expected the frozen v2 cohort with its comparison-failure archive')
    queries = list(read_jsonl(sample/'benchmark_queries.jsonl'))
    by_query = {q['query_id']: q for q in queries}
    if len(by_query) != len(queries) or len({q['source_study_id'] for q in queries}) != len(queries):
        raise ValueError('Need one unique query per source study')
    manifest = read_json(run/'run_manifest.json')
    provenance = read_json(run/'provenance_manifest.json')
    if provenance.get('execution', {}).get('comparison_mode') != 'pairwise':
        raise ValueError('Expected a pairwise sweep')
    if manifest['query_count'] != len(queries) or manifest['prediction_count'] != len(queries):
        raise ValueError('Sweep must be complete')
    for name in ['benchmark_queries.jsonl', 'publication_profiles.jsonl', 'study_profiles.jsonl']:
        expected = next((v for k, v in provenance['input_sha256'].items() if Path(k).name == name), None)
        if expected != sha256_file(sample/name):
            raise ValueError(f'Archived input hash mismatch: {name}')
    # Ensure previous benchmark actually refers to this sweep and has not changed.
    if Path(prior['sweep_run']).resolve() != run.resolve():
        raise ValueError('Failure archive belongs to another sweep')
    diagnoses = {r['query_id']:r for r in read_jsonl(run/'failure_cases.jsonl')}
    required = {q:f for q,f in diagnoses.items() if f['primary_cause']=='comparison_failure'}
    predictions = list(read_jsonl(run/'predictions.jsonl'))
    if len(predictions) != len(queries) or {p['query_id'] for p in predictions} != set(by_query):
        raise ValueError('Missing or duplicate source predictions')
    successful = {p['query_id'] for p in predictions if p['status']=='completed'} - set(diagnoses)
    calls = {}
    for row in read_jsonl(run/'pair_verifications.jsonl'):
        q = by_query[row['query_id']]
        same = row['input']['candidate_study']['study_id'] == q['source_study_id']
        if row['source_study_id'] != q['source_study_id'] or row['expected_same_study'] != same:
            raise ValueError('Call/source reference disagreement')
        calls.setdefault(row['query_id'], []).append(row)
    failing = []
    for qid, diagnostic in required.items():
        wanted = 'false_support' if diagnostic['subtype']=='comparison_false_support' else 'missed_match'
        matching = [r for r in calls.get(qid,[]) if r['outcome']==wanted]
        if not matching:
            raise ValueError(f'No actual failed call for required source {qid}')
        failing.append(max(matching, key=lambda r:r['sequence']))
    archived = {r['query_id']:r for r in read_jsonl(previous_dataset/'reserved.jsonl')}
    if set(archived) != set(required):
        raise ValueError('Current failure set differs from archived 166-case set')
    candidates = {'train': [], 'validation': []}
    for positive in [True, False]:
        failures = sorted([r for r in failing if r['expected_same_study']==positive],
                          key=lambda r:_rank(SEED+'failure',r['query_id']))
        remaining = size//2-len(failures)
        if remaining < 0:
            raise ValueError('Too many failures; increase size')
        controls = []
        # Positive controls are actual accepted reference pairs; negative controls
        # come from actual correctly rejected calls on successful new-study queries.
        for qid in sorted(successful):
            q = by_query[qid]
            if (q['expected_decision']=='match_existing') != positive:
                continue
            good = [r for r in calls.get(qid,[]) if r['outcome']=='correct' and r['expected_same_study']==positive]
            if good:
                controls.append(min(good, key=lambda r:r['sequence']))
        controls.sort(key=lambda r:_rank(SEED+'control',r['query_id']))
        controls = controls[:remaining]
        if len(controls)!=remaining:
            raise ValueError('Insufficient successful observed controls')
        val_failed = round(.2*len(failures))
        val_controls = size//10-val_failed
        if val_failed>size//10 or val_controls<0 or val_controls>len(controls):
            raise ValueError('Cannot stratify selected failures and controls')
        candidates['validation'].extend(failures[:val_failed]+controls[:val_controls])
        candidates['train'].extend(failures[val_failed:]+controls[val_controls:])
    # Confirm the original, unaliased evidence is exactly what the task received.
    selected = {(r['query_id'],r['sequence']):r for rs in candidates.values() for r in rs}
    trace_seen = set()
    for trace in read_jsonl(run/'traces.jsonl'):
        for event in trace.get('provenance',{}).get('events',[]):
            key=(trace['query_id'],event['sequence'])
            if key not in selected or event.get('event_type')!='tool_execution':
                continue
            details=event['details']
            if details.get('tool')!='verify_candidate_study' or details.get('model_input_compaction'):
                raise ValueError('Selected call is not an uncompacted verifier input')
            if canonical_json(details['input'])!=canonical_json(selected[key]['input']):
                raise ValueError('Selected packet differs from actual recorded input')
            trace_seen.add(key)
    if trace_seen!=set(selected):
        raise ValueError('Not every selected packet has an exact execution-trace receipt')
    outputs={}
    mining=[]
    for split, rs in candidates.items():
        outputs[split]=[]
        for saved in sorted(rs,key=lambda r:_rank(SEED+split,r['query_id'])):
            q=by_query[saved['query_id']];sid=saved['input']['candidate_study']['study_id']
            failed=q['query_id'] in required
            packet=saved['input']
            row=_row(packet,q,sid,split,origin='actual_recorded_verifier_call',
                     mining_rule='comparison_failure_required' if failed else 'successful_query_correct_verifier_control',
                     source_outcome=diagnoses.get(q['query_id'],{}).get('outcome','correct'),
                     source_failure_cause=diagnoses.get(q['query_id'],{}).get('primary_cause'),
                     selected_sequence=saved['sequence'], historical_call_outcome=saved['outcome'],
                     source_packet_sha256=sha256_text(canonical_json(packet)),
                     review_flags=review_flags({**packet,'candidate_studies':[packet['candidate_study']]},sid if saved['expected_same_study'] else None))
            if failed and row['packet_sha256']!=archived[q['query_id']]['packet_sha256']:
                raise ValueError('Failure input changed relative to the frozen archive')
            outputs[split].append(row)
            mining.append({'example_id':row['example_id'],'query_id':q['query_id'],
                           'sequence':saved['sequence'],'historical_outcome':saved['outcome'],
                           'historical_output':saved.get('output'), 'split':split})
    for split, rs in outputs.items():
        write_jsonl(output/f'{split}.jsonl',rs)
    write_jsonl(output/'mining_records.jsonl',mining)
    sources=[sample/n for n in ['benchmark_queries.jsonl','publication_profiles.jsonl','study_profiles.jsonl']]
    sources += [run/n for n in ['run_manifest.json','provenance_manifest.json','predictions.jsonl','failure_cases.jsonl','pair_verifications.jsonl','traces.jsonl']]
    sources += [previous_dataset/n for n in ['manifest.json','reserved.jsonl']]
    report={'schema_version':RECIPE,'reconstruction_recipe':'all-comparison-failures-actual-calls-v3',
            'size':size,'seed':SEED,'sweep_run':str(run.resolve()),'previous_dataset':str(previous_dataset.resolve()),
            'excluded_study_ids':[], 'excluded_publication_ids':[],
            'comparison_failure_query_ids':sorted(required),
            'selection':{'comparison_failure_studies':len(required),'positive_failures':sum(r['expected_same_study'] for r in failing),
                         'negative_failures':sum(not r['expected_same_study'] for r in failing),
                         'successful_controls':size-len(required),'actual_call_packets':size,'exact_trace_receipts':len(trace_seen),
                         'formerly_reserved_76_policy':'Retired for this experiment: all current 166 are used, including 30 old reserved query sources; four required failed calls also use other old reserved studies as candidates.'},
            'splits':{split:{'studies':len(rs),'positive':sum(r['expected_same_study'] for r in rs),'negative':sum(not r['expected_same_study'] for r in rs),
                              'mining_rules':dict(Counter(r['provenance']['mining_rule'] for r in rs)),
                              'historical_call_outcomes':dict(Counter(r['provenance']['historical_call_outcome'] for r in rs))} for split,rs in outputs.items()},
            'files':{f'{name}.jsonl':sha256_file(output/f'{name}.jsonl') for name in [*outputs,'mining_records']},
            'source_hashes':{str(p.resolve()):sha256_file(p) for p in sources},'builder_sha256':sha256_file(Path(__file__)),
            'new_embedding_calls':0,'independent_test_evaluated':False,
            'limitations':['Failure mining is performed before the development split; selection-validation is deliberately enriched, previously inspected data.',
                           'All current 166 comparison-primary failures enter training or selection-validation; none remain a reserved test in this version.',
                           'Previous 76-case reservation is superseded for this experiment; do not claim its independence.',
                           'Source membership labels and known clinical label conflicts are retained by user instruction.',
                           'Historical recorded correctness may change on rerun or with neutral ID aliases; no new model calls were made to establish a fresh seed score.',
                           'One pair per query source; source-ID-disjoint queries can share background candidate studies and may not be clinically independent clusters.']}
    write_json(output/'manifest.json',report)
    load_pairwise_dataset(output)
    return report
