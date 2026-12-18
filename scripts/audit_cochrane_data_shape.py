"""Compare Alessandro training and Cochrane evaluation input shapes offline.

Run with --domain alessandro on the laptop and --domain cochrane on the VM.
Only field statistics, hashes and structural discrepancies are emitted.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd() / 'src'))
from study_matcher.agent import agent_publication, agent_study
from study_matcher.dataset import latest_pubmed_publication
from study_matcher.io import canonical_json, read_jsonl, sha256_file, sha256_text
from study_matcher.pairwise_dataset import validate_pair

WORK = Path('.cache/study_matcher')
MAIN = WORK / 'prompt_optimization/datasets/main-comparison-reader-broad-1k-v2'
PAIRS = WORK / 'comparison_optimization/datasets/binary-comparison-reader-broad-1k-v2'
COCHRANE = WORK / 'samples/cochrane-mesh-full-v1'
PILOT = WORK / 'runs/cochrane-full-c2-c7-pilot-v1'
REFERENCE_FIELDS = {'expected_study_id', 'expected_decision', 'expected_same_study',
                    'source_study_id', 'category_ids'}


class Shapes:
    def __init__(self):
        self.rows = Counter()
        self.fields = defaultdict(lambda: defaultdict(Counter))

    def add(self, group, row):
        self.rows[group] += 1
        for key, value in row.items():
            field = self.fields[group][key]
            field['present'] += 1
            field['nonempty'] += value is not None and value not in ('', [], {})
            field['type:' + type(value).__name__] += 1
            if isinstance(value, list):
                for kind in {type(item).__name__ for item in value}:
                    field['list_with:' + kind] += 1
            if isinstance(value, dict):
                for name, item in value.items():
                    field[f'child:{name}:{type(item).__name__}'] += 1
                    field[f'child_nonempty:{name}'] += bool(item)

    def report(self):
        return {group: {'rows': n, 'fields': self.fields[group]} for group, n in self.rows.items()}


def audit(domain):
    shapes = Shapes()
    sources = set()
    composition = Counter()

    def rows(path):
        sources.add(path)
        return read_jsonl(path)

    def publication(group, profile):
        view = agent_publication(profile, full_text_enabled=True, full_text_owner='comparison')
        if REFERENCE_FIELDS & view.keys():
            raise ValueError('Reference field in publication view')
        shapes.add(group, view)

    def matcher(sample, group):
        queries = {}
        for q in rows(sample / 'benchmark_queries.jsonl'):
            pid = q['query_publication_id']
            if pid in queries:
                raise ValueError('Duplicate query publication')
            queries[pid] = q
            shapes.add(group + '/query_row', q)
            composition[group + '/' + q['expected_decision']] += 1
        resolved = set()
        kinds = {}
        pubmed_dates = {}
        for profile in rows(sample / 'publication_profiles.jsonl'):
            pid, kind = profile['publication_id'], profile['publication_type']
            kinds[pid] = kind
            if kind == "pubmed_article":
                pubmed_dates[pid] = {key: profile.get(key) for key in ("publication_id", "publication_type", "pmid", "year")}
            publication(group + '/corpus_publication/' + kind, profile)
            if pid in queries:
                publication(group + '/incoming_publication', profile)
                resolved.add(pid)
        if resolved != queries.keys():
            raise ValueError('Missing incoming profile')
        owners = {}
        for study in rows(sample / 'study_profiles.jsonl'):
            shapes.add(group + '/study_view', agent_study(study))
            ids = study['publication_ids']
            incoming = next((pid for pid in ids if pid in queries), None)
            if domain == 'cochrane' and incoming is not None:
                pubmed = [pubmed_dates[pid] for pid in ids if pid in pubmed_dates]
                normalized = [
                    {**p, 'year': int(p['year'])}
                    if isinstance(p['year'], str) and p['year'].isdecimal() else p
                    for p in pubmed
                ]
                if latest_pubmed_publication(pubmed)['publication_id'] != incoming:
                    raise ValueError('Saved query does not follow the existing selection helper')
                normalized_query = latest_pubmed_publication(normalized)['publication_id']
                if normalized_query != incoming:
                    composition[group + '/query_changes_if_year_strings_normalized'] += 1
            for pid in ids:
                if pid not in kinds or pid in owners:
                    raise ValueError('Missing candidate evidence or duplicate study ownership')
                owners[pid] = study['study_id']
                if pid not in queries:
                    continue
                query = queries[pid]
                others = [kinds[other] for other in ids if other != pid]
                if query['source_study_id'] != study['study_id'] or (
                    query['expected_decision'], query['expected_study_id']
                ) != (('match_existing', study['study_id']) if others else ('create_new', None)):
                    raise ValueError('Reference assignment differs from the visible companion rule')
                if others and set(others) == {'who_trial_registration'}:
                    composition[group + '/existing_WHO_only_companions'] += 1
        if owners.keys() != kinds.keys():
            raise ValueError('Publication not linked to a candidate study')

    def pair(record, group):
        validate_pair(record)
        packet = record['input']
        if REFERENCE_FIELDS & packet.keys():
            raise ValueError('Reference field in comparison input')
        shapes.add(group + '/packet', packet)
        shapes.add(group + '/incoming_publication', packet['query_publication'])
        candidate = packet['candidate_study']
        shapes.add(group + '/candidate_study', candidate)
        for pub in candidate['publications']:
            shapes.add(group + '/candidate_publication/' + pub['publication_type'], pub)
        composition[group + '/same_study:' + str(record['expected_same_study'])] += 1

    if domain == 'alessandro':
        for split in ('train', 'validation'):
            matcher(MAIN / split, 'C2/' + split)
            for record in rows(PAIRS / (split + '.jsonl')):
                pair(record, 'C7/' + split)
    else:
        matcher(COCHRANE, 'full')
        references = {q['query_publication_id']: q for q in rows(COCHRANE / 'benchmark_queries.jsonl')}
        for trace in rows(PILOT / 'traces.jsonl'):
            for event in trace['provenance']['events']:
                if event['event_type'] != 'comparison_started':
                    continue
                packet = event['details']['input']
                candidate_id = packet['candidate_study']['study_id']
                target = references[trace['query_publication_id']]['expected_study_id']
                same = candidate_id == target
                pair({'input': packet, 'expected_same_study': same,
                      'expected_study_id': candidate_id if same else None,
                      'packet_sha256': sha256_text(canonical_json(packet))}, 'pilot_C7')
    return {'domain': domain, 'source_sha256': {str(p): sha256_file(p) for p in sorted(sources)},
            'composition': dict(composition), 'shape': shapes.report()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain', choices=['alessandro', 'cochrane'], required=True)
    print(json.dumps(audit(parser.parse_args().domain), indent=2, sort_keys=True))
