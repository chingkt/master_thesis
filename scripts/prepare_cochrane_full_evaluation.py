"""Prepare all Cochrane MeSH queries against the full retained corpus, offline.

Uses streaming JSONL and a bounded review cache. Does not embed, index, call a
model, or start an evaluation. Canonical source records are never rewritten.
"""
from __future__ import annotations
import argparse
from collections import Counter, OrderedDict
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from study_matcher.config import load_config
from study_matcher.dataset import build_publication_profile, build_study_profile, latest_pubmed_publication
from study_matcher.io import canonical_json, read_json, read_jsonl, sha256_file, write_json
from study_matcher.vector_store import _publication_vector_texts


class ReviewCache(OrderedDict):
    def get(self, key, default=None):
        if key in self:
            self.move_to_end(key)
        return super().get(key, default)

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > 8:
            self.popitem(last=False)


def stream_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            for row in rows:
                handle.write(canonical_json(row) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def retained_ids(row, excluded):
    return sorted(set(row['publication_ids']) - excluded)


def normalize_pubmed_year(record):
    """Use integer years consistently in PubMed profiles and query selection."""
    year = record.get('year')
    if record['publication_type'] == 'pubmed_article' and isinstance(year, str):
        year = year.strip()
        if not (len(year) == 4 and year.isascii() and year.isdecimal()):
            raise ValueError(f"Invalid PubMed year for {record['publication_id']}: {year!r}")
        return {**record, 'year': int(year)}
    return record


def prepare(path, *, output_dir=None):
    config = load_config(path)
    options = config.raw['full_evaluation']
    assert options['enabled'] and not options['require_pdf']
    assert config.dataset.source == 'cochrane_stage07'
    assert config.agent.comparison_mode == 'pairwise' and config.agent.comparison_enabled
    assert not config.agent.decision_guidelines_enabled
    assert config.evidence.full_text_enabled and config.evidence.full_text_owner == 'comparison'
    assert config.agent.max_steps == 48 and config.evidence.comparison_max_steps == 8
    assert config.embedding.model == 'text-embedding-3-small' and config.embedding.dimensions == 1536
    excluded = set(options['exclude_publication_ids'])
    assert excluded == {'pmid:27885969'}
    base = config.paths.final_dir
    inputs = {name: base / name for name in [options['query_source'], options['retrieval_source'],
              'publications.jsonl', 'study_entities.jsonl', 'publication_files.jsonl']}
    input_hashes = {name: sha256_file(p) for name, p in inputs.items()}
    prompts = {}
    pair = read_json((config.config_path.parent / options['frozen_pair_receipt']).resolve())
    for role, key in [('main', 'main'), ('comparison', 'comparison')]:
        p = (config.config_path.parent / options[role + '_prompt']).resolve()
        digest = sha256_file(p)
        assert digest == options[role + '_prompt_sha256'] == pair[key]['sha256']
        prompts[role] = {'sha256': digest, 'path': str(p.relative_to(ROOT))}
    output = Path(output_dir) if output_dir is not None else config.sample_dir
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        previous = read_json(manifest_path)
        assert previous['config_hash'] == config.config_hash
        assert previous['input_files'] == input_hashes
        assert previous['preparer_sha256'] == sha256_file(Path(__file__))
        assert all(sha256_file(output / n) == h for n, h in previous['outputs'].items())
        print('Already prepared and hashes verified:', output, flush=True)
        return previous['statistics']
    output.mkdir(parents=True, exist_ok=True)
    metadata = {}
    excluded_records = []
    for row in read_jsonl(inputs['publications.jsonl']):
        pid = row['publication_id']
        if pid in excluded:
            excluded_records.append({'publication_id': pid, 'title': row.get('title'),
                'abstract_characters': len(row.get('abstract') or ''),
                'abstract_sha256': hashlib.sha256((row.get('abstract') or '').encode()).hexdigest(),
                'reason': options['exclusion_reason']})
        row = normalize_pubmed_year(row)
        metadata[pid] = {k: row.get(k) for k in ['publication_id', 'publication_type', 'year', 'pmid']}
    assert len(excluded_records) == 1 and excluded_records[0]['abstract_characters'] == 81020
    selected = {r['study_id']: r for r in read_jsonl(inputs[options['query_source']])}
    publication_owner = {}
    corpus_study_ids = []
    corpus_seen = set()
    queries = []
    exclusion_impact = []
    required_entities = set()
    for row in read_jsonl(inputs[options['retrieval_source']]):
        sid = row['study_id']
        pids = retained_ids(row, excluded)
        if set(row['publication_ids']) & excluded:
            exclusion_impact.append({'study_id': sid, 'selected_for_evaluation': sid in selected,
                'original_publication_ids': row['publication_ids'], 'retained_publication_ids': pids})
        if not pids:
            assert sid not in selected, 'Exclusion would empty an evaluation study'
            continue
        assert sid not in corpus_seen, 'Duplicate corpus study'
        corpus_seen.add(sid)
        corpus_study_ids.append(sid)
        required_entities.update(row.get('study_entity_ids') or [])
        for pid in pids:
            assert pid in metadata and pid not in publication_owner, 'Missing or ambiguous corpus publication'
            publication_owner[pid] = sid
        if sid in selected:
            assert set(selected[sid]['publication_ids']) == set(row['publication_ids'])
            original_query = latest_pubmed_publication(metadata[p] for p in row['publication_ids'])
            assert original_query['publication_id'] not in excluded, 'Exclusion affects a query: requires explicit protocol revision'
            query = latest_pubmed_publication(metadata[p] for p in pids)
            assert query == original_query
            queries.append({'query_id': 'query:' + query['publication_id'],
                'query_publication_id': query['publication_id'],
                'expected_decision': 'match_existing' if len(pids) > 1 else 'create_new',
                'expected_study_id': sid if len(pids) > 1 else None,
                'source_study_id': sid, 'category_ids': sorted(row.get('category_ids') or []),
                'study_publication_count': len(pids), 'query_year': query.get('year'),
                'has_who_evidence': any(metadata[p]['publication_type'] == 'who_trial_registration' for p in pids)})
    assert len(corpus_study_ids) == len(set(corpus_study_ids)) == options['expected_retrieval_studies']
    assert len(publication_owner) == options['expected_retrieval_publications']
    assert {q['source_study_id'] for q in queries} == set(selected)
    counts = Counter(q['expected_decision'] for q in queries)
    assert len(queries) == options['expected_queries']
    assert counts == {'match_existing': options['expected_existing_queries'], 'create_new': options['expected_new_queries']}
    assert all(not r['selected_for_evaluation'] for r in exclusion_impact)
    entities = {r['study_entity_id']: r for r in read_jsonl(inputs['study_entities.jsonl']) if r['study_entity_id'] in required_entities}
    assert set(entities) == required_entities
    reviews = config.paths.final_dir.parent / '02_included/reviews'
    review_hashes = {}
    for name in sorted({r['source_file'] for r in entities.values()}):
        p = (reviews / name).resolve()
        assert p.is_relative_to(reviews.resolve()) and p.is_file(), 'Missing source review: ' + name
        review_hashes[name] = sha256_file(p)
    print('Scope verified:', len(queries), 'queries;', len(corpus_study_ids), 'studies;', len(publication_owner), 'publications', flush=True)
    publication_counts = Counter()
    html_hashes = {}
    token_checks = Counter()
    def publication_profiles():
        encoder = None
        for row in read_jsonl(inputs['publications.jsonl']):
            if row['publication_id'] not in publication_owner:
                continue
            if row['publication_type'] == 'who_trial_registration':
                html = Path(row['html_path'])
                p = html if html.is_absolute() else (config.config_path.parent / html).resolve()
                assert p.is_file(), 'Missing WHO evidence'
                actual = sha256_file(p)
                assert not row.get('html_sha256') or actual == row['html_sha256']
                html_hashes[str(p.relative_to(ROOT))] = actual
            profile = build_publication_profile(config, normalize_pubmed_year(row))
            assert profile['embedding_eligible'], 'Textless publication needs an explicit scope decision'
            for name, text in _publication_vector_texts(profile).items():
                if len(text.encode('utf-8')) <= 8192:
                    token_checks['safe_by_utf8_byte_upper_bound'] += 1
                else:
                    if encoder is None:
                        import tiktoken
                        encoder = tiktoken.get_encoding('cl100k_base')
                    n = len(encoder.encode(text))
                    if n > 8192:
                        raise ValueError(f'Additional oversized input: {profile["publication_id"]} {name} {n} tokens; not silently skipped')
                    token_checks['exactly_tokenized_long_inputs'] += 1
            publication_counts[profile['publication_type']] += 1
            publication_counts['with_pdf_mapping'] += bool(profile.get('local_pdf'))
            if sum(publication_counts[k] for k in ['pubmed_article', 'who_trial_registration']) % 20000 == 0:
                print('Prepared publication profiles:', dict(publication_counts), flush=True)
            yield profile
    stream_jsonl(output / 'publication_profiles.jsonl', publication_profiles())
    cache = ReviewCache()
    def study_profiles():
        for row in read_jsonl(inputs[options['retrieval_source']]):
            pids = retained_ids(row, excluded)
            if not pids:
                continue
            profiles = [entities[e] for e in row.get('study_entity_ids') or []]
            r = {**row, 'publication_ids': pids, 'publication_count': len(pids),
                 'pubmed_publication_count': sum(metadata[p]['publication_type'] == 'pubmed_article' for p in pids),
                 'who_publication_count': sum(metadata[p]['publication_type'] == 'who_trial_registration' for p in pids),
                 'study_entities': profiles}
            yield build_study_profile(config, r, cache)
    stream_jsonl(output / 'study_profiles.jsonl', study_profiles())
    stream_jsonl(output / 'benchmark_queries.jsonl', sorted(queries, key=lambda q:q['query_id']))
    summary = {'sample_name': config.sample.name, 'study_count': len(corpus_study_ids),
               'retrieval_study_count': len(corpus_study_ids), 'evaluation_study_count': len(queries),
               'query_count': len(queries), 'publication_count': len(publication_owner),
               'existing_study_query_count': counts['match_existing'], 'new_study_query_count': counts['create_new'],
               'embedding_eligible_publication_count': len(publication_owner), 'publication_counts': dict(publication_counts),
               'category_study_memberships': dict(Counter(c for q in queries for c in q['category_ids'])),
               'query_rule': options['query_rule'], 'pdf_required_for_eligibility': False}
    write_json(output / 'sample_summary.json', summary)
    write_json(output / 'exclusions.json', {'excluded_publications': excluded_records, 'study_impact': exclusion_impact,
        'evaluation_queries_removed': 0, 'evaluation_labels_changed': 0, 'canonical_sources_modified': False})
    write_json(output / 'evidence_sources.json', {'review_sha256': review_hashes, 'who_html_sha256': html_hashes})
    protocol = {'schema_version': 'cochrane-full-protocol-v1', 'status': 'prepared_not_launched',
        'query_count': len(queries), 'retrieval_studies': len(corpus_study_ids), 'retrieval_publications': len(publication_owner),
        'prompts': prompts, 'guidelines': False, 'main_steps': 48, 'comparison_steps': 8,
        'evaluation_workers': config.agent.evaluation_workers, 'full_text_owner': 'comparison',
        'masking': 'Each incoming publication is excluded by existing matcher retrieval/evidence interfaces; reference answers remain offline.',
        'metrics': 'Existing exact assignment/class-specific accuracy, linkage precision/recall/F1, declared utility, completion, failures, tools, tokens and timing. See methods qualifications.',
        'domain_analysis': 'Report overlapping MeSH groups and class/PDF/WHO coverage with explicit denominators.',
        'prior_exposure': 'Retain full-corpus application; identify previously exposed Cochrane studies before making untouched-subgroup claims.',
        'input_length_audit': dict(token_checks), 'embedding_calls': 0, 'model_calls': 0,
        'launch_blockers': ['Index not built', 'VM memory/concurrency and raw-capture preflight not completed', 'Full-corpus runtime/masking and prior-exposure audit required before launch']}
    write_json(output / 'protocol.json', protocol)
    outputs = ['publication_profiles.jsonl', 'study_profiles.jsonl', 'benchmark_queries.jsonl',
               'sample_summary.json', 'exclusions.json', 'evidence_sources.json', 'protocol.json']
    manifest = {'schema_version': 'cochrane-full-sample-manifest-v1', 'config_hash': config.config_hash,
        'dataset_name': 'cochrane', 'dataset_source': 'cochrane_stage07', 'input_files': input_hashes,
        'preparer_sha256': sha256_file(Path(__file__)), 'selected_study_ids': sorted(selected),
        'selected_query_publication_ids': sorted(q['query_publication_id'] for q in queries),
        'retrieval_study_ids': sorted(corpus_study_ids), 'outputs': {n:sha256_file(output/n) for n in outputs},
        'statistics': summary}
    write_json(manifest_path, manifest)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / 'configs/matcher.cochrane-full.toml'))
    args = parser.parse_args()
    prepare(args.config)

if __name__ == '__main__':
    main()
