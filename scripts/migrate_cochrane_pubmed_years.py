"""Refresh unstarted Cochrane evaluation artifacts after normalizing PubMed years."""
from contextlib import ExitStack
import fcntl
from itertools import zip_longest
import shutil
from threading import Event

from prepare_cochrane_full_evaluation import ROOT, normalize_pubmed_year, prepare
from study_matcher.config import load_config
from study_matcher.disk_backed_corpus import build_corpus
from study_matcher.io import read_json, read_jsonl, sha256_file, write_json
from study_matcher.vector_store import collection_name, create_qdrant_client, point_id, _publication_vector_texts
from audit_cochrane_full_readiness import main as audit_readiness
from freeze_cochrane_ablation_sample import main as freeze_ablation
from index_cochrane_full import MemoryGuard


def compare_samples(before, after):
    for filename in ('study_profiles.jsonl', 'exclusions.json', 'evidence_sources.json'):
        if sha256_file(before / filename) != sha256_file(after / filename):
            raise ValueError(f'Unexpected change in {filename}')
    changed_years = {}
    for old, new in zip_longest(read_jsonl(before / 'publication_profiles.jsonl'),
                                read_jsonl(after / 'publication_profiles.jsonl')):
        if old is None or new is None or normalize_pubmed_year(old) != new:
            raise ValueError('Publication differences exceed year normalization')
        if old != new:
            if _publication_vector_texts(old) != _publication_vector_texts(new):
                raise ValueError('Existing embeddings cannot be reused')
            changed_years[old['publication_id']] = new['year']
    old_queries, new_queries = (
        {row['source_study_id']: row for row in read_jsonl(sample / 'benchmark_queries.jsonl')}
        for sample in (before, after)
    )
    if old_queries.keys() != new_queries.keys():
        raise ValueError('Evaluation study cohort changed')
    changes = []
    identity_fields = {'query_id', 'query_publication_id', 'query_year'}
    for study_id, old in old_queries.items():
        new = new_queries[study_id]
        if any(old[key] != new[key] for key in old.keys() - identity_fields):
            raise ValueError('Reference labels or study metadata changed')
        if old['query_id'] != new['query_id']:
            changes.append({'study_id': study_id, 'old': old['query_id'], 'new': new['query_id']})
        if type(new['query_year']) is not int:
            raise ValueError('Noninteger prepared query year')
    return changed_years, changes


def update_payloads(config, baseline_index, years):
    with ExitStack() as stack:
        client = create_qdrant_client(config)
        stack.callback(client.close)
        name = collection_name(config)
        collection = client.get_collection(name)
        if collection.points_count != baseline_index['qdrant_points_count'] or (
            (collection.config.metadata or {}).get('streaming_job_fingerprint') != baseline_index['job_fingerprint']
        ):
            raise ValueError('Live collection differs from its manifest')
        ids = [point_id(pid) for pid in years]
        before = {str(p.id): p for p in client.retrieve(name, ids=ids, with_vectors=True, with_payload=True)}
        if before.keys() != set(ids):
            raise ValueError('Year correction includes missing index points')
        for pid, year in years.items():
            point = before[point_id(pid)]
            if point.payload['publication_id'] != pid or str(point.payload['year']) != str(year):
                raise ValueError('Existing index year disagrees with source')
        for year in sorted(set(years.values())):
            client.set_payload(name, payload={'year': year},
                               points=[point_id(pid) for pid, value in years.items() if value == year], wait=True)
        for point in client.retrieve(name, ids=ids, with_vectors=True, with_payload=True):
            prior = before.pop(str(point.id))
            if point.vector != prior.vector or point.payload != {
                **prior.payload, 'year': years[prior.payload['publication_id']]
            } or type(point.payload['year']) is not int:
                raise ValueError('Unexpected change in updated index point')
        if before:
            raise ValueError('Missing updated index points')


def main():
    config = load_config(ROOT / 'configs/matcher.cochrane-full.toml')
    run = config.runs_dir / 'cochrane-mesh-full-c2-c7-v1'
    workspace = config.paths.work_dir / 'cochrane_year_normalization'
    archive = workspace / 'original_sample'
    staged = workspace / 'prepared'
    runtime = config.paths.work_dir / 'cochrane_runtime_preflight'
    database = runtime / 'corpus.sqlite3'
    staged_db = workspace / 'corpus.sqlite3'
    workspace.mkdir(parents=True, exist_ok=True)
    with (run / 'execution.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any((run / name).exists() for name in ('cases.sqlite3', 'raw_capture')):
            raise ValueError('Production evaluation already started')
        if (workspace / 'completed.json').exists():
            print('Year normalization already applied')
            return
        if not archive.exists():
            # Preserve the original immutable files so the migration can be retried.
            temporary = workspace / 'backup-in-progress'
            temporary.mkdir(exist_ok=True)
            for path in config.sample_dir.iterdir():
                target = temporary / path.name
                if path.is_file() and not target.exists():
                    target.hardlink_to(path)
            temporary.rename(archive)
        prepare(config.config_path, output_dir=staged)
        years, query_changes = compare_samples(archive, staged)
        if (len(years), len(query_changes)) != (57, 4):
            raise ValueError('Correction does not match the audited scope')
        pilot = read_json(config.runs_dir / 'cochrane-full-c2-c7-pilot-v1' / 'pilot_plan.json')
        concurrent = read_json(config.runs_dir / 'cochrane-full-concurrency-pilot-v1' / 'plan.json')
        original_queries = {
            row['query_id']: row for row in read_jsonl(archive / 'benchmark_queries.jsonl')
        }
        corrected_queries = {
            row['query_id']: row for row in read_jsonl(staged / 'benchmark_queries.jsonl')
        }
        pilot_ids = [entry['query']['query_id'] for entry in pilot['selection']] + concurrent['query_ids']
        if any(corrected_queries.get(qid) != original_queries[qid] for qid in pilot_ids):
            raise ValueError('Correction changes a prior pilot query')
        guard = MemoryGuard(workspace, Event())
        try:
            guard.start()
            build_corpus(staged, staged_db, guard.check)
        finally:
            guard.close()
        index = read_json(archive / 'index_manifest.json')
        update_payloads(config, index, years)
        receipt = {'normalized_years': years, 'changed_queries': query_changes,
                   'embedding_calls': 0, 'vectors_verified_unchanged': len(years) * 5,
                   'pilot_query_rows_preserved': len(pilot_ids),
                   'original_sample_manifest_sha256': sha256_file(archive / 'manifest.json')}
        write_json(staged / 'index_manifest.json', {**index, 'publication_year_normalization': receipt})
        # Install via sibling hard links and atomic renames. Existing readers keep
        # their open file handles. Re-running after interruption uses the archive.
        for path in [*staged.iterdir(), staged_db]:
            if not path.is_file():
                continue
            target = database if path == staged_db else config.sample_dir / path.name
            temp = target.with_name('.year-normalization-' + target.name)
            temp.unlink(missing_ok=True)
            temp.hardlink_to(path)
            temp.replace(target)
        ablation = config.sample_dir / 'ablation_sample_v1.json'
        ablation.unlink(missing_ok=True)
        freeze_ablation()
        old = read_json(archive / ablation.name)
        new = read_json(ablation)
        old_studies = {row['source_study_id'] for row in old['queries']}
        new_studies = {row['source_study_id'] for row in new['queries']}
        receipt['ablation_studies_replaced'] = len(old_studies - new_studies)
        plan = run / 'plan.json'
        if plan.exists() and not (workspace / 'original_plan.json').exists():
            shutil.copy2(plan, workspace / 'original_plan.json')
        plan.unlink(missing_ok=True)
        audit_readiness()
        write_json(workspace / 'completed.json', receipt)
        print(f'Corrected {len(years)} years and {len(query_changes)} queries. Refresh the production plan in plan-only mode.')


if __name__ == '__main__':
    main()
