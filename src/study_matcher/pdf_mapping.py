"""Versioned report-ID/PDF associations, without OCR or changing experiment inputs."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import re

from .io import canonical_json, read_json, read_jsonl, sha256_file, write_json, write_jsonl

SCHEMA = 'alessandro-pdf-mapping-v1'


def report_ids(source: Path):
    studies = read_json(source)
    if not isinstance(studies, list):
        raise ValueError('Expected the Alessandro study list')
    ids = set()
    for study in studies:
        for publication in study['publications']:
            rid = str(publication['report_id']).strip()
            if not re.fullmatch(r'[0-9]+', rid):
                raise ValueError('PDF mapping requires numeric report IDs, not paths or study labels')
            ids.add(rid)
    if not ids:
        raise ValueError('No source publications')
    return sorted(ids, key=lambda value: (int(value), value))


def inventory(store: Path):
    if not store.is_dir():
        raise FileNotFoundError('PDF drive/store is unavailable')
    result = {}
    for path in store.iterdir():
        if path.suffix.lower() != '.pdf':
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError('PDF store must contain regular files, not symlinks')
        stat = path.stat()
        result[path.name] = [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    if not result:
        raise ValueError('Empty PDF store; refusing to freeze a disconnected-drive snapshot')
    return result


def inspect_file(store: Path, rid: str, expected_stat):
    row = {'publication_id': f'bibliographic_report:{rid}', 'report_id': rid,
           'mapping_basis': 'exact_report_id_filename', 'status': 'missing',
           'text_quality': {'status': 'unknown', 'reason': 'No OCR or text-extraction audit performed'},
           'local_pdf': None}
    if expected_stat is None:
        return row
    path = store / f'{rid}.pdf'
    digest = hashlib.sha256()
    try:
        with path.open('rb') as stream:
            head = stream.read(5)
            digest.update(head)
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        stat = path.stat()
        actual = [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
        if actual != expected_stat:
            raise ValueError('PDF changed during hashing')
        row.update(status='available' if head == b'%PDF-' else 'invalid_pdf_header',
                   file_stat=actual, size_bytes=stat.st_size, sha256=digest.hexdigest(), relative_path=path.name,
                   verification='SHA-256 and PDF header only; document identity/completeness not globally adjudicated')
        if row['status'] == 'available':
            row['local_pdf'] = {'relative_path': path.name, 'size_bytes': stat.st_size, 'sha256': digest.hexdigest()}
    except (OSError, ValueError) as exc:
        row.update(status='io_error', error_type=type(exc).__name__)
    return row


def _resume_journal(path: Path):
    """Recover only the unfinished build journal, never edit a frozen artifact."""
    rows = {}
    if not path.exists():
        return rows
    good_end = 0
    unterminated = False
    with path.open('rb') as stream:
        while line := stream.readline():
            try:
                row = json.loads(line)
                rows[row['report_id']] = row
            except (ValueError, KeyError):
                if stream.read(1):
                    raise ValueError('Build journal damaged before its last line')
                break
            good_end = stream.tell()
            unterminated = not line.endswith(b'\n')
    if good_end != path.stat().st_size:
        with path.open('r+b') as stream:
            stream.truncate(good_end)
    elif unterminated:
        with path.open('ab') as stream:
            stream.write(b'\n')
    return rows


def build_pdf_mapping(source: Path, store: Path, output: Path, *, version: str,
                      sample_observations: Path | None = None, workers=4, progress=print):
    source, store, output = Path(source).resolve(), Path(store).resolve(), Path(output)
    if (output / 'manifest.json').exists():
        raise FileExistsError('Mapping already frozen; use a new version or validate the existing one')
    if not version or not 1 <= workers <= 8:
        raise ValueError('Invalid mapping version/workers')
    ids = report_ids(source)
    files = inventory(store)
    context = {'schema_version': SCHEMA, 'version': version, 'source_path': str(source),
               'source_sha256': sha256_file(source), 'pdf_store': str(store),
               'sample_observations_sha256': sha256_file(sample_observations) if sample_observations else None}
    output.mkdir(parents=True, exist_ok=True)
    ctx_path = output / 'build_context.json'
    if ctx_path.exists() and read_json(ctx_path) != context:
        raise ValueError('Unfinished build uses different source/store/observations; use another version')
    write_json(ctx_path, context)
    journal = output / 'build_progress.jsonl'
    cached = _resume_journal(journal)
    rows, pending = {}, []
    for rid in ids:
        row = cached.get(rid)
        expected = files.get(f'{rid}.pdf')
        if row and row['status'] != 'io_error' and row.get('file_stat') == expected:
            rows[rid] = row
        else:
            pending.append(rid)
    progress(f'{len(ids)} publication IDs; {len(files)} PDFs; reusing {len(rows)} unfinished-build records; hashing {len(pending)} remaining.')
    pool = ThreadPoolExecutor(max_workers=workers)
    futures = {pool.submit(inspect_file, store, rid, files.get(f'{rid}.pdf')): rid for rid in pending}
    try:
        with journal.open('a', encoding='utf-8') as stream:
            for number, future in enumerate(as_completed(futures), 1):
                rid = futures[future]
                row = future.result()
                rows[rid] = row
                stream.write(canonical_json(row) + '\n')
                stream.flush()
                if row['status'] == 'io_error':
                    os.fsync(stream.fileno())
                    raise RuntimeError('PDF reads failed; no mapping frozen. Check the drive and rerun to resume.')
                if number % 128 == 0:
                    os.fsync(stream.fileno())
                if number % 500 == 0 or number == len(pending):
                    progress(f'Hashed/recorded {len(rows)}/{len(ids)} publications', flush=True)
            os.fsync(stream.fileno())
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if inventory(store) != files or sha256_file(source) != context['source_sha256']:
        raise RuntimeError('Source/PDF inventory changed during build; not freezing. Rerun to resume.')
    if any(row['status'] == 'io_error' for row in rows.values()):
        raise RuntimeError('PDF reads failed; no completed mapping frozen. Reconnect/check drive, then resume.')
    observations = {}
    if sample_observations:
        audit = read_json(sample_observations)
        # Copies may have a different root; observations are transferred only
        # after the individual file SHA-256 matches below.
        for sample in audit['sample_checks']:
            if sample.get('sha256'):
                observations[sample['publication_id']] = sample
    for row in rows.values():
        sample = observations.get(row['publication_id'])
        if sample and row.get('sha256') == sample['sha256']:
            state = sample.get('tool_result', {}).get('status')
            if row['report_id'] in {'402', '10550'} and state == 'no_matching_text':
                row['text_quality'] = {'status': 'ocr_required_observed', 'basis': 'prior sample extraction and visual inspection',
                                       'source_audit_sha256': context['sample_observations_sha256']}
            elif state == 'evidence_found':
                row['text_quality'] = {'status': 'native_text_observed', 'basis': 'prior sample evidence-tool extraction',
                                       'source_audit_sha256': context['sample_observations_sha256']}
    ordered = [rows[rid] for rid in ids]
    mapping_path = output / 'publication_pdfs.jsonl'
    write_jsonl(mapping_path, ordered)
    mapped_names = {f'{rid}.pdf' for rid in ids}
    write_json(output / 'unmatched_files.json', sorted(set(files) - mapped_names))
    summary = {'source_publications': len(ids), 'store_pdf_files': len(files),
               'statuses': dict(Counter(row['status'] for row in ordered)),
               'mapped_bytes': sum(row.get('size_bytes', 0) for row in ordered if row['status'] == 'available'),
               'available_text_quality': dict(Counter(row['text_quality']['status'] for row in ordered if row['status'] == 'available')),
               'unmatched_pdf_files': len(set(files) - mapped_names)}
    manifest = {**context, 'created_at_utc': datetime.now(timezone.utc).isoformat(), 'status': 'complete',
                'summary': summary, 'builder_sha256': sha256_file(Path(__file__)),
                'files': {name: sha256_file(output / name) for name in ('publication_pdfs.jsonl', 'unmatched_files.json')},
                'policy': 'PDFs remain in the configured PDF store. Missing files remain explicit. No OCR, broad extraction audit, profile edits, label changes or embedding calls.'}
    write_json(output / 'manifest.json', manifest)
    write_json(output / 'freeze.json', {'manifest_sha256': sha256_file(output / 'manifest.json')})
    load_pdf_mapping(output)
    return manifest


def load_pdf_mapping(directory: Path):
    directory = Path(directory)
    if sha256_file(directory / 'manifest.json') != read_json(directory / 'freeze.json')['manifest_sha256']:
        raise ValueError('Frozen mapping manifest changed')
    manifest = read_json(directory / 'manifest.json')
    if manifest['schema_version'] != SCHEMA or manifest['status'] != 'complete':
        raise ValueError('Incomplete or unsupported mapping')
    for name, digest in manifest['files'].items():
        if Path(name).name != name or sha256_file(directory / name) != digest:
            raise ValueError('Mapping file hash mismatch')
    mapping = {}
    for row in read_jsonl(directory / 'publication_pdfs.jsonl'):
        if row['publication_id'] in mapping or row['publication_id'] != f"bibliographic_report:{row['report_id']}":
            raise ValueError('Duplicate or inconsistent PDF publication ID')
        if row['local_pdf']:
            relative = row['local_pdf']['relative_path']
            if relative != f"{row['report_id']}.pdf" or Path(relative).name != relative:
                raise ValueError('Invalid mapped PDF path')
        mapping[row['publication_id']] = row
    if len(mapping) != manifest['summary']['source_publications']:
        raise ValueError('Mapping publication coverage changed')
    return manifest, mapping


def mapped_profiles(profiles, mapping_directory: Path):
    """Return copies; preserve every other field, including embedding text/hash."""
    _, mapping = load_pdf_mapping(mapping_directory)
    result = []
    for original in profiles:
        row = dict(original)
        if row['publication_id'].startswith('bibliographic_report:'):
            if row['publication_id'] not in mapping:
                raise ValueError('Publication missing from the mapping source universe')
            local = mapping[row['publication_id']]['local_pdf']
            row['local_pdf'] = dict(local) if local else None
        result.append(row)
    return result
