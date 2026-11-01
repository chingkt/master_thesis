import json

import pytest

from study_matcher.io import read_json, sha256_file, write_json
from study_matcher.pdf_mapping import (
    _resume_journal, build_pdf_mapping, inventory, load_pdf_mapping, mapped_profiles, report_ids,
)


def fixture(tmp_path):
    source = tmp_path / 'studies.json'
    write_json(source, [{'publications': [{'report_id': i} for i in [1, 2, 3, 1]]}])
    store = tmp_path / 'pdfs'
    store.mkdir()
    (store / '1.pdf').write_bytes(b'%PDF-1.7\nexample')
    (store / '2.pdf').write_bytes(b'not a pdf')
    (store / '99.pdf').write_bytes(b'%PDF-unmatched')
    return source, store, tmp_path / 'mapping'


def build(source, store, output, **kwargs):
    return build_pdf_mapping(source, store, output, version='v1', progress=lambda *a, **k: None, **kwargs)


def test_mapping_coverage_checksums_and_profile_nonmutation(tmp_path):
    source, store, output = fixture(tmp_path)
    manifest = build(source, store, output)
    assert manifest['summary']['statuses'] == {'available': 1, 'invalid_pdf_header': 1, 'missing': 1}
    assert manifest['summary']['unmatched_pdf_files'] == 1
    _, rows = load_pdf_mapping(output)
    assert rows['bibliographic_report:1']['sha256'] == sha256_file(store / '1.pdf')
    assert rows['bibliographic_report:1']['text_quality']['status'] == 'unknown'
    assert rows['bibliographic_report:2']['local_pdf'] is None
    profiles = [{'publication_id': 'bibliographic_report:1', 'local_pdf': None,
                 'embedding_text': 'preserve this', 'embedding_text_sha256': 'unchanged'},
                {'publication_id': 'bibliographic_report:3', 'local_pdf': None}]
    result = mapped_profiles(profiles, output)
    assert profiles[0]['local_pdf'] is None
    assert result[0]['local_pdf']['relative_path'] == '1.pdf'
    assert {k: v for k, v in result[0].items() if k != 'local_pdf'} == {
        k: v for k, v in profiles[0].items() if k != 'local_pdf'}
    assert result[1]['local_pdf'] is None
    with pytest.raises(FileExistsError):
        build(source, store, output)
    # Local validation works even with the PDF drive absent.
    store.rename(tmp_path / 'disconnected')
    load_pdf_mapping(output)
    with (output / 'publication_pdfs.jsonl').open('a') as stream:
        stream.write('{}\n')
    with pytest.raises(ValueError, match='hash mismatch'):
        load_pdf_mapping(output)


def test_resume_recovers_torn_final_line_but_rejects_middle_corruption(tmp_path):
    journal = tmp_path / 'progress.jsonl'
    journal.write_text('{"report_id":"1"}\n{"report_id":')
    assert list(_resume_journal(journal)) == ['1']
    assert journal.read_text() == '{"report_id":"1"}\n'
    journal.write_text('broken\n{"report_id":"2"}\n')
    with pytest.raises(ValueError, match='before its last line'):
        _resume_journal(journal)


def test_resume_valid_unterminated_line_is_safe_to_append(tmp_path):
    journal = tmp_path / 'progress.jsonl'
    journal.write_text('{"report_id":"1"}')
    _resume_journal(journal)
    with journal.open('a') as stream:
        stream.write('{"report_id":"2"}\n')
    assert list(_resume_journal(journal)) == ['1', '2']


def test_reject_empty_store_symlinks_and_unsafe_source_ids(tmp_path):
    source, store, output = fixture(tmp_path)
    empty = tmp_path / 'empty'
    empty.mkdir()
    with pytest.raises(ValueError, match='Empty'):
        build(source, empty, output)
    (store / '4.pdf').symlink_to(store / '1.pdf')
    with pytest.raises(ValueError, match='symlinks'):
        inventory(store)
    write_json(source, [{'publications': [{'report_id': '../bad'}]}])
    with pytest.raises(ValueError, match='numeric'):
        report_ids(source)


def test_observations_require_matching_pdf_hash(tmp_path):
    source, store, output = fixture(tmp_path)
    audit = tmp_path / 'audit.json'
    write_json(audit, {'pdf_store': str(store), 'sample_checks': [{
        'publication_id': 'bibliographic_report:1', 'sha256': 'different',
        'tool_result': {'status': 'evidence_found'}}]})
    build(source, store, output, sample_observations=audit)
    assert load_pdf_mapping(output)[1]['bibliographic_report:1']['text_quality']['status'] == 'unknown'
    audit_data = read_json(audit)
    audit_data['sample_checks'][0]['sha256'] = sha256_file(store / '1.pdf')
    write_json(audit, audit_data)
    build(source, store, tmp_path / 'matching', sample_observations=audit)
    assert load_pdf_mapping(tmp_path / 'matching')[1]['bibliographic_report:1']['text_quality']['status'] == 'native_text_observed'


def test_failed_build_resumes_without_reading_completed_files(tmp_path, monkeypatch):
    import study_matcher.pdf_mapping as module
    source, store, output = fixture(tmp_path)
    original = module.inspect_file
    calls = []

    def fail_one(root, rid, expected):
        if rid == '2':
            return {'report_id': rid, 'status': 'io_error'}
        return original(root, rid, expected)

    monkeypatch.setattr(module, 'inspect_file', fail_one)
    with pytest.raises(RuntimeError, match='reads failed'):
        build(source, store, output)
    assert not (output / 'manifest.json').exists()
    completed = {row['report_id'] for row in _resume_journal(output / 'build_progress.jsonl').values()
                 if row['status'] != 'io_error'}

    def record(root, rid, expected):
        calls.append(rid)
        return original(root, rid, expected)

    monkeypatch.setattr(module, 'inspect_file', record)
    build(source, store, output)
    assert '2' in calls
    assert not completed.intersection(calls)
    assert completed.union(calls) == {'1', '2', '3'}


def test_changed_source_cannot_resume_old_build(tmp_path, monkeypatch):
    import study_matcher.pdf_mapping as module
    source, store, output = fixture(tmp_path)
    monkeypatch.setattr(module, 'inspect_file', lambda root, rid, expected: {'report_id': rid, 'status': 'io_error'})
    with pytest.raises(RuntimeError):
        build(source, store, output)
    write_json(source, [{'publications': [{'report_id': 4}]}])
    with pytest.raises(ValueError, match='different source'):
        build(source, store, output)


def test_observations_can_follow_identical_copies_to_new_root(tmp_path):
    source, store, output = fixture(tmp_path)
    audit = tmp_path / 'external-audit.json'
    write_json(audit, {'pdf_store': '/old/external/drive', 'sample_checks': [{
        'publication_id':'bibliographic_report:1', 'sha256':sha256_file(store/'1.pdf'),
        'tool_result':{'status':'evidence_found'}}]})
    build(source, store, output, sample_observations=audit)
    assert load_pdf_mapping(output)[1]['bibliographic_report:1']['text_quality']['status'] == 'native_text_observed'
