"""Recompute scope/PDF counts from saved Cochrane data. No indexing or model calls."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from study_matcher.dataset import latest_pubmed_publication


def read_rows(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def audit():
    base = ROOT / '.cache/reproducible_pipeline/07_final'
    pubs = {r['publication_id']: {k:r.get(k) for k in
        ['publication_id','publication_type','pmid','year']}
        for r in read_rows(base/'publications.jsonl')}
    files = {r['publication_id'] for r in read_rows(base/'publication_files.jsonl')
             if r.get('verification_status') == 'verified'}
    rows = list(read_rows(base/'selected_evaluation_dataset.jsonl'))
    counts = Counter()
    for row in rows:
        records = [pubs[p] for p in row['publication_ids']]
        query = latest_pubmed_publication(records)
        companions = [p for p in records if p['publication_id'] != query['publication_id']]
        query_pdf = query['publication_id'] in files
        counts['studies'] += 1
        counts['publications'] += len(records)
        counts['existing_queries'] += bool(companions)
        counts['new_queries'] += not companions
        counts['query_has_mapped_pdf'] += query_pdf
        counts['study_has_any_mapped_pdf'] += any(p['publication_id'] in files for p in records)
        counts['all_pubmed_records_have_mapped_pdfs'] += all(p['publication_id'] in files
            for p in records if p['publication_type'] == 'pubmed_article')
        if companions:
            companion_pdf = any(p['publication_id'] in files for p in companions)
            counts['existing_query_has_mapped_pdf'] += query_pdf
            counts['existing_has_companion_mapped_pdf'] += companion_pdf
            counts['existing_query_and_companion_have_mapped_pdf'] += query_pdf and companion_pdf
            counts['existing_only_companion_is_who_record'] += all(
                p['publication_type'] == 'who_trial_registration' for p in companions)
        else:
            counts['new_query_has_mapped_pdf'] += query_pdf
    selected = {p for row in rows for p in row['publication_ids']}
    counts['selected_mapped_pdfs'] = len(selected & files)
    summary = json.loads((base/'run_summary.json').read_text())['final']['selected_evaluation']
    assert counts['studies'] == summary['study_count'] == 32403
    assert counts['publications'] == summary['unique_publication_count'] == 49871
    assert counts['existing_queries'] == summary['studies_with_more_than_one_publication'] == 7771
    assert counts['new_queries'] == summary['studies_with_one_publication'] == 24632
    assert counts['selected_mapped_pdfs'] == summary['downloaded_pdf_publication_count'] == 4392
    historical = ROOT / '.cache/data_pipeline_statistics/summary.json'
    old = json.loads(historical.read_text())['details']['dataset_cross_checks']['final_selected_included_dataset']
    sources = [base/name for name in ['run_summary.json','selected_evaluation_dataset.jsonl',
        'publications.jsonl','publication_files.jsonl']] + [historical]
    return {'date':'2026-11-15',
        'purpose':'Offline corpus-scope investigation, not a frozen evaluation protocol or new run.',
        'current_selected_counts':dict(counts),
        'primary_query_rule_audited':'Existing latest_pubmed_publication: latest known year then numeric PMID; one incoming PubMed publication per selected study.',
        'pdf_scope':'Mapped structurally verified PDFs in saved publication_files.jsonl; files were not re-opened or checked for current store availability.',
        'old_selected_counts':{k:old[k] for k in ['record_count','study_count','studies_with_more_than_one_publication','ground_truth_membership_rows']},
        'old_selected_access_counts':{k:old['summary_from_file'][k] for k in ['public_no_key_pdf_count','openalex_content_pdf_count','source_selected_record_count']},
        'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}


if __name__ == '__main__':
    report = audit()
    output = ROOT / 'thesis/evidence/cochrane_scope_audit_2026-11-15.json'
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['current_selected_counts'],indent=2))
