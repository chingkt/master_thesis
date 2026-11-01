"""Version isolated-comparison packets with label-independent, alias-safe PDF excerpts."""
from copy import deepcopy
from collections import Counter
from pathlib import Path

from .io import canonical_json,read_json,read_jsonl,sha256_file,sha256_text,write_json,write_jsonl
from .comparison_dataset import load_comparison_dataset

QUESTION = 'Study identity evidence: participants population sample size intervention comparator randomization recruitment trial registration dates follow-up outcomes'


def visible_publications(packet):
    studies=[packet['candidate_study']] if 'candidate_study' in packet else packet['candidate_studies']
    return [packet['query_publication']]+[p for s in studies for p in s['publications']]


def packet_sources(row):
    inverse={alias:source for source,alias in row['provenance']['aliases'].items()}
    result={}
    for pub in visible_publications(row['input']):
        source=inverse[pub['publication_id']]
        if not source.startswith('bibliographic_report:'):
            raise ValueError('Expected a source publication alias')
        result[pub['publication_id']]=source
    return result


def enrich_row(row, results):
    new=deepcopy(row)
    evidence={}
    for alias,source in packet_sources(row).items():
        result=results[source]
        # Filesystem paths/hashes and original report IDs are audit-only, not task input.
        evidence[alias]=[{**{key:deepcopy(result[key]) for key in (
            'status','failure_reason','pages_examined','extraction_method','snippets') if key in result},
                          'publication_id':alias}]
    new['input']['targeted_full_text_evidence']=evidence
    new['packet_sha256']=sha256_text(canonical_json(new['input']))
    new['provenance']['fulltext_source_packet_sha256']=row['packet_sha256']
    return new


def prepare_dataset(source, output, results, context):
    manifest,splits=load_comparison_dataset(source)
    if output.exists():
        current,_=load_comparison_dataset(output)
        if current.get('fulltext_context')!=context:
            raise ValueError('Existing PDF evidence version differs; use a new output version')
        return current
    output.mkdir(parents=True)
    summary={}
    for split,rows in splits.items():
        changed=[enrich_row(r,results) for r in rows]
        write_jsonl(output/f'{split}.jsonl',changed)
        summary[split]={'studies':len(rows),'cases_with_snippets':sum(any(e.get('snippets') for es in r['input']['targeted_full_text_evidence'].values() for e in es) for r in changed),
                        'statuses':dict(Counter(e.get('status') for r in changed for es in r['input']['targeted_full_text_evidence'].values() for e in es))}
    # Keep all original mining/reference artifacts for provenance; only split packets change.
    import shutil
    for name in manifest['files']:
        if name not in {'train.jsonl','validation.jsonl'}:shutil.copyfile(source/name,output/name)
    result={**manifest,'source_dataset':str(source.resolve()),'source_dataset_manifest_sha256':sha256_file(source/'manifest.json'),
            'fulltext_context':context,'fulltext_summary':summary,
            'files':{name:sha256_file(output/name) for name in manifest['files']},
            'limitations':manifest.get('limitations',[])+['PDF excerpts are a fixed label-independent snapshot, not a replay of dynamic full-matcher tool choices. Historical split, candidates and labels retained.'],
            'new_embedding_calls':0}
    write_json(output/'manifest.json',result)
    load_comparison_dataset(output)
    return result
