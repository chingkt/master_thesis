"""Freeze the thesis's common ablation cohort using metadata, never model outcomes."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from study_matcher.io import read_json,read_jsonl,write_json,sha256_file


def select(queries, pdf_by_id, *, seed='cochrane-matched-ablations-2k-v1', per_stratum=500):
    if len({q['query_id'] for q in queries})!=len(queries) or len({q['source_study_id'] for q in queries})!=len(queries):
        raise ValueError('Unique queries/source studies required')
    groups=defaultdict(list)
    for query in queries:
        groups[(query['expected_decision'],bool(pdf_by_id[query['query_publication_id']]))].append(query)
    if len(groups)!=4:raise ValueError('Four reference-class/PDF strata required')
    selected=[];strata=[]
    positions={q['query_id']:i for i,q in enumerate(queries)}
    for (label,pdf),rows in sorted(groups.items()):
        if len(rows)<per_stratum:raise ValueError('A stratum is too small for the prespecified allocation')
        ordered=sorted(rows,key=lambda q:hashlib.sha256((seed+'\0'+q['query_id']).encode()).hexdigest())
        strata.append({'expected_decision':label,'incoming_pdf':pdf,'population':len(rows),'sample':per_stratum,
                       'inclusion_probability':per_stratum/len(rows),'inverse_probability_weight':len(rows)/per_stratum})
        selected.extend({'query_id':q['query_id'],'source_study_id':q['source_study_id'],
            'query_publication_id':q['query_publication_id'],'expected_decision':label,'incoming_pdf':pdf,
            'category_ids':q['category_ids'],'population_weight':len(rows)/per_stratum,
            'reference_query_position':positions[q['query_id']]} for q in ordered[:per_stratum])
    return {'seed':seed,'selection':'SHA-256 seeded ranking within four metadata strata; no seed search or outcome filtering',
            'strata':strata,'query_count':len(selected),'queries':sorted(selected,key=lambda q:q['reference_query_position'])}


def main():
    sample=ROOT/'.cache/study_matcher/samples/cochrane-mesh-full-v1'
    output=sample/'ablation_sample_v1.json'
    if output.exists():
        existing=read_json(output)
        for name,digest in existing['source_hashes'].items():
            if sha256_file(ROOT/name)!=digest:raise ValueError('Frozen ablation source changed')
        print('Frozen ablation sample already exists and source hashes verified');return
    queries=list(read_jsonl(sample/'benchmark_queries.jsonl'))
    cx=sqlite3.connect(f'file:{ROOT}/.cache/study_matcher/cochrane_runtime_preflight/corpus.sqlite3?mode=ro',uri=True)
    pdf={q['query_publication_id']:bool(cx.execute('SELECT json_extract(payload,?) FROM publications WHERE id=?',
         ('$.local_pdf.relative_path',q['query_publication_id'])).fetchone()[0]) for q in queries}
    cx.close();result=select(queries,pdf)
    primary=ROOT/'.cache/study_matcher/runs/cochrane-mesh-full-c2-c7-v1'
    if (primary/'raw_capture').exists() or (primary/'cases.sqlite3').exists():raise ValueError('Full benchmark already started')
    result.update(schema='cochrane-matched-ablation-sample-v1',frozen_utc=datetime.now(timezone.utc).isoformat(),
        source_hashes={str(p.relative_to(ROOT)):sha256_file(p) for p in [Path(__file__),sample/'benchmark_queries.jsonl',sample/'publication_profiles.jsonl',sample/'index_manifest.json']},
        weighting='For population estimates use each sampled item weight N_stratum/500; paired resampling is within strata. MeSH categories overlap.',
        full_reference_query_count=32403,full_reference_unstarted_when_frozen=True,
        caveat='Eight earlier infrastructure cases had already been inspected; their outcomes were not selection inputs, and the sample must not be resampled based on their membership.')
    pilots=set()
    for name in ['cochrane-full-c2-c7-pilot-v1','cochrane-full-concurrency-pilot-v1']:
        p=ROOT/'.cache/study_matcher/runs'/name
        if (p/'pilot_plan.json').exists():pilots.update(r['query']['query_id'] for r in read_json(p/'pilot_plan.json')['selection'])
        else:pilots.update(read_json(p/'plan.json')['query_ids'])
    result['previous_infrastructure_query_ids_in_sample']=sorted(pilots&{q['query_id'] for q in result['queries']})
    write_json(output,result)
    print(json.dumps({k:v for k,v in result.items() if k not in {'queries','source_hashes'}},indent=2))


if __name__=='__main__':main()
