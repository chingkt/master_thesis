"""Preparation and read-only preflight for seed/C6 versus Gemma-C8/C6.

No optimization, embedding requests, index writes, or matcher evaluations occur
in this module. Historical failure labels are selection metadata, not new scores.
"""
from collections import Counter
from pathlib import Path
import json

from .config import load_config
from .io import read_json, read_jsonl, sha256_file, sha256_text, write_json, write_text
from .pdf_mapping import load_pdf_mapping, mapped_profiles
from .vector_store import StudyVectorStore, collection_name, create_qdrant_client
from .aspects import ASPECTS, GENERAL_VECTOR_NAME, aspect_embedding_text
from .full_text_contract import append_guidance, MANAGER_FULL_TEXT_GUIDANCE, VERIFIER_FULL_TEXT_GUIDANCE

ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG = ROOT/'matcher.alessandro-main-broad-sol-c6-fulltext.toml'
CONFIG = ROOT/'matcher.alessandro-frozen-c8-c6-sweep2000.toml'
SOURCE = ROOT/'.cache/study_matcher/samples/alessandro-seed-sweep-2k-v1'
SAMPLE = ROOT/'.cache/study_matcher/samples/alessandro-seed-sweep-2k-pdfs-v1'
MAPPING = ROOT/'.cache/study_matcher/pdf_mappings/alessandro-local-pdfs-v1'
GEPA = ROOT/'.cache/study_matcher/prompt_optimization/runs/main-broad-c6-fulltext-boundary-guard-20261104-v1'
DATASET = ROOT/'.cache/study_matcher/prompt_optimization/datasets/alessandro-main-broad-sol-c6-fulltext-1k-v1'
SWEEP = ROOT/'.cache/study_matcher/runs/alessandro-pairwise-sweep2000-v1'
EXPERIMENT = ROOT/'.cache/study_matcher/frozen_pair_evaluations/main-gemma-c8-c6-fulltext-sweep2000-audit-v2'
FROZEN = ROOT/'prompts/study_matcher/frozen/main_gemma_boundary_c8_fulltext_v1.txt'
BASELINE = ROOT/'prompts/study_matcher/frozen/main_broad_fulltext_baseline_v1.txt'
COMPARISON = ROOT/'prompts/study_matcher/frozen/comparison_binary_broad_sol_c6_fulltext_v1.txt'
EXPERIMENT_ID = EXPERIMENT.name
RUN_IDS = {arm: EXPERIMENT_ID+'-'+arm for arm in ['baseline','c8']}


class StoredOnly:
    def embed_documents(self, texts):
        raise RuntimeError('Missing stored vectors; all paid embedding calls are blocked')

    def embed_query(self, text):
        raise RuntimeError('Missing stored query vector; all paid embedding calls are blocked')


def checked_rows(path, key):
    rows = list(read_jsonl(path))
    if len({r[key] for r in rows}) != len(rows):
        raise ValueError(f'Duplicate {key} in {path}')
    return rows


def partition_queries(queries, train, validation, diagnoses):
    """Pure membership checks; refuse silently dropping any source failure."""
    by_id = {r['query_id']:r for r in queries}
    if len(by_id)!=len(queries) or len({r['source_study_id'] for r in queries})!=len(queries):
        raise ValueError('Expected unique query and source-study IDs')
    groups = {name:{r['query_id'] for r in rows} for name,rows in [('train',train),('validation',validation)]}
    if len(groups['train'])!=len(train) or len(groups['validation'])!=len(validation) or groups['train'] & groups['validation']:
        raise ValueError('Duplicate or overlapping optimization query IDs')
    for rows in [train,validation]:
        for r in rows:
            if r['query_id'] not in by_id or r != by_id[r['query_id']]:
                raise ValueError('Optimization query differs from the source sweep')
    if {r['source_study_id'] for r in train} & {r['source_study_id'] for r in validation}:
        raise ValueError('Optimization source studies overlap')
    diagnostic = {r['query_id']:r for r in diagnoses}
    if len(diagnostic)!=len(diagnoses) or set(diagnostic)!=set(by_id):
        raise ValueError('Historical diagnoses do not cover the exact source sweep')
    failures = {q for q,r in diagnostic.items() if r['outcome']!='correct'}
    if not failures <= groups['train'] | groups['validation']:
        raise ValueError('A historical failure was omitted from the rebuilt dataset')
    groups['remaining'] = set(by_id) - groups['train'] - groups['validation']
    groups['all'] = set(by_id)
    groups['historical_failures'] = failures
    groups['historical_successes'] = set(by_id)-failures
    return {'groups':{k:sorted(v) for k,v in groups.items()},
        'composition':{k:{'queries':len(v),'historical_failures':len(v & failures),
            'labels':dict(Counter(by_id[q]['expected_decision'] for q in v)),
            'historical_failure_categories':dict(Counter(diagnostic[q]['primary_cause'] for q in v & failures))}
            for k,v in groups.items()}}


def write_immutable(path, text):
    if path.exists():
        if path.read_text()!=text:
            raise ValueError(f'Preserve the existing artifact; contents differ: {path}')
    else:
        write_text(path,text)


def prepare():
    summary = read_json(GEPA/'optimization_summary.json')
    if summary['status']!='completed' or summary['best_prompt_sha256']!=sha256_file(GEPA/'best_prompt.txt'):
        raise ValueError('Completed C8 source/hash check failed')
    candidates=read_json(GEPA/'gepa/candidates.json')
    if candidates[8]['manager']!=(GEPA/'best_prompt.txt').read_text():
        raise ValueError('Selected prompt is not candidate C8 from the guarded Gemma run')
    if (GEPA/'seed_prompt.txt').read_bytes()!=BASELINE.read_bytes() or (GEPA/'best_comparison_prompt.txt').read_bytes()!=COMPARISON.read_bytes():
        raise ValueError('Seed or fixed C6 differs from the measured run')
    write_immutable(FROZEN,(GEPA/'best_prompt.txt').read_text())
    freeze={'sha256':sha256_file(FROZEN),'source_run':str(GEPA),'source_candidate':'C8','source_iteration':149,
        'source_summary_sha256':sha256_file(GEPA/'optimization_summary.json'),
        'comparison_sha256':sha256_file(COMPARISON),
        'selection_validation_accuracy':.77,'selection_validation_utility':.700,
        'policy':'Exact measured prompt, no rewriting, cleaning, or additional optimization.'}
    write_immutable(FROZEN.with_suffix('.json'),json.dumps(freeze,indent=2,sort_keys=True)+'\n')
    mapping,_=load_pdf_mapping(MAPPING)
    original=checked_rows(SOURCE/'publication_profiles.jsonl','publication_id')
    linked=checked_rows(SAMPLE/'publication_profiles.jsonl','publication_id')
    if linked!=mapped_profiles(original,MAPPING):
        raise ValueError('PDF-linked profiles differ from the frozen mapping overlay')
    for name in ['benchmark_queries.jsonl','study_profiles.jsonl','index_manifest.json']:
        if sha256_file(SOURCE/name)!=sha256_file(SAMPLE/name):
            raise ValueError(f'PDF overlay changed non-PDF input: {name}')
    queries=checked_rows(SOURCE/'benchmark_queries.jsonl','query_id')
    train=checked_rows(DATASET/'train/benchmark_queries.jsonl','query_id')
    validation=checked_rows(DATASET/'validation/benchmark_queries.jsonl','query_id')
    diagnoses=checked_rows(SWEEP/'diagnostic_cases.jsonl','query_id')
    lineage=partition_queries(queries,train,validation,diagnoses)
    expected={'all':(2000,316),'train':(800,253),'validation':(200,63),'remaining':(1000,0)}
    for group,(n,f) in expected.items():
        c=lineage['composition'][group]
        if (c['queries'],c['historical_failures'])!=(n,f):
            raise ValueError(f'Unexpected lineage counts: {group}: {c}')
    # Corpus and PDF overlay must also match the exact GEPA task-visible data.
    for split in ['train','validation']:
        for name in ['publication_profiles.jsonl','study_profiles.jsonl']:
            if sha256_file(DATASET/split/name)!=sha256_file(SAMPLE/name):
                raise ValueError(f'{split} optimization corpus differs from evaluation corpus: {name}')
    config_text=BASE_CONFIG.read_text().replace('name = "alessandro-seed-sweep-2k-v1"',
        'name = "alessandro-seed-sweep-2k-pdfs-v1"',1)
    config_text=config_text.replace('# Versioned full-text main-agent experiment; launch only through run_main_broad_fulltext.py.',
        '# Frozen seed/C6 versus Gemma-C8/C6 full-matcher evaluation; use evaluate_main_c8_c6.py.')
    write_immutable(CONFIG,config_text)
    config=load_config(CONFIG)
    base=load_config(BASE_CONFIG)
    if (config.agent,config.retrieval,config.evidence)!=(base.agent,base.retrieval,base.evidence):
        raise ValueError('Task settings changed from C8 optimization')
    if config.agent.provider!='openai_compatible' or 'gemma' not in config.agent.model.lower() or not config.evidence.full_text_enabled:
        raise ValueError('Expected Gemma task execution and full text ON')
    if append_guidance(FROZEN.read_text(),MANAGER_FULL_TEXT_GUIDANCE)!=FROZEN.read_text():
        raise ValueError('Runtime would append new full-text guidance to C8')
    if append_guidance(COMPARISON.read_text(),VERIFIER_FULL_TEXT_GUIDANCE)!=COMPARISON.read_text():
        raise ValueError('Runtime would append new guidance to fixed C6')
    bypub={p['publication_id']:p for p in linked}
    paths=[BASE_CONFIG,CONFIG,FROZEN,FROZEN.with_suffix('.json'),BASELINE,COMPARISON,
        GEPA/'optimization_summary.json',DATASET/'manifest.json',SWEEP/'diagnostic_cases.jsonl',
        MAPPING/'manifest.json',MAPPING/'freeze.json',SAMPLE/'manifest.json']
    paths += [directory/name for directory in [SOURCE,SAMPLE] for name in
        ['benchmark_queries.jsonl','publication_profiles.jsonl','study_profiles.jsonl','index_manifest.json']]
    paths += [DATASET/s/'benchmark_queries.jsonl' for s in ['train','validation']]
    paths += list(Path(__file__).parent.glob('*.py'))+[ROOT/'scripts/evaluate_main_c8_c6.py']
    plan={'schema_version':'frozen-main-c8-c6-sweep2000-audit-v2','experiment_id':EXPERIMENT_ID,
        'capture_policy':'matcher-raw-capture-v1; full nonstreaming SDK HTTP exchanges, model/tool calls, fsynced case receipts; secret redaction only',
        'config_hash':config.config_hash,'run_ids':RUN_IDS,'lineage':lineage,
        'query_count_per_arm':2000,'total_matcher_evaluations':4000,
        'prompts':{'baseline_main':sha256_file(BASELINE),'challenger_main':sha256_file(FROZEN),'fixed_comparison':sha256_file(COMPARISON)},
        'sample':str(SAMPLE),'collection_name':collection_name(config),
        'pdf_mapping':str(MAPPING),'pdf_store':mapping['pdf_store'],
        'pdf_coverage':{'publication_profiles':len(linked),'mapped_publications':sum(bool(p.get('local_pdf')) for p in linked),
            'mapped_queries':sum(bool(bypub[q['query_publication_id']].get('local_pdf')) for q in queries)},
        'input_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in sorted(set(paths))},
        'scope':'Full reused Alessandro sweep; 800 train + 200 selection-validation + 1000 other historically successful queries. Not an independent test.',
        'paid_calls':'All paid embedding calls blocked; no analyst, reflector, GEPA, or OpenRouter client created.'}
    write_immutable(EXPERIMENT/'plan.json',json.dumps(plan,indent=2,sort_keys=True)+'\n')
    version={'baseline_run':RUN_IDS['baseline'],'challenger_run':RUN_IDS['c8'],
        'baseline_config_hash':config.config_hash,'challenger_config_hash':config.config_hash,
        'summary':'Baseline is the original full-text main-agent seed with frozen binary comparison C6. '
        'Challenger changes only the main-agent prompt to exact guarded-Gemma C8 (iteration 149). '
        'C8 emphasizes reviewing lower-ranked plausible candidates, coverage checks before create_new and targeted searches '
        'to resolve missing evidence. Comparison C6, Gemma model, full-text tools, corpus and all task budgets are identical. '
        'No analyst or reflector is used. Report all 2000 queries and the disjoint 800/200/1000 development strata; '
        'all 316 historical failures belong to the optimization 1000, so the remaining 1000 are historically successful controls.'}
    write_immutable(EXPERIMENT/'version_summary.json',json.dumps(version,indent=2,sort_keys=True)+'\n')
    return config,plan


def validate_plan():
    plan=read_json(EXPERIMENT/'plan.json')
    config=load_config(CONFIG)
    if plan['config_hash']!=config.config_hash:
        raise ValueError('Prepared model/configuration changed')
    for name,digest in plan['input_sha256'].items():
        if sha256_file(ROOT/name)!=digest:
            raise ValueError(f'Prepared source/input changed; do not mix executions: {name}')
    version=read_json(EXPERIMENT/'version_summary.json')
    if version['baseline_run']!=RUN_IDS['baseline'] or version['challenger_run']!=RUN_IDS['c8'] or any(
        version[k]!=config.config_hash for k in ['baseline_config_hash','challenger_config_hash']):
        raise ValueError('Comparison summary identities changed')
    return config,plan


def preflight(config,plan,*,output=None):
    """Check all point IDs/payload hashes, PDF access and search masking; read only."""
    import os
    import httpx
    from .evidence import read_full_text_evidence
    key=os.environ.get(config.agent.api_key_env,'').strip()
    if not key:raise ValueError('Gemma credential missing')
    r=httpx.get(config.agent.base_url.rstrip('/')+'/models',headers={'Authorization':'Bearer '+key},timeout=20)
    r.raise_for_status()
    if config.agent.model not in {m['id'] for m in r.json()['data']}:
        raise ValueError('Configured Gemma model is unavailable')
    client=create_qdrant_client(config)
    try:
        store=StudyVectorStore(config,qdrant_client=client,embedding_client=StoredOnly())
        manifest=read_json(SAMPLE/'index_manifest.json')
        if store.collection_name!=manifest['collection_name']:raise ValueError('Unexpected retrieval collection')
        info=client.get_collection(store.collection_name)
        if info.points_count!=manifest['qdrant_points_count']:raise ValueError('Qdrant point count changed')
        vectors=info.config.params.vectors
        for name in [GENERAL_VECTOR_NAME,*ASPECTS]:
            if name not in vectors or vectors[name].size!=config.embedding.dimensions:
                raise ValueError('Stored vector schema mismatch')
        publications=checked_rows(SAMPLE/'publication_profiles.jsonl','publication_id')
        studies=checked_rows(SAMPLE/'study_profiles.jsonl','study_id')
        bypub={p['publication_id']:p for p in publications}
        study_for={pid:s['study_id'] for s in studies for pid in s['publication_ids']}
        payloads=store.publication_payloads(list(bypub))
        eligible=[p for p in publications if p.get('embedding_eligible')]
        for p in eligible:
            saved=payloads.get(p['publication_id'],{})
            if saved.get('study_id')!=study_for[p['publication_id']] or saved.get('embedding_text_sha256')!=p['embedding_text_sha256']:
                raise ValueError('Missing/stale stored publication vector payload')
            for aspect in ASPECTS:
                if saved.get('aspect_embedding_text_sha256',{}).get(aspect)!=sha256_text(aspect_embedding_text(p,aspect)):
                    raise ValueError('Missing/stale stored aspect vector payload')
        # Every mapped file must remain readable and match its recorded size/header.
        pdf_count=0
        for p in publications:
            local=p.get('local_pdf')
            if not local:continue
            path=config.paths.pdf_store_dir/local['relative_path']
            if path.stat().st_size!=local['size_bytes']:
                raise ValueError(f'PDF size changed: {path.name}')
            with path.open('rb') as f:
                if f.read(5)!=b'%PDF-':raise ValueError(f'PDF header changed: {path.name}')
            pdf_count+=1
        query_by_id={q['query_id']:q for q in read_jsonl(SAMPLE/'benchmark_queries.jsonl')}
        examples=[]
        for group in ['train','validation','remaining']:
            q=next(query_by_id[qid] for qid in plan['lineage']['groups'][group] if bypub[query_by_id[qid]['query_publication_id']].get('local_pdf'))
            examples.append(q)
        store.configure_profiles(bypub,{s['study_id']:s for s in studies})
        searches=[]
        pdf_checks=[]
        for q in examples:
            p=bypub[q['query_publication_id']]
            hits=store.search_enabled_routes(p,top_k=2)
            if p['publication_id'] in {h['publication_id'] for rows in hits.values() for s in rows for h in s.get('publication_hits',[])}:
                raise ValueError('Search results leaked the incoming publication')
            searches.append({'query_id':q['query_id'],'routes':{k:len(v) for k,v in hits.items()}})
            evidence=read_full_text_evidence(config,p,question='What were the study participants, intervention and sample size?')
            if evidence['status'] not in {'evidence_found','no_matching_text'}:
                raise ValueError(f'Native PDF extraction unavailable for preflight: {evidence}')
            pdf_checks.append({'query_id':q['query_id'],'status':evidence['status'],'snippets':len(evidence['snippets'])})
        receipt={'gemma_models_http_status':r.status_code,'gemma_model':config.agent.model,
            'collection_name':store.collection_name,'checked_publication_payloads':len(eligible),
            'points':info.points_count,'named_vector_dimensions':config.embedding.dimensions,
            'readable_mapped_pdfs':pdf_count,'pdf_checks':pdf_checks,'search_checks':searches,
            'new_matcher_evaluations':0,'new_embedding_calls':0,'new_llm_calls':0,
            'pdf_audit':'All mapped headers/sizes checked; three native extraction checks. Not an OCR or new full-corpus content-hash audit.'}
    finally:
        client.close()
    write_json((output if output is not None else EXPERIMENT)/'preflight.json',receipt)
    return receipt
