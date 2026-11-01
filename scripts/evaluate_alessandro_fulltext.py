"""Paired full-text off/on check with fixed binary prompts and stored vectors only."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from study_matcher.cli import evaluate_run
from study_matcher.config import load_config
from study_matcher.evidence import read_full_text_evidence
from study_matcher.io import read_json, read_jsonl, sha256_file, sha256_text, write_json, write_jsonl
from study_matcher.pdf_mapping import load_pdf_mapping, mapped_profiles
from study_matcher.runner import run_sample
from study_matcher.statistical_comparison import compare_runs
from study_matcher.vector_store import StudyVectorStore
from study_matcher.full_text_contract import VERIFIER_FULL_TEXT_GUIDANCE, append_guidance

SOURCE = ROOT / '.cache/study_matcher/samples/alessandro-seed-sweep-2k-v1'
SAMPLE = ROOT / '.cache/study_matcher/samples/alessandro-seed-sweep-2k-pdfs-v1'
MAPPING = ROOT / '.cache/study_matcher/pdf_mappings/alessandro-local-pdfs-v1'
BASE_CONFIG = ROOT / 'matcher.alessandro-main-pairwise-c3.toml'
CONFIGS = {arm: ROOT / f'matcher.alessandro-fulltext-{arm}.toml' for arm in ['off', 'on']}
MANAGER = ROOT / 'prompts/study_matcher/pairwise/manager_seed.txt'
VERIFIER = ROOT / 'prompts/study_matcher/frozen/comparison_pairwise_v3_c3.txt'
INPUTS = ['publication_profiles.jsonl', 'study_profiles.jsonl', 'benchmark_queries.jsonl', 'index_manifest.json']


class StoredVectorsOnly:
    def embed_documents(self, texts):
        raise RuntimeError('Paid embedding calls blocked: missing stored publication vectors')

    def embed_query(self, text):
        raise RuntimeError('Paid embedding calls blocked: missing stored query vector')


def select_queries(queries, count):
    if count not in {100, 2000}:
        raise ValueError('Choose the 100-case pilot or 2000-case sweep')
    selected = []
    for label in ['match_existing', 'create_new']:
        group = sorted((q for q in queries if q['expected_decision'] == label),
                       key=lambda q: sha256_text('fulltext-pilot-v1:' + str(q['query_id'])))
        if len(group) < count // 2:
            raise ValueError('Insufficient cases for the balanced comparison')
        selected.extend(group[:count // 2])
    if len({q['query_id'] for q in selected}) != count or len({q['source_study_id'] for q in selected}) != count:
        raise ValueError('Expected one distinct source study per query')
    return selected


def prepare():
    manifest, mapping = load_pdf_mapping(MAPPING)
    source_hashes = {name: sha256_file(SOURCE / name) for name in INPUTS + ['manifest.json']}
    expected = {'source_sha256': source_hashes, 'mapping_manifest_sha256': sha256_file(MAPPING / 'manifest.json'),
                'base_config_sha256': sha256_file(BASE_CONFIG)}
    path = SAMPLE / 'manifest.json'
    if path.exists():
        metadata = read_json(path)
        if any(metadata.get(k) != v for k, v in expected.items()):
            raise ValueError('Prepared sample sources changed; use a new version')
        for name, digest in metadata['outputs'].items():
            if sha256_file(SAMPLE / name) != digest:
                raise ValueError(f'Prepared sample changed: {name}')
    else:
        if SAMPLE.exists():
            raise FileExistsError('Incomplete sample directory exists; preserve it for inspection')
        original = list(read_jsonl(SOURCE / 'publication_profiles.jsonl'))
        linked = mapped_profiles(original, MAPPING)
        if any({k:v for k,v in a.items() if k != 'local_pdf'} != {k:v for k,v in b.items() if k != 'local_pdf'}
               for a,b in zip(original, linked, strict=True)):
            raise ValueError('PDF overlay changed non-PDF data')
        SAMPLE.mkdir(parents=True)
        write_jsonl(SAMPLE / 'publication_profiles.jsonl', linked)
        for name in INPUTS[1:]:
            shutil.copyfile(SOURCE / name, SAMPLE / name)
        queries = list(read_jsonl(SAMPLE / 'benchmark_queries.jsonl'))
        bypub = {p['publication_id']:p for p in linked}
        coverage = {'profiles':len(linked), 'linked_profiles':sum(bool(p.get('local_pdf')) for p in linked),
                    'queries':len(queries), 'linked_query_pdfs':sum(bool(bypub[q['query_publication_id']].get('local_pdf')) for q in queries)}
        metadata = {**expected, 'kind':'alessandro-pdf-linked-sample-v1', 'pdf_store':manifest['pdf_store'],
                    'outputs':{name:sha256_file(SAMPLE / name) for name in INPUTS}, 'coverage':coverage,
                    'policy':'Only local_pdf changed. Original queries, study profiles, embedding text, vectors and collection retained. Index manifest is the unchanged source snapshot; no reindexing.'}
        write_json(path, metadata)
    base = BASE_CONFIG.read_text()
    for arm, config_path in CONFIGS.items():
        text = base.replace('[paths]\n', '[paths]\npdf_store_dir = ".cache/pdf_stores/alessandro_pdfs"\n', 1)
        text = text.replace('name = "alessandro-seed-sweep-2k-v1"', f'name = "{SAMPLE.name}"', 1)
        text = text.replace('full_text_enabled = false', f'full_text_enabled = {str(arm == "on").lower()}', 1)
        if config_path.exists() and config_path.read_text() != text:
            raise ValueError(f'Prepared configuration changed: {config_path.name}')
        if not config_path.exists():
            config_path.write_text(text)
    configs = {arm:load_config(path) for arm,path in CONFIGS.items()}
    off, on = configs['off'], configs['on']
    if (off.agent != on.agent or off.retrieval != on.retrieval or off.sample != on.sample or
        off.qdrant != on.qdrant or off.evidence.full_text_enabled or not on.evidence.full_text_enabled):
        raise ValueError('Off/on task settings are inconsistent')
    if off.agent.comparison_mode != 'pairwise' or off.agent.provider != 'openai_compatible':
        raise ValueError('Expected binary comparison and configured Gemma task model')
    if sha256_file(VERIFIER) != read_json(VERIFIER.with_suffix('.json'))['sha256']:
        raise ValueError('Frozen verifier changed')
    # Sample and original inputs must remain identical to recorded provenance.
    if source_hashes != {name:sha256_file(SOURCE / name) for name in source_hashes}:
        raise ValueError('Original sample changed during preparation')
    return configs, metadata


def tool_check(config, directory):
    audit = read_json(ROOT / 'docs/alessandro_fulltext_preflight_2026-10-21.json')
    profiles = {r['publication_id']:r for r in read_jsonl(SAMPLE / 'publication_profiles.jsonl')}
    results = []
    for previous in audit['sample_checks']:
        profile = profiles.get(previous['publication_id'])
        if not profile:
            raise ValueError('Preflight publication not in linked corpus')
        result = read_full_text_evidence(config, profile, question=previous['tool_result']['question'])
        results.append({'publication_id':profile['publication_id'], 'result':result})
    write_json(directory / 'local_tool_checks.json', {'calls':len(results),
        'statuses':dict(Counter(r['result']['status'] for r in results)), 'results':results,
        'scope':'Existing eight training-only preflight files; technical checks, no model calls, not a prevalence estimate.'})
    return dict(Counter(r['result']['status'] for r in results))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, choices=[100,2000], default=100)
    parser.add_argument('--experiment-id')
    parser.add_argument('--run', action='store_true', help='Run both model evaluation arms; otherwise prepare/check locally')
    args = parser.parse_args(argv)
    configs, metadata = prepare()
    selected = select_queries(list(read_jsonl(SAMPLE / 'benchmark_queries.jsonl')), args.count)
    query_ids = {q['query_id'] for q in selected}
    name = args.experiment_id or f'alessandro-fulltext-{args.count}-v2'
    if Path(name).name != name or name in {'.','..'}:
        parser.error('Use a plain experiment ID')
    directory = configs['off'].paths.work_dir / 'fulltext_evaluations' / name
    ids = {arm:f'{name}-{arm}' for arm in configs}
    # Keep instructions identical in both arms, including when the tool is off.
    verifier_prompt = append_guidance(VERIFIER.read_text(), VERIFIER_FULL_TEXT_GUIDANCE)
    plan = {'experiment_id':name,'query_ids':sorted(query_ids), 'query_count':len(query_ids),
            'config_hashes':{arm:c.config_hash for arm,c in configs.items()},
            'sample_manifest_sha256':sha256_file(SAMPLE / 'manifest.json'),
            'manager_prompt_sha256':sha256_file(MANAGER),'comparison_prompt_sha256':sha256_text(verifier_prompt),
            'comparison_base_prompt_sha256':sha256_file(VERIFIER),
            'script_sha256':sha256_file(Path(__file__)), 'run_ids':ids,
            'interpretation':'Exploratory paired development check. Both arms use the PDF-linked profiles and same stored retrieval corpus; only full-text tool availability changes. Repeated model executions can differ stochastically. No OCR, GEPA, analyst or reflection; paid embeddings blocked.'}
    if (directory / 'plan.json').exists() and read_json(directory / 'plan.json') != plan:
        raise ValueError('Experiment plan differs; use a new experiment ID')
    write_json(directory / 'plan.json', plan)
    statuses = tool_check(configs['on'], directory)
    print(f'Prepared {len(query_ids)} paired cases ({2*len(query_ids)} model evaluations). Coverage: {metadata["coverage"]}',flush=True)
    print(f'Local full-text tool checks: {statuses}. Paid embedding calls blocked.',flush=True)
    if not args.run:
        print(f'Ready: .venv/bin/python scripts/evaluate_alessandro_fulltext.py --count {args.count} --experiment-id {name} --run',flush=True)
        return
    import os
    import httpx
    c = configs['off']
    key = os.environ.get(c.agent.api_key_env)
    if not key:
        raise ValueError(f'Missing credential: {c.agent.api_key_env}')
    response = httpx.get(c.agent.base_url.rstrip('/')+'/models', headers={'Authorization':f'Bearer {key}'},timeout=15)
    if response.status_code != 200:
        raise RuntimeError(f'Model endpoint check failed: HTTP {response.status_code}')
    store = StudyVectorStore(c,embedding_client=StoredVectorsOnly())
    if not store.client.collection_exists(store.collection_name):
        raise RuntimeError('Original stored-vector collection unavailable; no paid embedding fallback')
    summary = directory / 'version-summary.json'
    write_json(summary, {'baseline_run':ids['off'],'challenger_run':ids['on'],
        'baseline_config_hash':configs['off'].config_hash,'challenger_config_hash':configs['on'].config_hash,
        'summary':'Both arms use the same full-text-aware binary main-agent seed and frozen C3 base with the same supplied-excerpt instructions, identical PDF-linked publication profiles, queries, study profiles, stored vectors and model settings. The challenger exposes read_full_text_evidence and runtime availability hints; the baseline does not. Excerpts can reach the verifier through the existing interface. PDFs are local; no OCR is performed. This is a new instruction version on a previously inspected development cohort, not an independent generalization test.'})
    for arm,config in configs.items():
        print(f'Starting {ids[arm]}',flush=True)
        run_sample(config,run_id=ids[arm],resume=True,vector_store=store,query_ids=query_ids,
                   manager_prompt=MANAGER.read_text(),comparison_prompt=verifier_prompt)
        write_json(config.runs_dir / ids[arm] / 'metrics.json',evaluate_run(config,ids[arm]))
    compare_runs(configs['on'],baseline_run=ids['off'],challenger_run=ids['on'],comparison_id=name,
                 version_summary_file=summary,bootstrap_resamples=20000)
    # Retain actual tool outcomes so availability and usage are distinguished.
    outcomes = Counter()
    for trace in read_jsonl(configs['on'].runs_dir / ids['on'] / 'traces.jsonl'):
        for event in trace.get('provenance',{}).get('events',[]):
            detail = event.get('details',{})
            if event.get('event_type') == 'tool_execution' and detail.get('tool') == 'read_full_text_evidence':
                result = detail.get('result',{})
                outcomes[(result.get('status','unknown'),result.get('failure_reason',''))] += 1
    write_json(directory / 'completed.json',{'complete':True,'fulltext_tool_outcomes':[
        {'status':status,'failure_reason':reason,'calls':calls} for (status,reason),calls in sorted(outcomes.items())]})
    print(f'Report: {c.paths.work_dir / "comparisons" / name / "report.md"}',flush=True)


if __name__ == '__main__':
    main()
