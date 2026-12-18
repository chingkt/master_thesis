"""Versioned preparation for comparison-owned full text; never infer or embed."""
from copy import deepcopy
from pathlib import Path
import shutil

from .config import load_config
from .full_text_contract import MAIN_READER_SEED, COMPARISON_READER_SEED
from .io import read_json, read_jsonl, sha256_file, canonical_json, sha256_text, write_json, write_jsonl
from .pairwise_dataset import load_pairwise_dataset
from .frozen_pair_evaluation import write_immutable

ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/'.cache/study_matcher'
SOURCE_PAIRS=WORK/'comparison_optimization/datasets/binary-all-end-to-end-failures-1k-v1'
SOURCE_MAIN=WORK/'prompt_optimization/datasets/alessandro-main-broad-sol-c6-fulltext-1k-v1'
SAMPLE=WORK/'samples/alessandro-seed-sweep-2k-pdfs-v1'
PAIR_DATASET=WORK/'comparison_optimization/datasets/binary-comparison-reader-broad-1k-v2'
PROMPTS=ROOT/'prompts/study_matcher/comparison_reader'
MAIN_SEED=PROMPTS/'main_seed_v4.txt'
COMPARISON_SEED=PROMPTS/'comparison_seed_v3.txt'
SELECTED=PROMPTS/'comparison_selected_v3.txt'
CONFIGS={stage:ROOT/f'matcher.alessandro-comparison-reader-{stage}-v2.toml' for stage in ['comparison','main']}


def architecture_sources():
    return {name:sha256_file(Path(__file__).with_name(name)) for name in [
        'agent.py','models.py','comparison_fulltext.py','full_text_contract.py','config.py',
        'evidence.py','comparison_optimization.py','comparison_feedback.py',
        'optimization_feedback.py','optimization_strategy.py','prompt_optimization.py']}


def ensure_gemma_available(config):
    import httpx
    import os
    response=httpx.get(config.agent.base_url.rstrip('/')+'/models',
        headers={'Authorization':'Bearer '+os.environ[config.agent.api_key_env]},timeout=15)
    response.raise_for_status()
    if config.agent.model not in {m['id'] for m in response.json()['data']}:
        raise ValueError('Configured Gemma model is unavailable; no training started')


def prepare_configs_and_seeds():
    original=ROOT/'matcher.alessandro-main-broad-sol-c6-fulltext.toml'
    for stage,path in CONFIGS.items():
        text=original.read_text().replace('alessandro-main-broad-sol-c6-fulltext-1k-v1',f"{'binary' if stage == 'comparison' else 'main'}-comparison-reader-broad-1k-v2")
        text=text.replace('name = "alessandro-seed-sweep-2k-v1"','name = "alessandro-seed-sweep-2k-pdfs-v1"',1)
        text=text.replace('full_text_enabled = true','full_text_enabled = true\nfull_text_owner = "comparison"\ncomparison_full_text_max_calls = 3\ncomparison_max_steps = 8')
        text=text.replace('[prompt_optimization]','[prompt_optimization]\ncomparison_reflection_feedback = "complete"')
        text='# Comparison-owned PDF reader; new experiment, never resume legacy runs.\n'+'\n'.join(text.splitlines()[2:])+'\n'
        write_immutable(path,text)
    main=MAIN_READER_SEED
    comparison=COMPARISON_READER_SEED
    for path,text in [(MAIN_SEED,main),(COMPARISON_SEED,comparison)]:
        write_immutable(path,text)
        write_immutable(path.with_suffix('.json'),canonical_json({'sha256':sha256_text(text),
            'architecture':'comparison-owned-fulltext-v2','role':path.stem,'status':'tool-agnostic unoptimized seed',
            'policy':'New seed version; existing frozen prompts are untouched.'})+'\n')
    return {k:load_config(p) for k,p in CONFIGS.items()}


def prepare_pairs():
    manifest,splits=load_pairwise_dataset(SOURCE_PAIRS)
    pubs={p['publication_id']:p for p in read_jsonl(SAMPLE/'publication_profiles.jsonl')}
    expected={s:{r['query_id'] for r in read_jsonl(SOURCE_MAIN/s/'benchmark_queries.jsonl')} for s in ['train','validation']}
    prepared={};coverage={}
    for split,rows in splits.items():
        assert {r['query_id'] for r in rows}==expected[split]
        prepared[split]=[];mapped=0
        for original in rows:
            row=deepcopy(original);packet=row['input'];inverse={v:k for k,v in row['provenance']['aliases'].items()}
            packet['targeted_full_text_evidence']={}
            for publication in [packet['query_publication'],*packet['candidate_study']['publications']]:
                raw=inverse[publication['publication_id']]
                if raw not in pubs:raise ValueError('Missing source publication for PDF mapping')
                link=pubs[raw].get('local_pdf')
                if link:publication['local_pdf']=deepcopy(link)
                else:publication.pop('local_pdf',None)
                publication.pop('full_text_access',None)
            mapped+=bool(packet['query_publication'].get('local_pdf'))
            row['packet_sha256']=sha256_text(canonical_json(packet))
            row['provenance']['pdf_preparation']={'architecture':'comparison-owned-fulltext-v2',
                'source_packet_sha256':original['packet_sha256'],'preselected_excerpts':False}
            prepared[split].append(row)
        coverage[split]={'queries':len(rows),'query_pdfs':mapped,
            'candidate_publications_with_pdf':sum(bool(p.get('local_pdf')) for r in prepared[split] for p in r['input']['candidate_study']['publications'])}
    result={**manifest,'reconstruction_recipe':'same-broad-pairs-with-scoped-pdf-access-v1',
        'previous_dataset':str(SOURCE_PAIRS),'source_dataset_manifest_sha256':sha256_file(SOURCE_PAIRS/'manifest.json'),
        'pdf_profiles_sha256':sha256_file(SAMPLE/'publication_profiles.jsonl'),
        'architecture':'comparison-owned-fulltext-v2','pdf_coverage':coverage,
        'new_embedding_calls':0,'prepared_excerpts':False,
        'files':{f'{s}.jsonl':sha256_text(''.join(canonical_json(r)+'\n' for r in rows)) for s,rows in prepared.items()}}
    if PAIR_DATASET.exists():
        if read_json(PAIR_DATASET/'manifest.json')!=result:raise ValueError('Preserve existing prepared reader dataset; inputs changed')
    else:
        for s,rows in prepared.items():write_jsonl(PAIR_DATASET/f'{s}.jsonl',rows)
        write_json(PAIR_DATASET/'manifest.json',result)
    load_pairwise_dataset(PAIR_DATASET)
    return result


def freeze_comparison(run):
    from .main_broad_setup import freeze_prompt
    summary=read_json(run/'optimization_summary.json');provenance=read_json(run/'provenance_manifest.json')
    if summary['status']!='completed' or provenance.get('full_text_execution',{}).get('owner')!='comparison':
        raise ValueError('A completed comparison-reader optimization is required; legacy C6 is not compatible')
    if provenance.get('seed_prompt_sha256')!=sha256_file(COMPARISON_SEED):
        raise ValueError('Selected comparison must originate from the current tool-agnostic seed version')
    if sha256_file(run/'best_prompt.txt')!=summary['best_sha256']:raise ValueError('Selected comparison hash mismatch')
    return freeze_prompt(run/'best_prompt.txt',SELECTED,{'architecture':'comparison-owned-fulltext-v2',
        'source_run':str(run),'source_summary_sha256':sha256_file(run/'optimization_summary.json')})


def prepare_main(config,comparison_run):
    freeze_comparison(comparison_run)
    old=read_json(SOURCE_MAIN/'manifest.json');target=config.optimization_dataset_dir
    for name,digest in old['prepared_input_sha256'].items():
        if sha256_file(SOURCE_MAIN/name)!=digest:raise ValueError('Existing full-text main dataset changed')
    metadata={**old,'name':config.prompt_optimization.name,'config_hash':config.config_hash,
        'architecture':'comparison-owned-fulltext-v2','source_preparation':str(SOURCE_MAIN),
        'manager_seed_prompt':str(MAIN_SEED),'manager_seed_sha256':sha256_file(MAIN_SEED),
        'frozen_comparison_prompt':str(SELECTED),'frozen_comparison_sha256':sha256_file(SELECTED),
        'frozen_comparison_receipt_sha256':sha256_file(SELECTED.with_suffix('.json')),
        'fulltext_context':{'owner':'comparison','max_reads':config.evidence.comparison_full_text_max_calls,
            'max_model_steps':config.evidence.comparison_max_steps,'preselected_excerpts':False,
            'policy':'Verifier chooses candidate-scoped PDF questions during each comparison.'}}
    if target.exists():
        if read_json(target/'manifest.json')!=metadata:raise ValueError('Existing main-reader preparation differs')
    else:
        for name in old['prepared_input_sha256']:
            dest=target/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(SOURCE_MAIN/name,dest)
        write_json(target/'manifest.json',metadata)
    for name,digest in old['prepared_input_sha256'].items():
        if sha256_file(target/name)!=digest:raise ValueError('Prepared main-reader input changed')
    return metadata
