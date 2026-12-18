"""Versioned main-agent/C6 full-text preparation with cached-only retrieval."""
from pathlib import Path
import shutil

from .full_text_contract import append_guidance, MANAGER_FULL_TEXT_GUIDANCE, VERIFIER_FULL_TEXT_GUIDANCE
from .io import read_json, read_jsonl, write_json, write_jsonl, write_text, sha256_file, sha256_text
from .pdf_mapping import mapped_profiles, load_pdf_mapping


class CachedOnly:
    def embed_documents(self, texts):
        raise RuntimeError('Paid embedding calls blocked: missing persisted publication vectors')

    def embed_query(self, text):
        raise RuntimeError('Paid embedding calls blocked: missing stored query vector')


def freeze_effective_prompt(base, target, guidance):
    text = append_guidance(base.read_text(), guidance)
    receipt = {'base_prompt': str(base.resolve()), 'base_sha256': sha256_file(base),
               'guidance_sha256': sha256_text(guidance), 'sha256': sha256_text(text),
               'policy': 'Frozen base plus standard full-text interface instructions; not a newly optimized prompt.'}
    sidecar = target.with_suffix('.json')
    if target.exists() or sidecar.exists():
        if not target.is_file() or not sidecar.is_file() or target.read_text() != text or read_json(sidecar) != receipt:
            raise ValueError('Full-text frozen prompt differs; preserve the existing version')
    else:
        write_text(target, text)
        write_json(sidecar, receipt)
    return receipt


def prepare_fulltext_main(config, *, source, mapping, comparison_base, main_base, comparison, main):
    """Only overlay local_pdf, preserving query labels/splits and embedding inputs."""
    if not config.evidence.full_text_enabled:
        raise ValueError('Full-text evidence must be enabled')
    original = read_json(source / 'manifest.json')
    for name, digest in original['prepared_input_sha256'].items():
        if sha256_file(source / name) != digest:
            raise ValueError(f'Original prepared dataset changed: {name}')
    if sha256_file(comparison_base) != original['frozen_comparison_sha256'] or sha256_file(main_base) != original['manager_seed_sha256']:
        raise ValueError('Original frozen base prompts changed')
    freeze_effective_prompt(comparison_base, comparison, VERIFIER_FULL_TEXT_GUIDANCE)
    freeze_effective_prompt(main_base, main, MANAGER_FULL_TEXT_GUIDANCE)
    pdf_manifest, _ = load_pdf_mapping(mapping)
    output = config.optimization_dataset_dir
    linked = {}
    coverage = {}
    for split in ['train', 'validation']:
        pubs = list(read_jsonl(source / split / 'publication_profiles.jsonl'))
        linked[split] = mapped_profiles(pubs, mapping)
        for before, after in zip(pubs, linked[split], strict=True):
            if {k:v for k,v in before.items() if k != 'local_pdf'} != {k:v for k,v in after.items() if k != 'local_pdf'}:
                raise ValueError('PDF overlay changed non-PDF publication data')
        queries = list(read_jsonl(source / split / 'benchmark_queries.jsonl'))
        bypub = {r['publication_id']:r for r in linked[split]}
        coverage[split] = {'queries':len(queries), 'mapped_query_pdfs':sum(bool(bypub[q['query_publication_id']].get('local_pdf')) for q in queries),
                           'corpus_publications':len(pubs), 'mapped_corpus_pdfs':sum(bool(r.get('local_pdf')) for r in linked[split])}
    metadata = {**original, 'name':config.prompt_optimization.name, 'config_hash':config.config_hash,
        'source_preparation':str(source.resolve()), 'source_preparation_manifest_sha256':sha256_file(source / 'manifest.json'),
        'frozen_comparison_prompt':str(comparison.resolve()), 'frozen_comparison_sha256':sha256_file(comparison),
        'frozen_comparison_receipt_sha256':sha256_file(comparison.with_suffix('.json')),
        'manager_seed_prompt':str(main.resolve()), 'manager_seed_sha256':sha256_file(main),
        'fulltext_context':{'mapping_directory':str(mapping.resolve()), 'mapping_manifest_sha256':sha256_file(mapping / 'manifest.json'),
            'pdf_store':str(config.paths.pdf_store_dir), 'mapping_source_sha256':pdf_manifest['source_sha256'],
            'comparison_base_sha256':sha256_file(comparison_base), 'main_base_sha256':sha256_file(main_base),
            'guidance_sha256':{'manager':sha256_text(MANAGER_FULL_TEXT_GUIDANCE), 'comparison':sha256_text(VERIFIER_FULL_TEXT_GUIDANCE)},
            'coverage':coverage, 'policy':'Dynamic main-agent PDF requests only; no prepared snippets, OCR, label changes or new embedding inputs.'},
        'preparation_status':'prepared_fulltext_feedback_v1',
        'planned_settings':{**original['planned_settings'], 'feedback_changes':'main-agent-feedback-deduplicated-v1', 'full_text_enabled':True,
            'minibatch':config.prompt_optimization.reflection_minibatch_size,
            'iterations':config.prompt_optimization.max_candidate_proposals}}
    # Hash the intended bytes before any output mutation, for immutable/idempotent preparation.
    from .io import canonical_json
    inputs = {}
    for split in ['train', 'validation']:
        inputs[f'{split}/publication_profiles.jsonl'] = sha256_text(''.join(canonical_json(r) + '\n' for r in linked[split]))
        for name in ['study_profiles.jsonl', 'benchmark_queries.jsonl', 'manifest.json', 'sample_summary.json']:
            inputs[f'{split}/{name}'] = sha256_file(source / split / name)
    metadata['prepared_input_sha256'] = inputs
    if output.exists():
        if not (output / 'manifest.json').is_file() or read_json(output / 'manifest.json') != metadata:
            raise ValueError('Full-text prepared version differs')
        for name, digest in inputs.items():
            if sha256_file(output / name) != digest: raise ValueError(f'Full-text prepared input changed: {name}')
        return metadata
    output.mkdir(parents=True)
    for split in ['train', 'validation']:
        write_jsonl(output / split / 'publication_profiles.jsonl', linked[split])
        for name in ['study_profiles.jsonl', 'benchmark_queries.jsonl', 'manifest.json', 'sample_summary.json']:
            shutil.copyfile(source / split / name, output / split / name)
    write_json(output / 'manifest.json', metadata)
    return metadata


def validate_index_readiness(config):
    directory = config.optimization_dataset_dir
    readiness = read_json(directory / 'index_readiness.json')
    if readiness['config_hash'] != config.config_hash or readiness['manifest_sha256'] != sha256_file(directory / 'manifest.json'):
        raise ValueError('Index readiness does not match prepared configuration/data')
    for name, digest in readiness['files'].items():
        if sha256_file(directory / name) != digest: raise ValueError(f'Index audit changed: {name}')
    return readiness


def index_fulltext_main(config, *, reuse_from=None):
    from .prompt_optimization import index_prompt_optimization
    directory = config.optimization_dataset_dir
    if (directory / 'index_readiness.json').exists():
        return validate_index_readiness(config)
    if reuse_from is not None:
        return reuse_audited_index(config,reuse_from)
    print('Building separate split collections and auditing every query; paid embedding calls blocked.', flush=True)
    result = index_prompt_optimization(config, embedding_client=CachedOnly(), audit_workers=min(4,config.prompt_optimization.max_workers))
    for split, count in [('train',config.prompt_optimization.train_studies), ('validation',config.prompt_optimization.validation_studies)]:
        if result['splits'][split]['optimization_eligible_query_count'] != count:
            raise ValueError(f'{split}: not all intended cases eligible; inspect audits')
        if result['splits'][split]['newly_embedded_vector_count'] != 0:
            raise ValueError('Unexpected newly embedded vectors')
    receipt = {'config_hash':config.config_hash, 'manifest_sha256':sha256_file(directory / 'manifest.json'),
               'new_embedding_calls':0, 'splits':result['splits'],
               'files':{str(p.relative_to(directory)):sha256_file(p) for p in [directory / 'index_summary.json'] +
                    [directory / s / n for s in ['train','validation'] for n in ['index_manifest.json','index_audit.jsonl','retrieval_audit.jsonl','optimization_examples.jsonl']]}}
    write_json(directory / 'index_readiness.json', receipt)
    return receipt


def reuse_audited_index(config, source_config, *, allow_comparison_pdf_owner_change=False):
    """Alias an identical immutable corpus; reuse audits only after exact task/input checks."""
    from qdrant_client import models
    from .prompt_optimization import _namespace
    from .vector_store import collection_name, create_qdrant_client
    source_ready = validate_index_readiness(source_config)
    for field in ['agent','embedding','retrieval','evidence','qdrant','dataset']:
        if field == 'evidence' and allow_comparison_pdf_owner_change:
            from dataclasses import replace
            source_evidence = source_config.evidence
            normalized = replace(config.evidence, full_text_owner=source_evidence.full_text_owner,
                comparison_full_text_max_calls=source_evidence.comparison_full_text_max_calls,
                comparison_max_steps=source_evidence.comparison_max_steps)
            if (normalized != source_evidence or config.evidence.full_text_owner != 'comparison'
                    or source_evidence.full_text_owner != 'manager'):
                raise ValueError('Only PDF ownership/budgets may differ for reader index reuse')
            continue
        if getattr(config,field) != getattr(source_config,field):raise ValueError(f'Index reuse task setting differs: {field}')
    if config.paths.pdf_store_dir != source_config.paths.pdf_store_dir:raise ValueError('PDF store differs')
    source,target = source_config.optimization_dataset_dir,config.optimization_dataset_dir
    for split in ['train','validation']:
        for name in ['publication_profiles.jsonl','study_profiles.jsonl','benchmark_queries.jsonl']:
            if sha256_file(source / split / name) != sha256_file(target / split / name):raise ValueError('Index reuse input differs')
    result = read_json(source / 'index_summary.json')
    client = create_qdrant_client(config)
    try:
        aliases = {a.alias_name:a.collection_name for a in client.get_aliases().aliases}
        for split in ['train','validation']:
            old = result['splits'][split]['collection_name']
            info = client.get_collection(old)
            if info.points_count != result['splits'][split]['qdrant_points_count']:raise ValueError('Source Qdrant collection changed')
            new = collection_name(config,_namespace(config,split))
            actual_source = aliases.get(old,old)
            if new in aliases:
                if aliases[new] != actual_source:raise ValueError('Existing index alias differs')
            elif client.collection_exists(new):
                raise ValueError('Refusing to overwrite an existing native index')
            else:
                client.update_collection_aliases(change_aliases_operations=[models.CreateAliasOperation(
                    create_alias=models.CreateAlias(collection_name=actual_source,alias_name=new))])
            for name in ['index_audit.jsonl','retrieval_audit.jsonl','optimization_examples.jsonl']:
                shutil.copyfile(source / split / name,target / split / name)
            index = read_json(source / split / 'index_manifest.json')
            index.update(collection_name=new,collection_namespace=_namespace(config,split),sample_dir=str(target / split))
            write_json(target / split / 'index_manifest.json',index)
            result['splits'][split]['collection_name'] = new
    finally:
        client.close()
    result.update(config_hash=config.config_hash,dataset_manifest_sha256=sha256_file(target / 'manifest.json'))
    write_json(target / 'index_summary.json',result)
    receipt = {'config_hash':config.config_hash,'manifest_sha256':sha256_file(target / 'manifest.json'),'new_embedding_calls':0,
        'splits':result['splits'],'reuse_source':str(source),'source_index_readiness_sha256':sha256_file(source / 'index_readiness.json'),
               'policy':('PDF ownership/budgets changed; exact retrieval/query/profile equality; new aliases reuse identical vectors and audits.'
                    if allow_comparison_pdf_owner_change else
                    'Exact task/query/profile equality; native collections unchanged; new version uses aliases to the same audited vectors.'),
        'files':{str(p.relative_to(target)):sha256_file(p) for p in [target / 'index_summary.json'] +
            [target / s / n for s in ['train','validation'] for n in ['index_manifest.json','index_audit.jsonl','retrieval_audit.jsonl','optimization_examples.jsonl']]}}
    write_json(target / 'index_readiness.json',receipt)
    print('Reused verified identical corpus/audits through version-specific Qdrant aliases; no embedding or audit recomputation.',flush=True)
    return receipt


def check_live_services(config):
    """Read-only preflight; never create an embedding client or evaluate a case."""
    import os
    import httpx
    from .vector_store import create_qdrant_client
    ready = validate_index_readiness(config)
    key = os.environ.get(config.agent.api_key_env,'').strip()
    if not key:raise ValueError(f'Missing {config.agent.api_key_env}')
    response = httpx.get(config.agent.base_url.rstrip('/') + '/models',
                        headers={'Authorization':'Bearer ' + key},timeout=15)
    response.raise_for_status()
    client = create_qdrant_client(config)
    try:
        for split,summary in ready['splits'].items():
            info = client.get_collection(summary['collection_name'])
            if info.points_count != summary['qdrant_points_count']:
                raise ValueError(f'{split}: remote point count differs from index audit')
            vectors = info.config.params.vectors
            if not isinstance(vectors,dict) or any(name not in vectors or vectors[name].size != config.embedding.dimensions for name in summary['vector_names']):
                raise ValueError(f'{split}: remote vector schema differs')
    finally:
        client.close()
    print('Gemma reachable; both audited Qdrant collections available. Paid embeddings blocked.',flush=True)


def validate_smoke_readiness(config):
    """Block a full launch known to exceed the real model context, without clipping data."""
    from .optimization_feedback import MAIN_FEEDBACK_FORMAT
    metadata = read_json(config.optimization_dataset_dir / 'smoke_readiness.json')
    if metadata['config_hash'] != config.config_hash or metadata['dataset_manifest_sha256'] != sha256_file(config.optimization_dataset_dir / 'manifest.json'):
        raise ValueError('Smoke readiness belongs to different data/configuration')
    if metadata['feedback_format'] != MAIN_FEEDBACK_FORMAT:
        raise ValueError('Feedback format changed since the smoke check')
    for name,digest in metadata['feedback_source_sha256'].items():
        if sha256_file(Path(__file__).with_name(name)) != digest:raise ValueError('Recheck smoke payloads after feedback source changes')
    for name,digest in metadata['artifact_sha256'].items():
        if sha256_file(Path(name)) != digest:raise ValueError('Smoke preflight artifact changed')
    if not metadata['passes_context_preflight']:
        raise ValueError('Full run not started: saved five-case requests exceed the Gemma server context limit. Resolve the feedback/batch policy first; nothing was truncated.')
    return metadata
