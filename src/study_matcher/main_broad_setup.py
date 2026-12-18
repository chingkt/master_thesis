"""Offline main-agent data/prompt setup; deliberately no inference or indexing."""
from pathlib import Path
import shutil

from .io import read_json, read_jsonl, sha256_file, write_json


def freeze_prompt(source: Path, destination: Path, metadata: dict):
    """Immutable/idempotent byte copy with a provenance sidecar."""
    receipt={**metadata,'sha256':sha256_file(source)}
    sidecar=destination.with_suffix('.json')
    if destination.exists() or sidecar.exists():
        if not destination.is_file() or not sidecar.is_file() or sha256_file(destination)!=receipt['sha256'] or read_json(sidecar)!=receipt:
            raise ValueError('Frozen prompt differs; never overwrite an existing freeze')
        return receipt
    destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,destination)
    write_json(sidecar,receipt)
    return receipt


def freeze_selected_comparison(run: Path, destination: Path):
    from .io import sha256_text
    summary=read_json(run/'optimization_summary.json')
    provenance=read_json(run/'provenance_manifest.json')
    if summary['status']!='completed' or sha256_file(run/'best_prompt.txt')!=summary['best_sha256']:
        raise ValueError('Expected a completed selected comparison prompt')
    candidates=read_json(run/'gepa/candidates.json')
    index=next(i for i,c in enumerate(candidates) if sha256_text(c['current_candidate'])==summary['best_sha256'])
    proposals=[read_json(p) for p in sorted((run/'proposals').glob('*.json'))]
    proposal=next(p['proposal_number'] for p in proposals if p['candidate_sha256']==summary['best_sha256'])
    return freeze_prompt(run/'best_prompt.txt',destination,{
        'frozen_on':'2026-11-03','source_run':run.name,'source_run_directory':str(run.resolve()),
        'source_summary_sha256':sha256_file(run/'optimization_summary.json'),
        'candidate':f'C{index}','source_proposal':proposal,'interface':'single-candidate StudyVerification',
        'task_model':provenance['task_model'],'reflection_model':provenance['optimizer_roles']['reflection']['model'],
        'validation_valid_accuracy':summary['best']['valid_decision_accuracy'],
        'validation_raw_selection_accuracy':summary['best']['exact_selection_accuracy'],
        'validation_utility':summary['best']['mean_utility'],
        'status':'Frozen comparison component for main-agent development; not an independent-test or full-matcher promotion.'})


def sweep_sources(config):
    sample=config.paths.work_dir/'samples'/config.prompt_optimization.source_sample
    run=config.runs_dir/config.prompt_optimization.source_run
    return {'sample_manifest':sample/'manifest.json','diagnostic_cases':run/'diagnostic_cases.jsonl',
            'benchmark_queries':sample/'benchmark_queries.jsonl','publication_profiles':sample/'publication_profiles.jsonl',
            'study_profiles':sample/'study_profiles.jsonl'}


def prepare_main_broad(config, *, source: Path, output: Path, comparison: Path, main_seed: Path, source_paths=None):
    """Reuse exact broad query files; keep full matcher labels and sweep corpus."""
    from .prompt_optimization import OPTIMIZATION_SCHEMA_VERSION
    manifest=read_json(source/'manifest.json')
    for name,digest in {**manifest['files'],**manifest['query_files']}.items():
        if sha256_file(source/name)!=digest:raise ValueError(f'Broad source changed: {name}')
    origins=source_paths or sweep_sources(config)
    hashes={k:sha256_file(v) for k,v in origins.items()}
    all_queries={r['query_id']:r for r in read_jsonl(origins['benchmark_queries'])}
    failures={r['query_id'] for r in read_jsonl(origins['diagnostic_cases']) if r['outcome']!='correct'}
    split_queries={s:list(read_jsonl(source/'queries'/s/'benchmark_queries.jsonl')) for s in ['train','validation']}
    pairs={s:{r['query_id']:r for r in read_jsonl(source/f'{s}.jsonl')} for s in split_queries}
    expected={'train':config.prompt_optimization.train_studies,'validation':config.prompt_optimization.validation_studies}
    summaries={}
    for split,queries in split_queries.items():
        if len(queries)!=expected[split] or len({q['query_id'] for q in queries})!=len(queries) or {q['query_id'] for q in queries}!=set(pairs[split]):
            raise ValueError('Broad query membership or counts differ')
        for q in queries:
            if q!=all_queries[q['query_id']] or q['source_study_id']!=pairs[split][q['query_id']]['source_study_id']:
                raise ValueError('Full-matcher query/reference differs from original sweep')
        for filename in ['publication_profiles.jsonl','study_profiles.jsonl']:
            if sha256_file(source/'queries'/split/filename)!=hashes[filename.removesuffix('.jsonl')]:
                raise ValueError('Do not reduce or change the sweep retrieval corpus')
        summaries[split]={'query_count':len(queries),'existing_study_query_count':sum(q['expected_decision']=='match_existing' for q in queries),
                          'new_study_query_count':sum(q['expected_decision']=='create_new' for q in queries),
                          'historical_failure_count':sum(q['query_id'] in failures for q in queries),
                          'historical_control_count':sum(q['query_id'] not in failures for q in queries)}
    query_sets={s:{q['query_id'] for q in qs} for s,qs in split_queries.items()}
    study_sets={s:{q['source_study_id'] for q in qs} for s,qs in split_queries.items()}
    if query_sets['train']&query_sets['validation'] or study_sets['train']&study_sets['validation']:
        raise ValueError('Training/validation overlap')
    if not failures<=query_sets['train']|query_sets['validation'] or len(failures)!=manifest['selection']['all_sweep_failures']:
        raise ValueError('Not all original sweep failures were retained')
    pubs=list(read_jsonl(origins['publication_profiles']));studies=list(read_jsonl(origins['study_profiles']))
    prepared={'schema_version':OPTIMIZATION_SCHEMA_VERSION,'name':config.prompt_optimization.name,
              'seed':config.prompt_optimization.seed,'config_hash':config.config_hash,
              'source_sample':config.prompt_optimization.source_sample,'source_run':config.prompt_optimization.source_run,
              'source_sha256':hashes,'comparison_dataset':str(source.resolve()),'comparison_dataset_manifest_sha256':sha256_file(source/'manifest.json'),
              'frozen_comparison_prompt':str(comparison.resolve()),'frozen_comparison_sha256':sha256_file(comparison),
              'frozen_comparison_receipt_sha256':sha256_file(comparison.with_suffix('.json')),
              'manager_seed_prompt':str(main_seed.resolve()),'manager_seed_sha256':sha256_file(main_seed),
              'split_summaries':summaries,'split_study_ids':{s:sorted(ids) for s,ids in study_sets.items()},'study_disjoint':True,
              'requested_optimization_study_count':sum(expected.values()),'requested_train_study_count':expected['train'],
              'requested_validation_study_count':expected['validation'],'source_failure_count':len(failures),
              'source_failure_categories':manifest['splits'],
              'index_corpus_study_count':len(studies),'index_corpus_publication_count':len(pubs),
              'preparation_status':'prepared_feedback_review_pending','index_prepared':False,'optimization_started':False,
              'scope':'Full-matcher queries/references, not conditional comparison labels. Query masking remains runtime responsibility. Reused development data, not an independent test.',
              'planned_settings':{'components':['manager'],'minibatch':config.prompt_optimization.reflection_minibatch_size,
                                  'iterations':config.prompt_optimization.max_candidate_proposals,'replay':config.prompt_optimization.regression_replay_size,
                                  'require_full_train_coverage':config.prompt_optimization.require_full_train_coverage,
                                  'analyst':config.prompt_optimization.failure_analysis_enabled,'metric_budget':config.prompt_optimization.max_metric_calls,
                                  'feedback_changes':'Not implemented; review current main-agent feedback before any launch.'}}
    # Copy source bytes, without rewriting or canonicalizing the query rows.
    expected_files={name.removeprefix('queries/'):digest for name,digest in manifest['query_files'].items()}
    prepared['prepared_input_sha256']=expected_files
    if output.exists():
        if not (output/'manifest.json').is_file() or read_json(output/'manifest.json')!=prepared:
            raise ValueError('Prepared main-agent setup differs; preserve the existing version')
        for name,digest in expected_files.items():
            if sha256_file(output/name)!=digest:raise ValueError(f'Prepared input changed: {name}')
        return prepared
    output.mkdir(parents=True,exist_ok=False)
    for split in split_queries:
        target=output/split;target.mkdir()
        for name in ['benchmark_queries.jsonl','publication_profiles.jsonl','study_profiles.jsonl']:
            shutil.copyfile(source/'queries'/split/name,target/name)
        write_json(target/'sample_summary.json',summaries[split])
        write_json(target/'manifest.json',{'schema_version':OPTIMIZATION_SCHEMA_VERSION,'split':split,
                   'selected_study_ids':sorted(study_sets[split]),'selected_query_ids':sorted(query_sets[split]),'source_sha256':hashes})
    write_json(output/'manifest.json',prepared)
    return prepared
