"""Ten training-only main-agent executions and offline reflector/context previews."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import json
import statistics
import shutil
import os

from .agent import effective_manager_prompt
from .evidence import read_full_text_evidence
from .io import read_json, read_jsonl, sha256_file, sha256_text, canonical_json, write_json, write_jsonl, write_text
from .main_fulltext import CachedOnly, validate_index_readiness
from .optimization_candidate import candidate_hash
from .optimization_feedback import project_main_feedback, verify_main_projection, reflection_context
from .optimization_feedback import MAIN_FEEDBACK_FORMAT
from .optimization_strategy import RecordedReflection
from .prompt_optimization import PromptOptimizationEvaluator


def select_smoke_queries(queries, publications, diagnostics):
    """Fixed train-only diagnostic selection, enriched for PDFs and sparse abstracts."""
    failures = {r['query_id'] for r in diagnostics if r['outcome'] != 'correct'}
    eligible = [q for q in queries if publications[q['query_publication_id']].get('local_pdf')]
    order = lambda q: (bool(publications[q['query_publication_id']].get('abstract')),
                       sha256_text('main-fulltext-smoke-v1:' + q['query_id']))
    selected = {}
    for label, fail_count in [('match_existing',3),('create_new',2)]:
        failed = sorted([q for q in eligible if q['expected_decision'] == label and q['query_id'] in failures], key=order)
        controls = sorted([q for q in eligible if q['expected_decision'] == label and q['query_id'] not in failures], key=order)
        if len(failed) < fail_count or len(controls) < 5-fail_count:
            raise ValueError('Insufficient mapped training cases for fixed smoke design')
        selected[label] = failed[:fail_count] + controls[:5-fail_count]
    result = [q for pair in zip(selected['match_existing'],selected['create_new']) for q in pair]
    if len({q['source_study_id'] for q in result}) != 10:raise ValueError('Smoke studies must be distinct')
    return result


def without_snippets(value):
    """Size-only ablation; preserves decisions and does not simulate a full-text-off run."""
    if isinstance(value,dict):
        return {k:[] if k == 'snippets' and isinstance(v,list) else without_snippets(v) for k,v in value.items()}
    if isinstance(value,list):return [without_snippets(v) for v in value]
    if isinstance(value,str):
        try: parsed = json.loads(value)
        except (ValueError,TypeError):return value
        if isinstance(parsed,(dict,list)):
            stripped = without_snippets(parsed)
            if stripped != parsed:return canonical_json(stripped)
    return value


def measure_smoke_context(config, directory, batches):
    """Use the server's tokenizer, never an LLM completion or a guessed char/token ratio."""
    import httpx
    origin = config.agent.base_url.rsplit('/v1',1)[0]
    checks = []
    with httpx.Client(headers={'Authorization':'Bearer ' + os.environ[config.agent.api_key_env]},timeout=90) as client:
        response = client.get(config.agent.base_url.rstrip('/') + '/models');response.raise_for_status()
        model = next(r for r in response.json()['data'] if r['id'] == config.agent.model)
        maximum = model['max_model_len']
        for batch in batches:
            request = read_json(directory / f"batch-{batch['batch']}/reflection_requests/001.json")['request']
            response = client.post(origin + '/tokenize',json={'model':config.agent.model,
                'messages':[{'role':'user','content':request}],'add_generation_prompt':True})
            response.raise_for_status();data = response.json()
            count = data.get('count',len(data.get('tokens',[])))
            checks.append({'batch':batch['batch'],'case_count':batch['case_count'],'request_sha256':sha256_text(request),
                'request_chars':len(request),'input_tokens':count,'max_model_len':maximum,
                'reserved_output_tokens':config.prompt_optimization.reflection_max_output_tokens,
                'fits_with_output_allowance':count + config.prompt_optimization.reflection_max_output_tokens <= maximum,
                'method':'Configured Gemma /tokenize on chat message, no generation; reasoning effort may affect a few template tokens.'})
    result = {'checks':checks,'model':config.agent.model,'new_generation_calls':0}
    write_json(directory / 'tokenizer_preflight.json',result)
    return result


def run_smoke(config, *, main, comparison, check_id=None, reuse_check_id=None):
    validate_index_readiness(config)
    check_id = check_id or 'main-fulltext-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if Path(check_id).name != check_id or check_id in {'.','..'}:raise ValueError('Use a plain check ID')
    directory = config.paths.work_dir / 'development_checks' / check_id
    train = config.optimization_dataset_dir / 'train'
    queries = list(read_jsonl(train / 'benchmark_queries.jsonl'))
    publications = {r['publication_id']:r for r in read_jsonl(train / 'publication_profiles.jsonl')}
    diagnostics = list(read_jsonl(config.runs_dir / config.prompt_optimization.source_run / 'diagnostic_cases.jsonl'))
    selected = select_smoke_queries(queries,publications,diagnostics)
    candidate = {'manager':effective_manager_prompt(config,main.read_text()), 'comparison':comparison.read_text()}
    fixture = {'config_hash':config.config_hash,'dataset_manifest_sha256':sha256_file(config.optimization_dataset_dir / 'manifest.json'),
        'candidate_sha256':candidate_hash(candidate),'main_prompt_sha256':sha256_file(main),'comparison_prompt_sha256':sha256_file(comparison),
        'query_ids':[q['query_id'] for q in selected], 'queries':selected, 'split':'train',
        'selection':'Ten mapped training-only queries, five existing/five new, five historical failures/five controls, sparse abstracts preferred. Not representative.',
        'scope':f'Main-agent smoke executions only; no GEPA or validation evaluation. Reflection requests rendered offline with {config.prompt_optimization.reflection_minibatch_size} cases each.'}
    if (directory / 'fixture_manifest.json').exists() and read_json(directory / 'fixture_manifest.json') != fixture:
        raise ValueError('Existing smoke fixture differs')
    write_json(directory / 'fixture_manifest.json',fixture)
    print(f'Smoke artifacts: {directory}',flush=True)
    if reuse_check_id and not (directory / 'metric_evaluations.jsonl').exists():
        if Path(reuse_check_id).name != reuse_check_id or reuse_check_id in {'.','..'}:raise ValueError('Use a plain source check ID')
        old = config.paths.work_dir / 'development_checks' / reuse_check_id
        old_fixture = read_json(old / 'fixture_manifest.json')
        from .config import load_config
        source_config = load_config(config.config_path.parent / 'matcher.alessandro-main-broad-sol-c6-fulltext.toml')
        if old_fixture['config_hash'] != source_config.config_hash:raise ValueError('Source smoke config differs')
        for field in ['agent','embedding','retrieval','evidence','qdrant','dataset']:
            if getattr(config,field) != getattr(source_config,field):raise ValueError('Source smoke task settings differ')
        for name in ['candidate_sha256','query_ids','main_prompt_sha256','comparison_prompt_sha256']:
            if old_fixture[name] != fixture[name]:raise ValueError(f'Source smoke identity differs: {name}')
        source_rows = list(read_jsonl(old / 'metric_evaluations.jsonl'))
        if len(source_rows) != 10 or len({r['query_id'] for r in source_rows}) != 10:raise ValueError('Expected ten exact saved executions')
        for row in source_rows:
            for key in ['trace_path','feedback_projection_receipt']:
                src,dest = old / row[key],directory / row[key]
                dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
        write_jsonl(directory / 'metric_evaluations.jsonl',source_rows)
        write_json(directory / 'task_reuse.json',{'source_check':str(old.resolve()),'source_metrics_sha256':sha256_file(old / 'metric_evaluations.jsonl'),
            'source_config_hash':source_config.config_hash,'target_config_hash':config.config_hash,'reused_evaluations':10,
            'policy':'Exact task configuration, frozen prompts and query identity; only optimizer batch/iteration settings changed. No new task executions.'})
    preflight = []
    for q in selected:
        result = read_full_text_evidence(config,publications[q['query_publication_id']],
                   question='participants patients trial sample treatment randomized recruitment follow up outcomes')
        preflight.append({'query_id':q['query_id'],'publication_id':q['query_publication_id'],'result':result})
    write_json(directory / 'local_pdf_checks.json',preflight)
    print('Local PDF checks:',dict(Counter(r['result']['status'] for r in preflight)),flush=True)
    evaluator = PromptOptimizationEvaluator(config,directory,embedding_client=CachedOnly(),components=('manager',))
    existing = list(read_jsonl(evaluator.records_path)) if evaluator.records_path.exists() else []
    if any(r['candidate_sha256'] != candidate_hash(candidate) or r['split'] != 'train' or r['evaluation_phase'] != 'fulltext_smoke' for r in existing):
        raise ValueError('Smoke directory contains incompatible evaluations')
    records = {r['query_id']:r for r in existing}
    if len(records) != len(existing) or not set(records) <= set(fixture['query_ids']):
        raise ValueError('Unexpected/duplicate smoke evaluations')
    def evaluate(q):
        evaluator.evaluate(candidate,{'example_id':'train:' + q['query_id'],'split':'train','query_id':q['query_id']},evaluation_phase='fulltext_smoke')
        return q['query_id']
    missing = [q for q in selected if q['query_id'] not in records]
    with ThreadPoolExecutor(max_workers=min(3,config.agent.evaluation_workers)) as pool:
        for future in as_completed([pool.submit(evaluate,q) for q in missing]):
            query_id = future.result()
            print(f'Completed training smoke case {query_id}',flush=True)
    records = {r['query_id']:r for r in read_jsonl(evaluator.records_path)}
    ordered = [records[q['query_id']] for q in selected]
    context = evaluator.contexts['train']
    summary_cases = []
    ablated = {}
    for record in ordered:
        trace = read_json(directory / record['trace_path'])
        if record.get('reflection_feedback', {}).get('format') != MAIN_FEEDBACK_FORMAT:
            if not reuse_check_id:
                raise ValueError('Preserve old smoke artifacts; use a new check ID with --reuse-smoke-from to reproject saved tasks')
            verify_main_projection(record,trace,record['reflection_feedback'],
                read_json(directory / record['feedback_projection_receipt']),context=context,max_depth=config.agent.max_search_depth)
            case, fresh_receipt = project_main_feedback(record,trace,context=context,
                max_depth=config.agent.max_search_depth,forbidden_identifiers=evaluator.forbidden_identifiers)
            record['reflection_feedback'] = case
            write_json(directory / record['feedback_projection_receipt'],fresh_receipt)
        events = trace['result']['provenance']['events']
        pdf_calls = [e['details'] for e in events if e['event_type'] == 'tool_execution' and e['details'].get('tool') == 'read_full_text_evidence']
        comparison_inputs = [e['details'].get('input') or {} for e in events if e['event_type'] == 'comparison_started']
        def snippets(value):
            if isinstance(value,dict):
                return sum(len(v) for k,v in value.items() if k == 'snippets' and isinstance(v,list)) + sum(snippets(v) for k,v in value.items() if k != 'snippets')
            if isinstance(value,list):return sum(snippets(v) for v in value)
            return 0
        receipt = read_json(directory / record['feedback_projection_receipt'])
        verify_main_projection(record,trace,record['reflection_feedback'],receipt,context=context,max_depth=config.agent.max_search_depth)
        alternative_trace = without_snippets(deepcopy(trace))
        alternative, alt_receipt = project_main_feedback(record,alternative_trace,context=context,max_depth=config.agent.max_search_depth,forbidden_identifiers=evaluator.forbidden_identifiers)
        verify_main_projection(record,alternative_trace,alternative,alt_receipt,context=context,max_depth=config.agent.max_search_depth)
        ablated[record['query_id']] = alternative
        row = {'query_id':record['query_id'],'outcome':record['diagnosis']['outcome'],'score':record['score'],
            'status':record['status'],'fulltext_calls':len(pdf_calls),
            'fulltext_statuses':dict(Counter(d.get('result',{}).get('status','unknown') for d in pdf_calls)),
            'retrieved_snippets':sum(len(d.get('result',{}).get('snippets',[])) for d in pdf_calls),
            'comparison_calls_receiving_snippets':sum(snippets(i.get('targeted_full_text_evidence',{})) > 0 for i in comparison_inputs),
            'feedback_chars':len(canonical_json(record['reflection_feedback'])),
            'token_usage':record['token_usage'],'latency_seconds':record['latency_seconds'],'retention_verified':True}
        summary_cases.append(row)
    # New check directories may reproject copied historical task executions only;
    # original execution traces and source check directories remain unchanged.
    write_jsonl(evaluator.records_path, ordered)
    batches = []
    minibatch = config.prompt_optimization.reflection_minibatch_size
    for offset in range(0,len(ordered),minibatch):
        group = ordered[offset:offset+minibatch]
        feedback = [r['reflection_feedback'] for r in group]
        target = directory / f'batch-{offset//minibatch+1}'
        request = RecordedReflection(None,reflection_context(config),target,render_only=True).reflect(candidate,{'manager':feedback},['manager'])
        counterfactual = RecordedReflection(None,reflection_context(config),target / 'size_only_without_snippets',render_only=True).reflect(
            candidate,{'manager':[ablated[r['query_id']] for r in group]},['manager'])
        batches.append({'batch':offset//minibatch+1,'case_count':len(group),'query_ids':[r['query_id'] for r in group],
            'request_chars':len(request),'feedback_chars':len(canonical_json(feedback)),
            'without_snippets_request_chars':len(counterfactual),'direct_snippet_size_difference_chars':len(request)-len(counterfactual),
            'scope':'Formatting-only snippet ablation; same actual decisions/trace structure, not a rerun with full text disabled.'})
    summary = {'scope':fixture['scope'],'dataset':str(config.optimization_dataset_dir),'candidate_sha256':candidate_hash(candidate),
        'training_cases':10,'reflection_batches':batches,'mean_request_chars':statistics.mean(b['request_chars'] for b in batches),
        'mean_case_feedback_chars':statistics.mean(c['feedback_chars'] for c in summary_cases),
        'cases':summary_cases,'local_pdf_statuses':dict(Counter(r['result']['status'] for r in preflight)),
        'fulltext_tool_calls':sum(c['fulltext_calls'] for c in summary_cases),
        'comparison_calls_receiving_snippets':sum(c['comparison_calls_receiving_snippets'] for c in summary_cases),
        'outcomes':dict(Counter(c['outcome'] for c in summary_cases)),
        'all_retention_checks_passed':True,'new_main_agent_evaluations':len(missing),'new_embedding_calls':0,'new_reflection_calls':0,'new_gepa_runs':0}
    summary['tokenizer_preflight'] = measure_smoke_context(config,directory,batches)
    write_json(directory / 'summary.json',summary)
    write_json(config.optimization_dataset_dir / 'smoke_readiness.json',{'config_hash':config.config_hash,
        'dataset_manifest_sha256':sha256_file(config.optimization_dataset_dir / 'manifest.json'),
        'model':config.agent.model,'feedback_format':MAIN_FEEDBACK_FORMAT,
        'passes_context_preflight':all(r['fits_with_output_allowance'] for r in summary['tokenizer_preflight']['checks']),
        'feedback_source_sha256':{name:sha256_file(Path(__file__).with_name(name)) for name in ['optimization_feedback.py','optimization_strategy.py']},
        'artifact_sha256':{str((directory / name).resolve()):sha256_file(directory / name) for name in ['summary.json','tokenizer_preflight.json','fixture_manifest.json']},
        'training_cases':10,'query_ids':fixture['query_ids'],'fulltext_tool_calls':summary['fulltext_tool_calls'],
        'token_checks':summary['tokenizer_preflight']['checks'],'status':'sample_context_checks_passed' if all(r['fits_with_output_allowance'] for r in summary['tokenizer_preflight']['checks']) else 'context_policy_decision_pending'})
    lines = ['# Main-agent full-text smoke check','',fixture['selection'],'',
        '| Batch | Cases | Request characters | Feedback characters | Size without snippet text |','|---|---:|---:|---:|---:|']
    for b in batches:lines.append(f"| {b['batch']} | {b['case_count']} | {b['request_chars']:,} | {b['feedback_chars']:,} | {b['without_snippets_request_chars']:,} |")
    lines += ['',f"Mean request: {summary['mean_request_chars']:,.0f} characters. Full-text calls: {summary['fulltext_tool_calls']}; comparisons receiving snippets: {summary['comparison_calls_receiving_snippets']}.",
        '', 'Snippet removal is a size-only counterfactual. It does not measure how full text changes decisions, search behavior or accuracy. Ten selected training cases do not establish representative request size or performance.',
        '', 'Actual Gemma main-agent/subagent executions; reflector requests rendered offline. No GEPA, analyst, paid embeddings or reflection calls.']
    write_text(directory / 'report.md','\n'.join(lines)+'\n')
    return {'report':str(directory / 'report.md'),**{k:summary[k] for k in ['mean_request_chars','fulltext_tool_calls','comparison_calls_receiving_snippets','outcomes']}}
