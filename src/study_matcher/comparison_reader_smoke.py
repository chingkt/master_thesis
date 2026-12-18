"""Small training-only live interface checks; never GEPA or prompt scoring claims."""
from datetime import datetime,timezone
from pathlib import Path
import json
import os
import time

from .comparison_reader_setup import (WORK,PAIR_DATASET,COMPARISON_SEED,MAIN_SEED,SELECTED,
    prepare_pairs,prepare_configs_and_seeds)
from .io import read_json,sha256_file,write_json


def run_check(config):
    from .pairwise_dataset import load_pairwise_dataset
    from .pairwise_optimization import PairwiseEvaluator
    from .comparison_optimization import ComparisonReflection
    from .comparison_analyst_model import create_reflection_lm
    from .execution_capture import recording_case,finish_case,CapturingHttpClient
    from openai import OpenAI
    import httpx
    manifest,splits=load_pairwise_dataset(PAIR_DATASET)
    train=splits['train']
    # Deterministic available-PDF examples spanning positive and negative pairs.
    wanted=['query:bibliographic_report:'+q for q in ['12380','14463','10881','10055','11369']]
    selected=[r for q in wanted for r in train if r['query_id']==q]
    for positive in [True,False,True,False,True]:
        if len(selected)>=5:break
        r=next(r for r in train if r not in selected and r['expected_same_study']==positive and r['input']['query_publication'].get('local_pdf'))
        selected.append(r)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory=WORK/'development_checks'/('comparison-reader-'+stamp)
    directory.mkdir(parents=True)
    write_json(directory/'fixture_manifest.json',{'split':'train','query_ids':[r['query_id'] for r in selected],
        'packet_sha256':[r['packet_sha256'] for r in selected],'dataset_manifest_sha256':sha256_file(PAIR_DATASET/'manifest.json'),
        'selection':'Fixed training cases where present, then deterministic positive/negative PDF-bearing fill; no validation cases.'})
    # Fail before task calls when the service is unavailable; never mine network
    # failures as clinical feedback for a new training run.
    try:
        response=httpx.get(config.agent.base_url.rstrip('/')+'/models',
            headers={'Authorization':'Bearer '+os.environ[config.agent.api_key_env]},timeout=15)
        response.raise_for_status()
        if config.agent.model not in {m['id'] for m in response.json()['data']}:
            raise ValueError('Configured Gemma model unavailable')
    except Exception as exc:
        write_json(directory/'summary.json',{'status':'blocked_service_unavailable','error':f'{type(exc).__name__}: {exc}',
            'training_cases_executed':0,'validation_cases':0,'new_generation_calls':0})
        write_json(WORK/'comparison_reader_readiness/comparison.json',{'status':'blocked_service_unavailable',
            'summary':str(directory/'summary.json')})
        raise
    evaluator=PairwiseEvaluator(config,directory/'evaluations')
    prompt=COMPARISON_SEED.read_text();feedback=[]
    for i,row in enumerate(selected,1):
        identity={'run_id':directory.name,'query_id':row['query_id'],'query_publication_id':row['input']['query_publication']['publication_id'],
            'config_hash':config.config_hash,'manager_sha256':'standalone-comparison','comparison_sha256':sha256_file(COMPARISON_SEED)}
        with recording_case(directory/'capture',identity) as capture:
            _,fb=evaluator.evaluate(prompt,row,phase='interface_check')
            record=evaluator.records[-1]
            finish_case(capture,{'status':'completed' if record['error'] is None else 'run_failed',
                'decision':record['output'],'token_usage':record['token_usage'],'error':record['error'],
                'latency_seconds':record['latency_seconds'],'provenance':{'events':record['trace_events']}})
        feedback.append(fb)
        print(f'Interface case {i}/5: {row["query_id"]}; {record["outcome"]}; model calls {record["model_attempts"]}',flush=True)
    lm=create_reflection_lm(config)
    # Retain the complete compatible-server HTTP exchange for this single reflection.
    lm.client.close()
    lm.client=OpenAI(base_url=config.agent.base_url,api_key=os.environ[config.agent.api_key_env],
        max_retries=0,timeout=180,http_client=CapturingHttpClient())
    token_check={}
    def checked_reflection(request):
        headers={'Authorization':'Bearer '+os.environ[config.agent.api_key_env]}
        with httpx.Client(headers=headers,timeout=90) as client:
            r=client.get(config.agent.base_url.rstrip('/')+'/models');r.raise_for_status()
            maximum=next(m['max_model_len'] for m in r.json()['data'] if m['id']==config.agent.model)
            r=client.post(config.agent.base_url.rsplit('/v1',1)[0]+'/tokenize',json={
                'model':config.agent.model,'messages':[{'role':'user','content':request}],'add_generation_prompt':True})
            r.raise_for_status();data=r.json();count=data.get('count',len(data.get('tokens',[])))
        token_check.update(input_tokens=count,request_chars=len(request),max_model_len=maximum,
            reserved_output_tokens=config.prompt_optimization.reflection_max_output_tokens,
            fits=count+config.prompt_optimization.reflection_max_output_tokens<=maximum)
        write_json(directory/'tokenizer_preflight.json',token_check)
        if not token_check['fits']:raise ValueError('Reflection context limit exceeded; no truncation, batch reduction or generation performed')
        identity={'run_id':directory.name,'query_id':'training-reflection-check','query_publication_id':'training-batch',
            'config_hash':config.config_hash,'manager_sha256':'not-applicable','comparison_sha256':sha256_file(COMPARISON_SEED)}
        started=time.monotonic()
        with recording_case(directory/'reflection_capture',identity) as capture:
            with capture.operation('model','reflection',{'request':request,'reasoning_effort':lm.effort,'model':lm.model}) as op:
                raw=lm(request);capture.response(op,'model','reflection',{'response_text':raw},elapsed_seconds=time.monotonic()-started)
            finish_case(capture,{'status':'completed','decision':None,'response_text':raw,'token_usage':{},'error':None,'latency_seconds':time.monotonic()-started})
        write_json(directory/'reflection_response.json',{'response_text':raw,'call_usage':lm.call_usage,'latency_seconds':time.monotonic()-started})
        return raw
    try:
        ComparisonReflection(checked_reflection,evaluator).reflect({'current_candidate':prompt},
            {'current_candidate':feedback},['current_candidate'])
    finally:
        lm.client.close()
    pdfs=[e for r in evaluator.records for e in r['trace_events'] if e['details'].get('tool')=='read_full_text_evidence']
    proposal=read_json(directory/'evaluations/proposals/001.json')
    from .optimization_strategy import parse_reflection_response
    try:
        parse_reflection_response(proposal['raw_response']); parseable=True
    except (ValueError, TypeError):
        parseable=False
    summary={'directory':str(directory),'training_cases':5,'validation_cases':0,'task_errors':sum(r['error'] is not None for r in evaluator.records),
        'pdf_calls':len(pdfs),'pdf_actors':sorted({e['actor'] for e in pdfs}),
        'pdf_statuses':[e['details']['result'].get('status') for e in pdfs],
        'reflection_token_check':token_check,'proposal_accepted_for_evaluation':proposal['accepted_for_evaluation'],
        'proposal_error':proposal['error'],'reflection_response_parseable':parseable,
        'reflection_usage':lm.call_usage,'performance_claim':'Interface check only; proposed prompt not evaluated or frozen.'}
    write_json(directory/'summary.json',summary)
    from .comparison_reader_setup import architecture_sources
    ready={'config_hash':config.config_hash,'seed_sha256':sha256_file(COMPARISON_SEED),
        'source_sha256':architecture_sources(),
        'dataset_manifest_sha256':sha256_file(PAIR_DATASET/'manifest.json'),'summary':str(directory/'summary.json'),
        'summary_sha256':sha256_file(directory/'summary.json'),'status':'passed' if summary['task_errors']==0 and pdfs and token_check['fits'] and parseable else 'inspect_results'}
    write_json(WORK/'comparison_reader_readiness/comparison.json',ready)
    print('Saved interface check: '+str(directory/'summary.json'),flush=True)
    return summary
