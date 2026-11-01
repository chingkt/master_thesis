from pathlib import Path
from types import SimpleNamespace
import os
from study_matcher.io import write_json,write_jsonl,read_jsonl
from study_matcher.optimization_resume import fork_checkpoint,restore_strategy,restore_lm_usage


def test_checkpoint_fork_excludes_later_evaluations_and_keeps_source(tmp_path,monkeypatch):
    from gepa.core.state import GEPAState
    source=tmp_path/'source';target=tmp_path/'continued'
    checkpoint=source/'gepa/gepa_state.bin';checkpoint.parent.mkdir(parents=True);checkpoint.write_bytes(b'fake')
    os.utime(checkpoint,ns=(2000000000,2000000000))
    monkeypatch.setattr(GEPAState,'load',lambda _:SimpleNamespace(i=0,total_num_evals=328))
    rows=[]
    for name,stamp in [('early',1000000000),('outage',3000000000)]:
        trace=source/f'evaluation_traces/{name}.json';write_json(trace,{});os.utime(trace,ns=(stamp,stamp))
        cache=source/f'gepa/fitness_cache/{name}.pkl';cache.parent.mkdir(exist_ok=True);cache.write_bytes(b'data');os.utime(cache,ns=(stamp,stamp))
        rows.append({'trace_path':f'evaluation_traces/{name}.json','example_id':name})
    write_jsonl(source/'metric_evaluations.jsonl',rows)
    write_jsonl(source/'proposal_decisions.jsonl',[{'iteration':1},{'iteration':2}])
    result=fork_checkpoint(source,target)
    assert result['retained_evaluations']==result['interrupted_evaluations']==1
    assert len(list(read_jsonl(source/'metric_evaluations.jsonl')))==2
    assert [r['example_id'] for r in read_jsonl(target/'metric_evaluations.jsonl')]==['early']
    assert (source/'gepa/fitness_cache/outage.pkl').exists()
    assert not (target/'gepa/fitness_cache/outage.pkl').exists()
    assert list(read_jsonl(target/'proposal_decisions.jsonl'))==[{'iteration':1}]


def test_restores_proposal_number_replay_and_actual_token_receipts(tmp_path):
    write_json(tmp_path/'proposals/002.json',{'proposal_number':2,'component':'manager',
        'candidate_prompts':{'manager':'changed','comparison':'frozen'}})
    write_jsonl(tmp_path/'proposal_decisions.jsonl',[{'paired_scores':[{'example_id':'x','parent':0,'candidate':1}],
        'replay':{'example_ids':['y'],'parent_scores':[1],'candidate_scores':[1],'fixed_ids':[]},'accepted':True,'fixed_ids':['x']}])
    strategy=SimpleNamespace(seen_replacements=set());acceptance=SimpleNamespace(successes=set(),fixes=set())
    restore_strategy(strategy,acceptance,tmp_path)
    assert strategy.proposal_count==2 and acceptance.fixes=={'x'} and acceptance.successes=={'x','y'}
    lm=SimpleNamespace(total_tokens_in=0,total_tokens_out=0,total_reasoning_tokens=0,total_cached_input_tokens=0,cached_usage_calls=0,call_usage=[])
    restore_lm_usage(lm,[{'usage':{'prompt_tokens':100,'completion_tokens':50,'completion_tokens_details':{'reasoning_tokens':40}}}])
    assert lm.total_tokens_in+lm.total_tokens_out==150 and lm.total_reasoning_tokens==40
