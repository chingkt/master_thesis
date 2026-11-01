from pathlib import Path
import runpy


def probe():
    return runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/probe_analyst_reasoning.py'))


def test_default_omits_reasoning_but_explicit_values_reach_payload():
    p=probe()
    baseline=p['payload']('gemma','default',4096)
    assert 'reasoning_effort' not in baseline
    for effort in ('none','low','medium','high'):
        body=p['payload']('gemma',effort,4096)
        assert body['reasoning_effort']==effort
        assert body['messages']==baseline['messages']
        assert body['max_tokens']==baseline['max_tokens']


def test_response_reports_thinking_evidence_without_inferring_server_mode():
    p=probe()
    result=p['describe_response']({'choices':[{'message':{'content':'{"candidate":"B","arithmetic":9509}',
        'reasoning_content':'synthetic reasoning'},'finish_reason':'stop'}],
        'usage':{'completion_tokens_details':{'reasoning_tokens':123}}})
    assert result['synthetic_answer_correct'] and result['reasoning_field_present']
    assert result['reported_reasoning_tokens']==123
    unknown=p['describe_response']({'choices':[{'message':{'content':'no answer'}}]})
    assert unknown['reported_reasoning_tokens'] is None
    assert not unknown['synthetic_answer_correct']
