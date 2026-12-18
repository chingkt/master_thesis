import pytest

from study_matcher import evaluation_timing as module
from study_matcher.io import read_json,write_jsonl


def test_timing_accumulates_resume_sessions_without_counting_pause_gaps(tmp_path,monkeypatch):
    clock=iter([0,2,12,20,100,105,115,125])
    monkeypatch.setattr(module.time,'perf_counter',lambda:next(clock))
    runs=tmp_path/'runs';directory=tmp_path/'experiment'
    write_jsonl(runs/'base/predictions.jsonl',[{'latency_seconds':2}])
    timer=module.EvaluationTiming(directory)
    with pytest.raises(KeyboardInterrupt):
        with timer.phase('evaluation_pipeline',arm='baseline',completed_before=0):
            raise KeyboardInterrupt()
    timer.finish('paused',runs_dir=runs,run_ids={'baseline':'base','c8':'new'},workers=8)
    write_jsonl(runs/'base/predictions.jsonl',[{'latency_seconds':2},{'latency_seconds':10}])
    timer=module.EvaluationTiming(directory)
    with timer.phase('evaluation_pipeline',arm='baseline',completed_before=1):pass
    timer.finish('completed',runs_dir=runs,run_ids={'baseline':'base','c8':'new'},workers=8)
    data=read_json(directory/'timing.json')
    assert data['total_recorded_session_seconds']==45
    assert data['arms']['baseline']['pipeline_wall_seconds']==20
    assert data['arms']['baseline']['saved_query_count']==2
    assert data['arms']['baseline']['mean_query_latency_seconds']==6
    assert data['arms']['baseline']['p95_query_latency_seconds']==pytest.approx(9.6)
    assert data['arms']['baseline']['summed_query_latency_seconds']==12
    assert data['incomplete_session_ids']==[]
    assert [p['status'] for p in data['phases']]==['paused','completed']
    assert (directory/'timing_report.md').exists()


def test_unclean_previous_session_is_reported_not_fabricated(tmp_path,monkeypatch):
    clock=iter([0,10,20])
    monkeypatch.setattr(module.time,'perf_counter',lambda:next(clock))
    first=module.EvaluationTiming(tmp_path)
    second=module.EvaluationTiming(tmp_path)
    second.finish('failed',runs_dir=tmp_path/'runs',run_ids={'baseline':'base'},workers=8)
    data=read_json(tmp_path/'timing.json')
    assert data['incomplete_session_ids']==[first.session['id']]
    assert data['total_recorded_session_seconds']==10
