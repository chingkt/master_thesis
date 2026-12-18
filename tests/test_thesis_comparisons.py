import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from run_thesis_comparisons import calibration_curve, dense_top, indexed, extract
from thesis_baseline import ranking, select_saved
from thesis_ablation import variant, CONFIG, load_config
from study_matcher.io import write_jsonl, read_jsonl
from study_matcher.evidence import evidence_coverage_report


def test_calibration_ties_and_endpoints():
    rows = [dict(score=.8, study_id="a", expected_study_id=x) for x in ("a", None)]
    curve = calibration_curve(rows)
    assert len(curve) == 2
    assert [r["correct"] for r in curve] == [1,1]
    assert max(curve,key=lambda r:(r["correct"],-r["false_links"],r["threshold"]))["threshold"] > .8


def test_mask_and_wrong_rank_checks():
    with pytest.raises(ValueError):
        dense_top({"query_publication_excluded": False})
    with pytest.raises(ValueError):
        ranking([(1,"a",.3),(2,"a",.3)])
    assert select_saved({1:("a",.8)}, {1:("b",.9)}, 1) is None
    assert select_saved({1:("a",.8)}, {}, 10) is None
    with pytest.raises(ValueError):
        indexed([{"query_id":"q"}]*2)


def test_chronological_disclosure(tmp_path):
    def event(seq, tool, ids):
        return dict(sequence=seq,event_type="tool_execution",details=dict(tool=tool,
            result=[dict(rank=i,study_id=s,score=.5) for i,s in enumerate(ids,1)]))
    q=dict(query_id="q",expected_study_id="target")
    trace=dict(query_id="q",status="completed",provenance={"events":[
        event(2,"search_identifier_candidates",["a","target"]),
        event(1,"search_semantic_candidates",["a","b"])]})
    args=SimpleNamespace(queries=tmp_path/"q",traces=tmp_path/"t",output=tmp_path/"o")
    write_jsonl(args.queries,[q]);write_jsonl(args.traces,[trace])
    extract(args)
    assert list(read_jsonl(args.output))[0]["target_disclosure_position"] == 3
    write_jsonl(args.traces,[])
    with pytest.raises(ValueError):
        extract(args)


@pytest.mark.parametrize("arm,count,pdf,comparison", [("A",3,True,True),("B",6,True,True),
    ("C",7,False,True),("D",7,False,False),("E",2,True,True)])
def test_arm_coverage(arm,count,pdf,comparison):
    config=variant(load_config(CONFIG),arm)
    routes=set(config.retrieval.enabled_routes())
    if arm == "E":
        assert routes == {"identifier", "lexical"}
    assert len(routes)==count and config.evidence.full_text_enabled==pdf
    assert config.agent.comparison_enabled==comparison
    t=SimpleNamespace(search_depths=[10],search_routes_attempted=routes,required_search_routes=routes,
        search_results=[{"study_id":"s"}],inspected_study_ids={"s"},compared_study_ids={"s"} if comparison else set(),
        comparison_enabled=comparison,evidence_coverage_calls=1)
    assert evidence_coverage_report(t,config.evidence)["sufficient_for_create_new"]


def test_human_labels_hidden_and_wrong_existing_scored():
    from study_matcher.agent import agent_publication
    from study_matcher.metrics import evaluate_predictions
    pub={"title":"Trial","junior_decision":"S1","senior_decision":"NEW","consensus":"no",
         "junior_study_names":"secret candidate","expected_study_id":"source-id"}
    assert agent_publication(pub)=={"title":"Trial"}
    m=evaluate_predictions([dict(query_id="q",expected_decision="match_existing",expected_study_id="one")],
        [dict(query_id="q",status="completed",decision=dict(decision="match_existing",matched_study_id="two"))])
    assert (m["false_positive"],m["false_negative"],m["exact_outcome_accuracy"])==(1,1,0)


def test_arm_case_interrupt_and_resume(tmp_path, monkeypatch):
    import thesis_ablation as arm
    q={"query_id":"q","query_publication_id":"p","expected_study_id":"hidden"}
    store=SimpleNamespace(publications={"p":{"publication_id":"p"}},studies={})
    attempts=[]
    def run(config, pub, *args, **kwargs):
        assert pub=={"publication_id":"p"}
        attempts.append(1)
        if len(attempts)==1:
            raise KeyboardInterrupt()
        return dict(status="completed",decision={"decision":"create_new"},error=None,
                    tool_usage={},latency_seconds=1)
    monkeypatch.setattr(arm,"run_query",run)
    args=(tmp_path,"fingerprint",q,store,None,{"main":"c2","comparison":"c7"})
    with pytest.raises(KeyboardInterrupt):
        arm.run_case(*args)
    row=arm.run_case(*args)
    assert row["query_id"]=="q" and row["status"]=="completed"
    assert arm.run_case(*args)==row and len(attempts)==2


@pytest.mark.parametrize("arm",list("ABCDE"))
def test_development_case_tool_interface(arm):
    from langchain_core.messages import AIMessage
    from study_matcher.agent import run_query
    from test_study_matcher import RecordingToolModel, StubVectorStore, _agent_inputs
    config=variant(load_config(CONFIG),arm)
    query,studies,pubs=_agent_inputs()
    message=AIMessage(content="",tool_calls=[dict(name="CreateNewDecision",args=dict(
        decision="create_new",reason_codes=["no_match"],evidence_publication_ids=[]),id="done",type="tool_call")])
    model=RecordingToolModel(responses=[message])
    run_query(config,query,studies,pubs,StubVectorStore(),model=model)
    tools=set(model.bound_tool_names)
    assert ("search_semantic_candidates" in tools)==(arm not in {"B", "E"})
    assert ("search_participant_candidates" in tools)==(arm not in {"A", "E"})
    if arm == "E":
        assert {tool for tool in tools if tool.startswith("search_")} == {
            "search_identifier_candidates", "search_lexical_candidates",
        }
    assert ("verify_candidate_study" in tools)==(arm!="D")
    assert "read_full_text_evidence" not in tools


def test_baseline_only_looks_up_missing_and_resumes(tmp_path, monkeypatch):
    import thesis_ablation
    from thesis_baseline import baseline
    from study_matcher.io import write_json, read_json
    queries=tmp_path/"benchmark_queries.jsonl"
    index=tmp_path/"index_manifest.json"
    trace=tmp_path/"extracted.jsonl"
    threshold=tmp_path/"threshold.json"
    qs=[dict(query_id=q,query_publication_id=q,expected_study_id=None,expected_decision="create_new") for q in ("one","two")]
    write_jsonl(queries,qs)
    write_jsonl(trace,[dict(query_id=q,query_publication_id=q,dense={"1":["study",.8]} if q=="one" else {}) for q in ("one","two")])
    write_json(index,dict(collection_name="test"))
    write_json(threshold,dict(threshold=.9))
    calls=[]
    def search(pub,top_k):
        calls.append((pub,top_k))
        return []
    monkeypatch.setattr(thesis_ablation,"load_config",lambda _:SimpleNamespace(sample_dir=tmp_path))
    monkeypatch.setattr(thesis_ablation,"open_store",lambda _:SimpleNamespace(search=search,publications={"two":"second"}))
    args=SimpleNamespace(output=tmp_path/"out",queries=queries,index_manifest=index,
        extracted=trace,threshold=threshold,audit=[],execute=True)
    baseline(args)
    baseline(args)
    assert calls==[("second",10)]
    assert read_json(args.output/"metrics.json")["exact_outcome_accuracy"]==1
