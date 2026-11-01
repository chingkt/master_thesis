from dataclasses import replace
import json

from langchain_core.messages import AIMessage

from study_matcher.agent import MANAGER_PROMPT, MANAGER_ONLY_CONTRACT, effective_manager_prompt, run_query
from study_matcher.dataset import build_publication_profile, refresh_publication_identifiers
from study_matcher.optimization_feedback import behavior_feedback, evidence_feedback, reflection_context
from study_matcher.retrieval import PublicationEvidenceIndex
from test_study_matcher import _config, _agent_inputs, RecordingToolModel, StubVectorStore


def test_author_registry_identifier_retrieval_preserves_vectors(tmp_path):
    config = _config(tmp_path)
    original = {"publication_id": "pub:q", "publication_type": "bibliographic_report", "title": "Trial", "abstract": "Study", "authors": ["NCT00158366"]}
    q = build_publication_profile(config, original)
    without = build_publication_profile(config, {**original, "authors": []})
    assert q["registration_ids"] == ["NCT00158366"]
    assert q["embedding_text_sha256"] == without["embedding_text_sha256"]
    companion = refresh_publication_identifiers({**q, "publication_id": "pub:companion", "registration_ids": []})
    index = PublicationEvidenceIndex({"pub:q": q, "pub:companion": companion}, {"study:x": {"publication_ids": ["pub:q", "pub:companion"]}})
    hits = index.identifier_search(q)
    assert hits[0]["study_id"] == "study:x"
    assert "pub:q" not in str(hits)


def test_manager_only_inspects_multiple_complete_candidates_without_subagent(tmp_path):
    config = _config(tmp_path)
    config = replace(config, agent=replace(config.agent, comparison_enabled=False))
    query, studies, publications = _agent_inputs()
    full_abstract = "Detailed evidence. " * 1500
    publications["pmid:companion"]["abstract"] = full_abstract
    studies["study:candidate"]["publication_ids"] += ["pmid:query", "pmid:missing"]
    for i in range(10):
        pid = f"pub:{i}"
        publications[pid] = {"publication_id": pid, "title": f"Report {i}", "abstract": full_abstract, "registration_ids": ["NCT00158366"]}
        studies["study:candidate"]["publication_ids"].append(pid)
    studies["study:other"] = {"study_id": "study:other", "publication_ids": ["pub:0"]}

    class Store(StubVectorStore):
        def search(self, query_publication, *, top_k):
            return super().search(query_publication, top_k=top_k) + [{"rank": 2, "study_id": "study:other", "score": .8, "publication_hits": [{"publication_id": "pub:0"}]}]

    def call(name, args, i):
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": str(i), "type": "tool_call"}])

    model = RecordingToolModel(responses=[
        call("search_semantic_candidates", {"rationale": "Find candidates", "top_k": 5}, 1),
        call("get_candidate_study", {"study_id": "study:candidate", "rationale": "Inspect evidence"}, 2),
        call("get_candidate_study", {"study_id": "study:other", "rationale": "Compare another plausible study"}, 3),
        call("MatchExistingDecision", {"decision": "match_existing", "matched_study_id": "study:candidate", "evidence_publication_ids": ["pmid:companion"], "reason_codes": ["same_trial"]}, 4),
    ])
    result = run_query(config, query, studies, publications, Store(), model=model)
    assert result["status"] == "completed"
    assert "compare_candidate_studies" not in model.bound_tool_names
    assert result["tool_usage"]["comparison_agent_calls"] == 0
    assert result["tool_usage"]["candidate_detail_calls"] == 2
    events = [e["details"]["result"] for e in result["provenance"]["events"] if e.get("event_type") == "tool_execution" and e["details"].get("tool") == "get_candidate_study"]
    detail = events[0]
    assert len(detail["publications"]) == 11
    assert all(p["publication_id"] != "pmid:query" for p in detail["publications"])
    assert detail["publications"][0]["abstract"] == full_abstract
    assert detail["missing_publication_ids"] == ["pmid:missing"]
    assert detail["characteristics"] == studies["study:candidate"]["characteristics"]
    assert result["provenance"]["final_evidence_coverage"]["checks"]["inspected_candidates_compared"] is True
    assert MANAGER_ONLY_CONTRACT in effective_manager_prompt(config, MANAGER_PROMPT)
    assert effective_manager_prompt(config, effective_manager_prompt(config, MANAGER_PROMPT)).count(MANAGER_ONLY_CONTRACT) == 1
    assert "compare_candidate_studies" not in reflection_context(config)["tools"]


def test_reflection_keeps_late_dimensions_and_reports_route_gaps():
    dimensions = ["population", "intervention", "comparator", "outcomes", "design", "sample_size", "authors", "dates", "trial_identifiers", "full_text", "other"]
    result = {"provenance": {"events": [{"event_type": "tool_execution", "details": {"tool": "compare_candidate_studies", "result": {"dimension_assessments": [{"study_id": "study:x", "dimension": dim, "judgment": "unknown", "evidence": ["long " * 3000]} for dim in dimensions]}}}]}}
    case = {"expected_decision": "match_existing", "evidence": {"searched_route_depths": {"lexical": 5}, "target_route_ranks": {"lexical": 12, "dense": 3}, "target_disclosed": False}}
    behavior = behavior_feedback(case, result, 50)
    assert behavior["reachable_target_routes_not_called"] == {"dense": 3}
    assert behavior["target_routes_stopped_too_early"]["lexical"] == {"requested_depth": 5, "target_rank": 12}
    payload = evidence_feedback(publication={}, query={"query_publication_id": "q"}, result=result, case=case, context={"publications": {}, "studies": {}}, forbidden_identifiers=["study:x"], max_chars=12000, reviewed_note=None)
    assert len(payload) <= 12000
    judgments = json.loads(payload)["comparison_judgments"]
    assert set(next(iter(judgments.values()))) == set(dimensions)
    assert "study:x" not in payload


def test_disabled_comparison_is_not_diagnosed_as_missing_subagent():
    from test_matcher_failure_analysis import _classify, _trace
    trace = _trace()
    prediction = {**trace, "status": "completed", "tool_usage": {"comparison_enabled": False}}
    case = _classify(trace, prediction=prediction)
    assert case["primary_cause"] == "final_decision_failure"
    assert case["subtype"] == "manager_direct_identity_error"


def test_invalid_candidate_id_suggests_only_disclosed_ids_and_can_recover(tmp_path):
    config = _config(tmp_path)
    config = replace(config, agent=replace(config.agent, comparison_enabled=False))
    query, studies, publications = _agent_inputs()
    model = RecordingToolModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "search_semantic_candidates", "args": {"rationale": "Find candidates", "top_k": 5}, "id": "search", "type": "tool_call"}]),
        AIMessage(content="", tool_calls=[{"name": "get_candidate_study", "args": {"study_id": "study:canddate", "rationale": "Inspect candidate"}, "id": "typo", "type": "tool_call"}]),
        AIMessage(content="", tool_calls=[{"name": "get_candidate_study", "args": {"study_id": "study:candidate", "rationale": "Use the exact suggested ID"}, "id": "fixed", "type": "tool_call"}]),
        AIMessage(content="", tool_calls=[{"name": "MatchExistingDecision", "args": {"decision": "match_existing", "matched_study_id": "study:candidate", "evidence_publication_ids": ["pmid:companion"], "reason_codes": ["same_study"]}, "id": "done", "type": "tool_call"}]),
    ])
    result = run_query(config, query, studies, publications, StubVectorStore(), model=model)
    events = [e for e in result["provenance"]["events"] if e["event_type"] == "tool_execution" and e["details"].get("tool") == "get_candidate_study"]
    error = events[0]["details"]["result"]
    assert error["similar_discovered_study_ids"] == ["study:candidate"]
    assert "publications" not in error  # Never silently select a fuzzy match.
    assert result["status"] == "completed"
    assert result["tool_usage"]["candidate_detail_calls"] == 1


def test_manager_contract_is_idempotent_after_line_wrapping(tmp_path):
    config = _config(tmp_path)
    config = replace(config, agent=replace(config.agent, comparison_enabled=False),
                     evidence=replace(config.evidence, full_text_enabled=False))
    wrapped = MANAGER_PROMPT + "\n\n" + " ".join(MANAGER_ONLY_CONTRACT.split())
    assert effective_manager_prompt(config, wrapped) == wrapped
