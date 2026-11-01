from __future__ import annotations

import json
from copy import deepcopy
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from study_matcher.io import read_json, write_json, write_jsonl
from study_matcher.optimization_analysis import ArtifactFailureAnalyst, TrainingArtifacts, _json_response
from study_matcher.optimization_candidate import candidate_hash
from study_matcher.optimization_strategy import RecordedReflection, parse_reflection_response

SAVED_RESPONSES = read_json(Path(__file__).parent / "fixtures/matcher/optimizer_response_regressions_v6.json")["cases"]


@pytest.mark.parametrize("item", SAVED_RESPONSES, ids=lambda item: f"{item['kind']}-{item['proposal']}")
def test_saved_run_response_regressions(item):
    if item["kind"] == "writer":
        payload, normalized = parse_reflection_response(item["raw_response"])
        original = _json_response(item["raw_response"])
        assert payload["prompt"] == original["prompt"]  # Never rewrite the actual candidate.
        assert normalized == (["preserve_list_to_text"] if isinstance(original["preserve"], list) else [])
        return
    artifacts = SimpleNamespace(reads=item["reads"], case_artifacts={
        row["artifact"]: row["artifact"].split("/")[0] for row in item["reads"] if row["artifact"].startswith("CASE_ID_")
    })
    value = _json_response(item["raw_response"])
    if not item["expected_valid"]:
        with pytest.raises(ValueError, match="suggested_change"):
            ArtifactFailureAnalyst._validate_report(value, artifacts)
        return
    report = ArtifactFailureAnalyst._validate_report(value, artifacts)
    assert report["findings"]
    for finding in report["findings"]:
        assert finding["supporting_case_count"] == len(set(finding["case_ids"]))
        assert all(e["read_id"] in {r["read_id"] for r in item["reads"]} for e in finding["evidence"])


def _fixture(tmp_path: Path):
    parent = candidate_hash("parent")
    context = {"queries": {}, "publications": {}, "studies": {}, "index": {}, "retrieval": {}}
    records = []
    for query_id, outcome in (("q1", "missed_existing_study"), ("q2", "correct"), ("val", "VALIDATION_SECRET")):
        query = {"query_id": query_id, "query_publication_id": f"pub-{query_id}", "expected_study_id": "study-1"}
        split = "validation" if query_id == "val" else "train"
        trace = {"query": {**query, "split": split}, "candidate_sha256": parent,
                 "result": {"events": [{"message": "stopped before target"}], "complete_abstract": "x" * 20000}}
        trace_path = f"evaluation_traces/{query_id}.json"
        write_json(tmp_path / trace_path, trace)
        row = {"candidate_sha256": parent, "query_id": query_id, "split": split,
               "score": 1 if outcome == "correct" else 0, "trace_path": trace_path,
               "reflection_feedback": {"outcome": outcome, "failure_cause": None if outcome == "correct" else "search_orchestration_failure",
                    "behavior": {"target_disclosed": outcome == "correct", "reachable_target_routes_not_called": {"semantic": 3}}}}
        records.append(row)
        if split == "train":
            context["queries"][query_id] = query
            context["publications"][f"pub-{query_id}"] = {"title": "Example", "abstract": "full stored abstract"}
            context["index"][query_id] = {"target_rank": 3}
            context["retrieval"][query_id] = {"routes": {"semantic": 3}}
    # q1 has repeats, and a different candidate has separate failures.
    records.insert(0, {**deepcopy(records[0]), "score": -1})
    records.append({**deepcopy(records[0]), "candidate_sha256": "different-version", "query_id": "q2"})
    write_jsonl(tmp_path / "metric_evaluations.jsonl", records)
    context["studies"]["study-1"] = {"publication_ids": ["pub-q1", "pub-q2"]}
    return parent, context


def _artifacts(tmp_path):
    parent, context = _fixture(tmp_path)
    return TrainingArtifacts(tmp_path, parent, context, {"q1", "q2"}, {})


def test_pairwise_verification_available_in_analyst_comparison_section(tmp_path):
    parent, context = _fixture(tmp_path)
    path = tmp_path / 'evaluation_traces/q1.json'
    trace = read_json(path)
    events = [
        {'event_type': 'comparison_started', 'details': {'input': {'candidate_study': {'study_id': 'study-1'}}}},
        {'event_type': 'tool_execution', 'details': {'tool': 'verify_candidate_study',
         'arguments': {'study_id': 'study-1'}, 'result': {'same_study': False, 'insufficient_evidence': True}}},
        {'event_type': 'comparison_completed', 'details': {'result': {'same_study': False}}},
        {'event_type': 'tool_execution', 'details': {'tool': 'search_semantic_candidates'}},
    ]
    trace['result']['provenance'] = {'events': events}
    write_json(path, trace)
    artifacts = TrainingArtifacts(tmp_path, parent, context, {'q1', 'q2'}, {})
    case = next(row for row in artifacts.case_index if row['outcome'] != 'correct')['case_id']
    evidence = artifacts._value(f'{case}/comparison')
    assert evidence == events[:3]
    assert evidence[1]['details']['result']['insufficient_evidence'] is True


def test_snapshot_separates_versions_splits_and_repeated_measurements(tmp_path):
    artifacts = _artifacts(tmp_path)
    assert artifacts.counts["observed_training_cases"] == 2
    assert artifacts.counts["evaluation_records"] == 3
    assert artifacts.counts["cases_with_variable_scores"] == 1
    assert artifacts.counts["outcomes"] == {"missed_existing_study": 1, "correct": 1}
    assert artifacts.counts["uncalled_reachable_routes"] == {"semantic": 1}
    for name in artifacts.artifacts:
        assert "VALIDATION_SECRET" not in artifacts.read(name, 0, 100000)["text"]
    with pytest.raises(ValueError, match="Unknown artifact"):
        artifacts.read("../metric_evaluations.jsonl", 0, 100)


def test_full_trace_pagination_and_metadata_search(tmp_path):
    artifacts = _artifacts(tmp_path)
    trace_id = artifacts.case_index[0]["evaluation_artifacts"][-1]
    first = artifacts.read(trace_id, 0, 2000)
    assert first["next_offset"] == 2000
    second = artifacts.read(trace_id, first["next_offset"], 2000)
    assert second["offset"] == 2000
    assert first["sha256"] == second["sha256"]
    found = artifacts.read(trace_id, 0, 1000, "stopped before target")
    assert found["text"].startswith("stopped before target")
    assert artifacts.read(trace_id, 0, 1000, "missing phrase")["found"] is False
    assert "full stored abstract" in artifacts.read("training_corpus/publications", 0, 1000, "pub-q2")["text"]
    focused = artifacts.read(trace_id, 0, 1000, pointer="/trace/result/events/0")
    assert "stopped before target" in focused["text"]
    assert focused["next_offset"] is None
    assert "complete_abstract" not in focused["text"]


def test_response_parser_accepts_one_fenced_payload_but_rejects_missing_text():
    assert _json_response('Here is the requested object:\n```json\n{"action":"read"}\n```') == {"action": "read"}
    with pytest.raises(ValueError, match="no text"):
        _json_response(None)


@pytest.mark.parametrize("bad_path", ["../secret.json", "evaluation_traces/link.json"])
def test_trace_cannot_escape_allowlist(tmp_path, bad_path):
    artifacts = _artifacts(tmp_path)
    secret = tmp_path / "secret.json"
    write_json(secret, {"secret": "never read"})
    (tmp_path / "evaluation_traces/link.json").symlink_to(secret)
    with pytest.raises(ValueError, match="outside"):
        artifacts._evaluation(tmp_path, {"trace_path": bad_path})


def test_trace_identity_checked_before_returning_content(tmp_path):
    artifacts = _artifacts(tmp_path)
    with pytest.raises(ValueError, match="identity/split"):
        artifacts._evaluation(tmp_path, {"trace_path": "evaluation_traces/val.json",
                                        "candidate_sha256": candidate_hash("parent"), "query_id": "q1"})


def _finish(case_id, artifact):
    return {"action": "finish", "findings": [{"title": "Search stopped early", "explanation": "Target was not reached.",
            "case_ids": [case_id, case_id], "evidence": [{"artifact": artifact, "quote": "stopped before target"}],
            "evidence_basis": "mixed", "visibility_claims": [],
            "confidence": "medium", "prompt_actionable": True, "suggested_change": "Consider deeper inspection when ambiguous."}],
            "preserve": ["Keep supported exact matches."], "uncertainties": ["This is one selected failure."]}


def test_analyst_reads_then_reports_and_reflection_receives_report(tmp_path):
    parent, context = _fixture(tmp_path)
    art = TrainingArtifacts(tmp_path, parent, context, {"q1", "q2"}, {})
    case_id = art.case_index[0]["case_id"]
    trace_id = art.case_index[0]["evaluation_artifacts"][-1]
    responses = iter([
        {"action": "read", "requests": [{"artifact": trace_id, "find": "stopped before target", "limit": 1000}]},
        {**_finish(case_id, trace_id), "findings": [{**_finish(case_id, trace_id)["findings"][0],
            "evidence": [{"read_id": "READ_3"}]}]},  # Automatic visible evidence for the failure.
    ])
    analyst = ArtifactFailureAnalyst(lambda prompt: json.dumps(next(responses)), tmp_path, context, {"q1", "q2"}, {}, max_calls=3)
    prompts = []
    def writer(prompt):
        prompts.append(prompt)
        return json.dumps({"failure_pattern": "depth", "proposed_change": "inspect", "expected_effect": "recover",
                           "regression_risk": "extra calls", "preserve": "supported matches", "prompt": "replacement"})
    strategy = RecordedReflection(writer, {}, tmp_path, analyst=analyst)
    strategy.reflect({"current_candidate": "parent"}, {"current_candidate": [{"split": "train", "outcome": "correct"}]}, ["current_candidate"])
    report = read_json(tmp_path / "failure_analysis/001/report.json")
    assert report["status"] == "complete"
    assert report["llm_calls"] == 2
    assert report["analysis"]["findings"][0]["supporting_case_count"] == 1
    assert "SEPARATE TRAINING ARTIFACT ANALYSIS" in prompts[0]
    assert "Search stopped early" in prompts[0]
    assert "VALIDATION_SECRET" not in prompts[0]
    assert read_json(tmp_path / "proposals/001.json")["failure_analysis_report"] == "failure_analysis/001/report.json"


def test_fabricated_citations_and_unread_cases_rejected(tmp_path):
    art = _artifacts(tmp_path)
    case_id = art.case_index[0]["case_id"]
    trace_id = art.case_index[0]["evaluation_artifacts"][-1]
    value = _finish(case_id, trace_id)
    with pytest.raises(ValueError, match="actually read"):
        ArtifactFailureAnalyst._validate_report(value, art)
    art.read(trace_id, 0, 50000)
    value["findings"][0]["case_ids"].append(art.case_index[1]["case_id"])
    with pytest.raises(ValueError, match="Every supporting case"):
        ArtifactFailureAnalyst._validate_report(value, art)


def test_read_citations_resolve_to_verified_sections_and_counts(tmp_path):
    art = _artifacts(tmp_path)
    case_id = art.case_index[0]["case_id"]
    trace_id = art.case_index[0]["evaluation_artifacts"][-1]
    read = art.read(trace_id, 0, 1000, pointer="/a_overview")
    value = _finish(case_id, trace_id)
    value["findings"][0]["evidence"] = [{"read_id": read["read_id"]}]
    value["findings"][0]["supporting_case_count"] = 999  # Model cannot set the count.
    result = ArtifactFailureAnalyst._validate_report(value, art)
    finding = result["findings"][0]
    assert finding["supporting_case_count"] == 1
    assert finding["evidence"][0]["sha256"] == read["sha256"]
    assert finding["evidence"][0]["pointer"] == "/a_overview"
    assert finding["evidence"][0]["chars"] == len(read["text"])
    with pytest.raises(ValueError, match="already read"):
        art.read(trace_id, 0, 500, pointer="/a_overview")
    value["findings"][0]["evidence"] = [{"read_id": "READ_999"}]
    with pytest.raises(ValueError, match="Unknown or non-case"):
        ArtifactFailureAnalyst._validate_report(value, art)
    index_read = art.read("cases", 0, 1000)
    value["findings"][0]["evidence"] = [{"read_id": index_read["read_id"]}]
    with pytest.raises(ValueError, match="Unknown or non-case"):
        ArtifactFailureAnalyst._validate_report(value, art)


@pytest.mark.parametrize("citation", [None, 3, [], "READ_999", {"read_id": []}, {"artifact": []}])
def test_malformed_evidence_is_actionable_error_not_attribute_error(tmp_path, citation):
    art = _artifacts(tmp_path)
    value = _finish(art.case_index[0]["case_id"], art.case_index[0]["evaluation_artifacts"][-1])
    value["findings"][0]["evidence"] = [citation]
    with pytest.raises(ValueError):
        ArtifactFailureAnalyst._validate_report(value, art)


def test_short_handles_select_exact_sections_and_validate_citations(tmp_path):
    art = _artifacts(tmp_path)
    selected = art.shortlist(1, Counter())
    assert selected[0]["outcome"] != "correct"
    read = art.read_request({"case": "C1", "section": "query"}, limit=1000)
    assert read["pointer"] == "/query_publication"
    assert "full stored abstract" in read["text"]
    value = _finish("C1", read["artifact"])
    value["findings"][0]["evidence"] = [read["read_id"]]
    report = ArtifactFailureAnalyst._validate_report(value, art)
    assert report["findings"][0]["case_ids"] == [selected[0]["case_id"]]
    for request in ({"case": "../validation"}, {"case": "C1", "section": "../secret"}, "C1", {"case": [], "section": "query"}):
        with pytest.raises(ValueError):
            art.read_request(request, limit=1000)


def test_shortlist_rotates_varied_failures_and_both_success_classes(tmp_path):
    parent, context = _fixture(tmp_path)
    records = []
    for i in range(18):
        q = f"case-{i}"
        decision = "match_existing" if i % 2 else "create_new"
        context["queries"][q] = {"query_id": q, "expected_decision": decision}
        records.append({"candidate_sha256": parent, "split": "train", "query_id": q, "score": 1 if i >= 12 else -1,
                        "reflection_feedback": {"outcome": "correct" if i >= 12 else "wrong", "failure_cause": f"cause-{i%4}", "failure_subtype": f"subtype-{i%4}"}})
    write_jsonl(tmp_path / "metric_evaluations.jsonl", records)
    art = TrainingArtifacts(tmp_path, parent, context, {r["query_id"] for r in records}, {})
    first = art.shortlist(1, Counter())
    assert len(first) == 6
    assert len({r["failure_cause"] for r in first if r["outcome"] != "correct"}) == 4
    assert {r["expected_decision"] for r in first if r["outcome"] == "correct"} == {"match_existing", "create_new"}
    second = art.shortlist(2, Counter(r["case_id"] for r in first))
    assert not {r["case_id"] for r in first} & {r["case_id"] for r in second}


@pytest.mark.parametrize("field,value", [("preserve", []), ("preserve", [None]), ("prompt", ["not a string"]), ("failure_pattern", None)])
def test_writer_normalization_does_not_accept_missing_or_wrong_content(field, value):
    payload = {key: "valid text" for key in ("failure_pattern", "proposed_change", "expected_effect", "regression_risk", "preserve", "prompt")}
    payload[field] = value
    with pytest.raises(ValueError, match=field):
        parse_reflection_response(json.dumps(payload))


def test_call_and_read_limits_and_visible_analysis_failure(tmp_path):
    parent, context = _fixture(tmp_path)
    calls = []
    def never_finishes(prompt):
        calls.append(prompt)
        return json.dumps({"action": "read", "requests": [{"artifact": "training_corpus/publications", "offset": (len(calls)-1)*80, "limit": 99999}]})
    analyst = ArtifactFailureAnalyst(never_finishes, tmp_path, context, {"q1", "q2"}, {}, max_calls=3, max_read_chars=100, page_chars=80)
    report = analyst.analyze({"current_candidate": "parent"}, parent, 1, "manager", {})
    assert report["status"] == "unavailable"
    assert report["analysis"] is None
    assert len(calls) == 3
    assert report["read_chars"] == 100
    transcript = read_json(tmp_path / "failure_analysis/001/transcript.json")
    assert "Expected finish" in transcript["calls"][-1]["error"]


def test_llm_outage_does_not_fabricate_report(tmp_path):
    parent, context = _fixture(tmp_path)
    def failed_lm(prompt):
        raise RuntimeError("service unavailable")
    analyst = ArtifactFailureAnalyst(failed_lm, tmp_path, context, {"q1", "q2"}, {}, max_calls=2)
    report = analyst.analyze({"current_candidate": "parent"}, parent, 1, "manager", {})
    assert report["status"] == "unavailable"
    assert report["analysis"] is None
    assert read_json(tmp_path / "failure_analysis/001/transcript.json")["calls"][0]["error"] == "RuntimeError: service unavailable"


V7 = read_json(Path(__file__).parent / "fixtures/matcher/optimizer_response_regressions_v7.json")


@pytest.mark.parametrize("item", V7["schema_responses"], ids=lambda item: str(item["proposal"]))
def test_v7_schema_failures_recover_without_inventing_actionability(item):
    artifacts = SimpleNamespace(reads=item["reads"], case_artifacts={
        r["artifact"]: r["artifact"].split("/")[0] for r in item["reads"]
    })
    report = ArtifactFailureAnalyst._validate_report(item["response"], artifacts)
    assert report["response_normalizations"]
    for original, cleaned in zip(item["response"]["findings"], report["findings"]):
        if original.get("prompt_actionable") is None:
            assert cleaned["prompt_actionable"] is False
    if item["response"].get("preserve") is None:
        assert report["preserve"] == []  # Missing preservation evidence remains missing.


def _visibility_artifacts(tmp_path):
    parent, context = _fixture(tmp_path)
    context["studies"]["study-1"] = V7["visibility"]["reference"]["study"]
    for pub in V7["visibility"]["reference"]["publications"]:
        context["publications"][pub["publication_id"]] = pub
    trace = read_json(tmp_path / "evaluation_traces/q1.json")
    trace["result"]["provenance"] = {"events": V7["visibility"]["inspections"]}
    write_json(tmp_path / "evaluation_traces/q1.json", trace)
    art = TrainingArtifacts(tmp_path, parent, context, {"q1", "q2"}, {})
    art.require_visibility_claims = True
    case = art.shortlist(1, Counter())[0]["case_id"]
    return art, case


def test_saved_v7_reference_cannot_be_claimed_as_visible_inspection(tmp_path):
    art, case = _visibility_artifacts(tmp_path)
    reference = art.read_request({"case": "C1", "section": "reference"}, limit=20000)
    visible = art.read_request({"case": "C1", "section": "visible_evidence"}, limit=20000)
    assert reference["evidence_scope"] == "reference_only"
    assert visible["evidence_scope"] == "manager_visible"
    ledger = json.loads(visible["text"])["inspected_study_publications"]
    sid = "study:5ee57d6beb0e9543b08878b3"
    assert ledger[sid] == ["bibliographic_report:2476"]
    assert "bibliographic_report:2478" in reference["text"]
    finding = deepcopy(V7["visibility"]["finding"])
    finding.update(case_ids=[case], evidence=[visible["read_id"], reference["read_id"]], evidence_basis="mixed",
                   visibility_claims=[{"case_id": "C1", "study_id": sid, "publication_ids": ["bibliographic_report:2476", "bibliographic_report:2478"]}])
    report = {"findings": [finding], "preserve": [], "uncertainties": []}
    with pytest.raises(ValueError, match="NOT shown"):
        ArtifactFailureAnalyst._validate_report(report, art)
    finding["visibility_claims"][0]["publication_ids"] = ["bibliographic_report:2476"]
    validated = ArtifactFailureAnalyst._validate_report(report, art)
    assert validated["findings"][0]["visibility_claims"][0]["publication_ids"] == ["bibliographic_report:2476"]


def test_visible_packet_keeps_execution_decision_and_searches_after_inspections(tmp_path):
    art, case = _visibility_artifacts(tmp_path)
    trace_path = tmp_path / "evaluation_traces/q1.json"
    trace = read_json(trace_path)
    trace["result"].pop("complete_abstract", None)  # Pagination filler from the generic fixture, not an execution field.
    trace["result"]["decision"] = {"decision": "create_new"}
    trace["result"]["provenance"]["events"].insert(0, {
        "event_type": "tool_execution", "details": {"tool": "search_lexical_candidates", "arguments": {"page": 2, "top_k": 10, "rationale": "long explanation"}}})
    write_json(trace_path, trace)
    packet = json.loads(art.read_request({"case": "C1", "section": "visible_evidence"}, limit=20000)["text"])
    assert packet["decision"] == {"decision": "create_new"}
    assert packet["search_actions"] == [{"tool": "search_lexical_candidates", "arguments": {"page": 2, "top_k": 10}}]
    execution = art.read_request({"case": "C1", "section": "full_trace"}, limit=1000)
    assert execution["pointer"] == "/trace/result"
    assert '"decision"' in execution["text"]
    raw = art.read_request({"case": "C1", "section": "raw_trace"}, limit=1000)
    assert raw["pointer"] == "/trace"


def test_reference_only_findings_are_not_actionable_and_unread_visible_evidence_rejected(tmp_path):
    art, case = _visibility_artifacts(tmp_path)
    ref = art.read_request({"case": "C1", "section": "reference"}, limit=20000)
    report = _finish(case, ref["artifact"])
    finding = report["findings"][0]
    finding.update(evidence=[ref["read_id"]], evidence_basis="reference_only")
    validated = ArtifactFailureAnalyst._validate_report(report, art)
    assert validated["findings"][0]["prompt_actionable"] is False
    finding["evidence_basis"] = "mixed"
    with pytest.raises(ValueError, match="manager-visible evidence citation"):
        ArtifactFailureAnalyst._validate_report(report, art)


def test_automatic_visible_evidence_includes_successful_controls_within_budget(tmp_path):
    parent, context = _fixture(tmp_path)
    messages_seen = []
    def finish(messages):
        messages_seen.extend(messages)
        return json.dumps({"action": "finish", "findings": [], "preserve": [], "uncertainties": []})
    report = ArtifactFailureAnalyst(finish, tmp_path, context, {"q1", "q2"}, {}, max_read_chars=30000).analyze(
        {"current_candidate": "parent"}, parent, 1, "manager", {})
    transcript = read_json(tmp_path / "failure_analysis/001/transcript.json")
    assert report["status"] == "complete"
    assert len(report["case_coverage"]["complete_automatic_visible_evidence_cases"]) == 2
    assert report["case_coverage"]["requested_cases"] == []
    assert report["read_chars"] <= 10000
    assert len(transcript["initial_evidence"]) == 2
    assert all(r["evidence_scope"] == "manager_visible" for r in transcript["initial_evidence"])
    assert "Reference grouping does not prove" in messages_seen[0]["content"]


def test_v7_cosmetic_winner_rejected_but_meaningful_small_edits_pass():
    from study_matcher.optimization_strategy import proposal_quality
    result = proposal_quality(V7["cosmetic_parent"], V7["cosmetic_child"])
    assert result["reasons"] == ["copula_tense_only"]
    base = "Match only when evidence is sufficient. Search depth 10."
    for changed in [base.replace("is sufficient", "is not sufficient"), base.replace("10", "20"), base.replace("sufficient", "inconclusive")]:
        assert proposal_quality(base, changed)["passed"]
    assert proposal_quality(base, base.replace(" ", "\n"))["reasons"] == ["identical_or_whitespace_only"]
    assert proposal_quality(base, base + " Trial S1 or BP1.", "Trial S1 and BP1 in training case")["copied_identifiers"] == ["BP1", "S1"]
    assert proposal_quality(base, base + " Return create_existing.")["reasons"] == ["invalid_decision_name"]


def test_quality_rejected_proposal_keeps_parent_and_records_original(tmp_path):
    response = {key: "hypothesis" for key in ("failure_pattern", "proposed_change", "expected_effect", "regression_risk", "preserve")}
    response["prompt"] = V7["cosmetic_child"]
    writer = RecordedReflection(lambda _: json.dumps(response), {}, tmp_path)
    parent = {"current_candidate": V7["cosmetic_parent"]}
    result, _ = writer.reflect(parent, {"current_candidate": []}, ["current_candidate"])
    assert result.new_texts == parent
    artifact = read_json(tmp_path / "proposals/001.json")
    assert artifact["status"] == "rejected_prompt_quality"
    assert artifact["proposed_prompt"] == V7["cosmetic_child"]
    assert artifact["format_error"] is None


def test_main_analyst_direct_transport_preserves_chat_messages(tmp_path):
    from study_matcher.config import load_config
    from study_matcher.comparison_analyst_model import CompatibleAnalystLM
    parent, context = _fixture(tmp_path)
    received = []
    def create(**kwargs):
        received.append(kwargs)
        assert kwargs['messages'][0]['role'] == 'system'
        assert kwargs['messages'][1]['role'] == 'user'
        assert all(isinstance(m['content'], str) for m in kwargs['messages'])
        return SimpleNamespace(usage=SimpleNamespace(model_dump=lambda: {
            'prompt_tokens': 100, 'completion_tokens': 30,
            'completion_tokens_details': {'reasoning_tokens': 20}}),
            choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content=json.dumps({
                'action':'finish','findings':[], 'preserve':[], 'uncertainties':['No change justified.']})))])
    lm = CompatibleAnalystLM(load_config('matcher.alessandro-hard-gepa.toml'),
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    report = ArtifactFailureAnalyst(lm, tmp_path, context, {'q1','q2'}, {}, max_calls=10).analyze(
        {'current_candidate':'parent'}, parent, 1, 'manager', {})
    assert report['status'] == 'complete' and len(received) == 1
    assert report['model_usage']['total_reasoning_tokens'] == 20
    assert report['model_usage']['total_tokens_out'] == 30
    assert report['per_call_model_usage'][0]['usage']['prompt_tokens'] == 100


def test_main_analyst_stops_after_nonretryable_api_error(tmp_path):
    import httpx
    from openai import BadRequestError
    from study_matcher.config import load_config
    from study_matcher.comparison_analyst_model import CompatibleAnalystLM
    parent, context = _fixture(tmp_path)
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        raise BadRequestError('invalid request', response=httpx.Response(400,
            request=httpx.Request('POST','https://example.invalid/chat/completions')), body=None)
    lm = CompatibleAnalystLM(load_config('matcher.alessandro-hard-gepa.toml'),
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    report = ArtifactFailureAnalyst(lm, tmp_path, context, {'q1','q2'}, {}, max_calls=10).analyze(
        {'current_candidate':'parent'}, parent, 1, 'manager', {})
    assert report['status'] == 'unavailable' and report['llm_calls'] == len(calls) == 1
    assert report['per_call_model_usage'][0]['usage'] is None
    assert report['per_call_model_usage'][0]['http_status'] == 400
