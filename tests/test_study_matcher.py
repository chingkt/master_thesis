from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from qdrant_client import QdrantClient

from study_matcher.agent import create_chat_model, run_query
from study_matcher.config import load_config
from study_matcher.dataset import (
    build_publication_profile,
    latest_pubmed_publication,
    prepare_mvp_dataset,
    proportional_stratified_sample,
)
from study_matcher.cost import estimate_cost
from study_matcher.io import read_json, read_jsonl, write_json, write_jsonl
from study_matcher.metrics import evaluate_predictions
from study_matcher.cli import evaluate_run
from study_matcher.runner import inspect_query_trace, run_sample
from study_matcher.vector_store import StudyVectorStore, build_index, estimate_embedding_tokens
from study_matcher.visualize import (
    build_case_inspection,
    render_metrics_dashboard,
    select_case_queries,
)
from study_matcher.who import parse_who_html, who_embedding_text


class FakeEmbeddings:
    def __init__(self, dimensions: int = 3) -> None:
        self.dimensions = dimensions

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [digest[index] / 255 for index in range(self.dimensions)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class ScriptedToolModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


class StubVectorStore:
    def publication_payloads(self, publication_ids):
        return {
            str(publication_id): {
                "publication_id": str(publication_id),
                "study_id": "study:singleton",
            }
            for publication_id in publication_ids
        }

    def search(self, query_publication, *, top_k):
        return [
            {
                "rank": 1,
                "study_id": "study:candidate",
                "score": 0.94,
                "publication_hits": [
                    {
                        "publication_id": "pmid:companion",
                        "publication_type": "pubmed_article",
                        "score": 0.94,
                    }
                ],
            }
        ]


def _config(tmp_path: Path, *, multi: int = 2, singleton: int = 1):
    config_path = tmp_path / "matcher.toml"
    config_path.write_text(
        f"""
[paths]
final_dir = "final"
work_dir = "work"

[sample]
name = "mvp"
seed = "test-seed"
multi_studies = {multi}
singleton_studies = {singleton}

[embedding]
provider = "fake"
model = "fake-model"
dimensions = 3

[qdrant]
url = "http://localhost:6333"
collection_prefix = "test_matcher"

[agent]
provider = "fake"
model = "fake-model"
max_steps = 12
default_top_k = 10

[cost]
currency = "USD"
pricing_as_of = "2026-01-01"
llm_provider = "fake"
llm_model = "fake-model"
llm_input_usd_per_million = 1.0
llm_cached_input_usd_per_million = 0.1
llm_output_usd_per_million = 2.0
embedding_provider = "fake"
embedding_model = "fake-model"
embedding_input_usd_per_million = 0.02
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return load_config(config_path)


def test_latest_publication_prefers_year_then_pmid() -> None:
    rows = [
        {"publication_id": "pmid:10", "publication_type": "pubmed_article", "pmid": "10", "year": 2020},
        {"publication_id": "pmid:12", "publication_type": "pubmed_article", "pmid": "12", "year": 2020},
        {"publication_id": "pmid:99", "publication_type": "pubmed_article", "pmid": "99", "year": 2019},
        {"publication_id": "who:x", "publication_type": "who_trial_registration"},
    ]
    assert latest_pubmed_publication(rows)["publication_id"] == "pmid:12"


def test_stratified_sample_is_deterministic() -> None:
    rows = [
        {
            "study_id": f"study:{index}",
            "category_ids": ["cancer" if index % 2 else "infections"],
            "query_year": 2000 + index,
            "has_who": index % 3 == 0,
        }
        for index in range(30)
    ]
    first = proportional_stratified_sample(rows, 10, "fixed")
    second = proportional_stratified_sample(list(reversed(rows)), 10, "fixed")
    assert [row["study_id"] for row in first] == [row["study_id"] for row in second]
    assert len(first) == 10


def test_who_parser_extracts_matcher_fields(tmp_path: Path) -> None:
    html = tmp_path / "who.html"
    html.write_text(
        """<html><body>
        <div>Public title:</div><div>A trial of treatment A</div>
        <div>Scientific title:</div><div>Randomised treatment A versus placebo</div>
        <div>Target sample size:</div><div>120</div>
        <div>Study type:</div><div>Interventional</div>
        <div>Study design:</div><div>Parallel; Randomised</div>
        <div>Countries of recruitment</div><div>Germany</div>
        <div>Contacts</div>
        <div>Health Condition(s) or Problem(s) studied</div><div>Depression</div>
        <div>Intervention(s)</div><div>Treatment A</div>
        <div>Primary Outcome(s)</div><div>Symptom score</div>
        <div>Secondary ID(s)</div><div>None</div>
        </body></html>""",
        encoding="utf-8",
    )
    fields = parse_who_html(html)
    assert fields["public_title"] == "A trial of treatment A"
    assert fields["conditions"] == "Depression"
    assert fields["interventions"] == "Treatment A"
    assert fields["target_sample_size"] == "120"
    text = who_embedding_text(fields)
    assert "Conditions: Depression" in text
    assert "Study design: Parallel; Randomised" in text


def test_pubmed_profile_builds_openai_embedding_text(tmp_path: Path) -> None:
    config = _config(tmp_path)
    profile = build_publication_profile(
        config,
        {
            "publication_id": "pmid:1",
            "publication_type": "pubmed_article",
            "pmid": "1",
            "title": "  Trial   title ",
            "abstract": " Trial abstract. ",
            "authors": ["A Author"],
        },
    )
    assert profile["embedding_text"] == "Trial title\nTrial abstract."
    assert profile["embedding_eligible"] is True
    assert len(profile["embedding_text_sha256"]) == 64


def test_missing_llm_provider_and_model_are_rejected(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("MATCHER_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("MATCHER_LLM_MODEL", raising=False)
    config = _config(tmp_path)
    config = replace(config, agent=replace(config.agent, provider="", model=""))
    with pytest.raises(ValueError, match="MATCHER_LLM_PROVIDER"):
        create_chat_model(config)


def test_prepare_dataset_selects_requested_multi_and_singletons(tmp_path: Path) -> None:
    config = _config(tmp_path)
    final_dir = config.paths.final_dir
    publications = []
    studies = []
    for index in range(4):
        ids = [f"pmid:{index}1", f"pmid:{index}2"]
        studies.append({"study_id": f"study:m{index}", "publication_ids": ids, "category_ids": ["cancer"]})
        publications.extend(
            {
                "publication_id": value,
                "publication_type": "pubmed_article",
                "pmid": value.split(":")[1],
                "title": value,
                "abstract": "abstract",
                "year": 2000 + offset,
            }
            for offset, value in enumerate(ids)
        )
    for index in range(3):
        publication_id = f"pmid:9{index}"
        studies.append({"study_id": f"study:s{index}", "publication_ids": [publication_id], "category_ids": ["infections"]})
        publications.append(
            {
                "publication_id": publication_id,
                "publication_type": "pubmed_article",
                "pmid": publication_id.split(":")[1],
                "title": publication_id,
                "abstract": "abstract",
                "year": 2010,
            }
        )
    write_jsonl(final_dir / "publications.jsonl", publications)
    write_jsonl(final_dir / "selected_evaluation_dataset.jsonl", studies)
    summary = prepare_mvp_dataset(config)
    assert summary["study_count"] == 3
    assert summary["multi_publication_study_count"] == 2
    assert summary["singleton_study_count"] == 1
    queries = list(read_jsonl(config.sample_dir / "benchmark_queries.jsonl"))
    assert sum(row["expected_decision"] == "match_existing" for row in queries) == 2
    assert sum(row["expected_decision"] == "create_new" for row in queries) == 1
    assert read_json(config.sample_dir / "manifest.json")["selected_study_ids"] == sorted(
        row["source_study_id"] for row in queries
    )


def test_qdrant_stores_vectors_groups_studies_and_excludes_query(tmp_path: Path) -> None:
    config = _config(tmp_path)
    write_jsonl(
        config.sample_dir / "publication_profiles.jsonl",
        [
            {"publication_id": "pmid:q", "publication_type": "pubmed_article", "year": 2020, "embedding_text": "same", "embedding_text_sha256": "q", "embedding_eligible": True},
            {"publication_id": "pmid:other", "publication_type": "pubmed_article", "year": 2019, "embedding_text": "same", "embedding_text_sha256": "o", "embedding_eligible": True},
            {"publication_id": "pmid:different", "publication_type": "pubmed_article", "year": 2018, "embedding_text": "different", "embedding_text_sha256": "d", "embedding_eligible": True},
        ],
    )
    write_jsonl(
        config.sample_dir / "study_profiles.jsonl",
        [
            {"study_id": "study:a", "publication_ids": ["pmid:q", "pmid:other"]},
            {"study_id": "study:b", "publication_ids": ["pmid:different"]},
        ],
    )
    client = QdrantClient(":memory:")
    summary = build_index(config, embedding_client=FakeEmbeddings(), qdrant_client=client)
    assert summary["qdrant_points_count"] == 3
    store = StudyVectorStore(config, qdrant_client=client, embedding_client=FakeEmbeddings())
    results = store.search(
        {"publication_id": "pmid:q", "embedding_text": "same"}, top_k=2
    )
    returned_publications = {
        hit["publication_id"] for row in results for hit in row["publication_hits"]
    }
    assert "pmid:q" not in returned_publications
    assert results[0]["study_id"] == "study:a"
    assert results[0]["publication_hits"][0]["publication_id"] == "pmid:other"


def test_embedding_token_estimate_is_deterministic() -> None:
    first = estimate_embedding_tokens(["Trial title", "Trial abstract"], "text-embedding-3-small")
    second = estimate_embedding_tokens(["Trial title", "Trial abstract"], "text-embedding-3-small")
    assert first == second
    assert first > 0


def test_cost_estimate_separates_cached_tokens(tmp_path: Path) -> None:
    config = _config(tmp_path)
    report = estimate_cost(
        config,
        token_usage={
            "input_tokens": 1_000,
            "cached_input_tokens": 200,
            "output_tokens": 500,
            "reasoning_output_tokens": 100,
        },
        embedding_input_tokens=2_000,
    )
    assert report["llm"]["uncached_input_tokens"] == 800
    assert report["llm"]["estimated_cost_usd"] == pytest.approx(0.00182)
    assert report["embedding"]["estimated_cost_usd"] == pytest.approx(0.00004)
    assert report["estimated_total_cost_usd"] == pytest.approx(0.00186)


def test_evaluation_always_writes_cost_estimate(tmp_path: Path) -> None:
    config = _config(tmp_path)
    write_jsonl(
        config.sample_dir / "benchmark_queries.jsonl",
        [
            {
                "query_id": "q1",
                "expected_decision": "create_new",
                "expected_study_id": None,
            }
        ],
    )
    write_json(
        config.sample_dir / "index_manifest.json",
        {"estimated_embedding_input_tokens": 2_000},
    )
    run_dir = config.runs_dir / "priced"
    write_jsonl(
        run_dir / "predictions.jsonl",
        [
            {
                "query_id": "q1",
                "status": "completed",
                "decision": {"decision": "create_new", "matched_study_id": None},
                "tool_usage": {},
                "token_usage": {"input_tokens": 1_000, "output_tokens": 500},
                "latency_seconds": 1.25,
            }
        ],
    )
    report = evaluate_run(config, "priced")
    assert report["estimated_cost"]["estimated_total_cost_usd"] > 0
    assert report["latency"]["mean_seconds"] == 1.25
    assert (run_dir / "cost_estimate.json").is_file()


def test_matcher_visualization_selects_three_outcome_types() -> None:
    queries = [
        {"query_id": "q1", "expected_decision": "match_existing", "expected_study_id": "s1", "has_who_evidence": True},
        {"query_id": "q2", "expected_decision": "match_existing", "expected_study_id": "s2", "has_who_evidence": False},
        {"query_id": "q3", "expected_decision": "create_new", "expected_study_id": None, "has_who_evidence": False},
    ]
    predictions = [
        {"query_id": "q1", "status": "completed", "decision": {"decision": "match_existing", "matched_study_id": "s1"}, "tool_usage": {"comparison_agent_calls": 1}},
        {"query_id": "q2", "status": "completed", "decision": {"decision": "create_new", "matched_study_id": None}, "tool_usage": {}},
        {"query_id": "q3", "status": "completed", "decision": {"decision": "create_new", "matched_study_id": None}, "tool_usage": {}},
    ]
    selected = select_case_queries(queries, predictions)
    assert [row[0] for row in selected] == [
        "correct_existing_match",
        "existing_study_miss",
        "correct_new_study",
    ]
    single = select_case_queries(queries[:1], predictions[:1])
    assert [row[0] for row in single] == ["correct_existing_match"]


def test_case_inspection_projects_observable_events() -> None:
    query = {
        "query_id": "query:pmid:query",
        "query_publication_id": "pmid:query",
        "expected_decision": "match_existing",
        "expected_study_id": "study:target",
        "source_study_id": "study:target",
    }
    decision = {
        "decision": "match_existing",
        "matched_study_id": "study:target",
        "evidence_publication_ids": ["pmid:companion"],
        "reason_codes": ["semantic_similarity"],
    }
    prediction = {
        "query_id": query["query_id"],
        "status": "completed",
        "decision": decision,
        "latency_seconds": 2.5,
        "tool_usage": {"search_calls": 1, "candidate_detail_calls": 1},
        "token_usage": {"total_tokens": 123},
    }
    trace = {
        "provenance": {
            "trace_schema_version": "2.0",
            "scope_note": "Observable events only.",
            "events": [
                {
                    "sequence": 1,
                    "actor": "manager",
                    "event_type": "input_received",
                    "details": {
                        "publication": {
                            "publication_id": "pmid:query",
                            "publication_type": "pubmed_article",
                            "title": "Query trial report",
                            "abstract": "A " * 400,
                            "year": 2024,
                        }
                    },
                },
                {
                    "sequence": 2,
                    "actor": "manager",
                    "event_type": "tool_execution",
                    "details": {
                        "tool": "search_similar_studies",
                        "arguments": {"top_k": 10},
                        "result": [
                            {
                                "rank": 1,
                                "study_id": "study:target",
                                "score": 0.88,
                                "publication_hits": [
                                    {
                                        "publication_id": "pmid:companion",
                                        "publication_type": "pubmed_article",
                                        "score": 0.88,
                                    }
                                ],
                            }
                        ],
                    },
                },
                {
                    "sequence": 3,
                    "actor": "comparison_subagent",
                    "event_type": "tool_execution",
                    "details": {
                        "tool": "compare_candidate_studies",
                        "arguments": {"study_ids": ["study:target"]},
                        "result": {
                            "best_study_id": "study:target",
                            "compatible_study_ids": ["study:target"],
                            "contradictory_study_ids": [],
                            "evidence": ["The populations and interventions agree."],
                            "confidence": 0.91,
                        },
                        "observable_model_steps": [
                            {
                                "message_type": "model_response",
                                "provider": "fake",
                                "model": "fake-model",
                                "tool_calls": [],
                                "usage": {"total_tokens": 10},
                            }
                        ],
                    },
                },
                {
                    "sequence": 4,
                    "actor": "manager",
                    "event_type": "final_decision",
                    "details": {"decision": decision},
                },
            ],
        }
    }
    publications = {
        "pmid:query": {
            "publication_id": "pmid:query",
            "publication_type": "pubmed_article",
            "title": "Query trial report",
            "abstract": "A " * 400,
            "year": 2024,
        },
        "pmid:companion": {
            "publication_id": "pmid:companion",
            "publication_type": "pubmed_article",
            "title": "Companion report",
            "year": 2022,
        },
    }
    studies = {
        "study:target": {
            "study_id": "study:target",
            "category_ids": ["cancer_neoplasms"],
            "publication_count": 2,
            "publication_ids": ["pmid:query", "pmid:companion"],
        }
    }

    result = build_case_inspection(
        run_id="test-run",
        case_number=1,
        case_type="correct_existing_match",
        query=query,
        prediction=prediction,
        trace=trace,
        publication_by_id=publications,
        study_by_id=studies,
    )

    assert result["case_number"] == 1
    assert result["outcome"]["correct"] is True
    assert [step["action"] for step in result["steps"]] == [
        "receive_query_publication",
        "search_similar_studies",
        "compare_candidate_studies",
        "return_structured_decision",
    ]
    assert result["steps"][1]["candidate_studies"][0]["publication_hits"][0][
        "publication"
    ]["title"] == "Companion report"
    assert result["steps"][2]["comparison_result"]["evidence"]
    assert result["steps"][0]["reasoning"]["status"] == "recorded_workflow_rationale"
    assert result["steps"][1]["reasoning"]["status"] == "audit_interpretation"
    assert result["steps"][2]["reasoning"]["status"] == "recorded_structured_evidence"
    assert result["steps"][3]["reasoning"]["reason_codes"] == [
        "semantic_similarity"
    ]
    assert result["provenance"]["hidden_chain_of_thought_recorded"] is False
    assert len(result["query_publication"]["abstract_excerpt"]) == 600


def test_metrics_dashboard_is_deterministic_svg(tmp_path: Path) -> None:
    metrics = {
        "matching_metrics": {
            "exact_outcome_accuracy": 0.94,
            "existing_study_accuracy": 0.925,
            "new_study_accuracy": 1.0,
            "failed_prediction_count": 0,
            "true_positive": 74,
            "false_negative": 6,
            "false_positive": 0,
            "true_negative": 20,
        },
        "retrieval_metrics": {
            "candidate_recall": {"1": 0.925, "5": 0.975, "10": 0.975},
            "mean_reciprocal_rank": 0.95,
        },
        "tool_usage": {
            "search_calls": 100,
            "candidate_detail_calls": 374,
            "comparison_agent_calls": 81,
            "terminated_without_search": 0,
            "reached_step_limit": 0,
        },
        "token_usage": {
            "input_tokens": 1000,
            "cached_input_tokens": 200,
            "output_tokens": 100,
        },
        "latency": {"mean_seconds": 2.0, "p95_seconds": 3.0},
        "estimated_cost": {"estimated_total_cost_usd": 0.25},
    }
    manifest = {"run_id": "run", "llm_provider": "fake", "llm_model": "fake-model"}
    sample = {
        "study_count": 100,
        "existing_study_query_count": 80,
        "new_study_query_count": 20,
        "publication_count": 300,
    }
    first = tmp_path / "first.svg"
    second = tmp_path / "second.svg"
    render_metrics_dashboard(metrics, manifest, sample, first)
    render_metrics_dashboard(metrics, manifest, sample, second)
    assert first.read_bytes() == second.read_bytes()
    assert first.read_text(encoding="utf-8").startswith("<svg")
    assert "Candidate Retrieval" in first.read_text(encoding="utf-8")


def _agent_inputs():
    query = {
        "publication_id": "pmid:query",
        "publication_type": "pubmed_article",
        "title": "A trial",
        "abstract": "Treatment versus placebo",
        "embedding_text": "A trial\nTreatment versus placebo",
    }
    companion = {
        "publication_id": "pmid:companion",
        "publication_type": "pubmed_article",
        "title": "Earlier report",
        "abstract": "Treatment versus placebo",
    }
    studies = {"study:candidate": {"study_id": "study:candidate", "publication_ids": ["pmid:companion"]}}
    publications = {"pmid:query": query, "pmid:companion": companion}
    return query, studies, publications


def test_manager_can_terminate_immediately(tmp_path: Path) -> None:
    config = _config(tmp_path)
    query, studies, publications = _agent_inputs()
    model = ScriptedToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "MatchDecision",
                        "args": {
                            "decision": "create_new",
                            "matched_study_id": None,
                            "new_study_suggestion": {"suggested_label": "Trial", "seed_publication_id": "pmid:query"},
                            "evidence_publication_ids": ["pmid:query"],
                            "reason_codes": ["insufficient_evidence"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )
    result = run_query(config, query, studies, publications, StubVectorStore(), model=model)
    assert result["status"] == "completed"
    assert result["decision"]["decision"] == "create_new"
    assert result["tool_usage"]["terminated_without_search"] is True


def test_manager_can_search_then_match(tmp_path: Path) -> None:
    config = _config(tmp_path)
    query, studies, publications = _agent_inputs()
    model = ScriptedToolModel(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "search_similar_studies", "args": {"top_k": 5, "rationale": "Find semantically related reports before deciding."}, "id": "search", "type": "tool_call"}]),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "MatchDecision",
                        "args": {
                            "decision": "match_existing",
                            "matched_study_id": "study:candidate",
                            "new_study_suggestion": None,
                            "evidence_publication_ids": ["pmid:companion"],
                            "reason_codes": ["semantic_similarity"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            ),
        ]
    )
    result = run_query(config, query, studies, publications, StubVectorStore(), model=model)
    assert result["status"] == "completed"
    assert result["decision"]["matched_study_id"] == "study:candidate"
    assert "confidence" not in result["decision"]
    assert result["tool_usage"]["search_calls"] == 1
    assert [
        event["event_type"] for event in result["provenance"]["events"]
    ] == ["input_received", "tool_execution", "final_decision"]
    search_event = result["provenance"]["events"][1]
    assert search_event["details"]["tool"] == "search_similar_studies"
    assert search_event["details"]["arguments"]["top_k"] == 5
    assert search_event["details"]["arguments"]["rationale"] == (
        "Find semantically related reports before deciding."
    )


def test_manager_can_delegate_candidate_comparison(tmp_path: Path) -> None:
    config = _config(tmp_path)
    query, studies, publications = _agent_inputs()
    model = ScriptedToolModel(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "search_similar_studies", "args": {"top_k": 5}, "id": "search", "type": "tool_call"}]),
            AIMessage(content="", tool_calls=[{"name": "compare_candidate_studies", "args": {"study_ids": ["study:candidate"]}, "id": "compare", "type": "tool_call"}]),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "CandidateComparison",
                        "args": {
                            "best_study_id": "study:candidate",
                            "compatible_study_ids": ["study:candidate"],
                            "contradictory_study_ids": [],
                            "evidence": ["The interventions agree."],
                            "confidence": 0.85,
                        },
                        "id": "comparison-result",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "MatchDecision",
                        "args": {
                            "decision": "match_existing",
                            "matched_study_id": "study:candidate",
                            "new_study_suggestion": None,
                            "evidence_publication_ids": ["pmid:companion"],
                            "reason_codes": ["clinical_comparison"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            ),
        ]
    )
    result = run_query(config, query, studies, publications, StubVectorStore(), model=model)
    assert result["status"] == "completed"
    assert result["tool_usage"]["comparison_agent_calls"] == 1
    assert result["decision"]["matched_study_id"] == "study:candidate"
    comparison_event = next(
        event
        for event in result["provenance"]["events"]
        if event["actor"] == "comparison_subagent"
    )
    assert comparison_event["details"]["result"]["best_study_id"] == "study:candidate"
    assert comparison_event["details"]["result"]["evidence"] == [
        "The interventions agree."
    ]


def test_manager_rejects_undiscovered_study(tmp_path: Path) -> None:
    config = _config(tmp_path)
    query, studies, publications = _agent_inputs()
    model = ScriptedToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "MatchDecision",
                        "args": {
                            "decision": "match_existing",
                            "matched_study_id": "study:candidate",
                            "new_study_suggestion": None,
                            "evidence_publication_ids": [],
                            "reason_codes": ["guess"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )
    result = run_query(config, query, studies, publications, StubVectorStore(), model=model)
    assert result["status"] == "run_failed"
    assert "not discovered" in result["error"]


def test_agent_step_limit_records_failure(tmp_path: Path) -> None:
    config = replace(_config(tmp_path), agent=replace(_config(tmp_path).agent, max_steps=2))
    query, studies, publications = _agent_inputs()
    looping = AIMessage(content="", tool_calls=[{"name": "search_similar_studies", "args": {"top_k": 5}, "id": "search", "type": "tool_call"}])
    model = ScriptedToolModel(responses=[looping, looping, looping])
    result = run_query(config, query, studies, publications, StubVectorStore(), model=model)
    assert result["status"] == "run_failed"
    assert "GraphRecursionError" in result["error"]


def test_metrics_count_wrong_study_as_false_positive_and_negative() -> None:
    queries = [
        {"query_id": "q1", "expected_decision": "match_existing", "expected_study_id": "s1"},
        {"query_id": "q2", "expected_decision": "create_new", "expected_study_id": None},
    ]
    predictions = [
        {"query_id": "q1", "status": "completed", "decision": {"decision": "match_existing", "matched_study_id": "wrong"}},
        {"query_id": "q2", "status": "completed", "decision": {"decision": "create_new", "matched_study_id": None}},
    ]
    metrics = evaluate_predictions(queries, predictions)
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["true_negative"] == 1


def test_mocked_end_to_end_runner_writes_prediction_and_trace(tmp_path: Path) -> None:
    config = _config(tmp_path)
    query = {
        "publication_id": "pmid:only",
        "publication_type": "pubmed_article",
        "title": "Only report",
        "abstract": "No related candidate evidence",
        "embedding_text": "Only report\nNo related candidate evidence",
    }
    write_jsonl(config.sample_dir / "publication_profiles.jsonl", [query])
    write_jsonl(
        config.sample_dir / "study_profiles.jsonl",
        [{"study_id": "study:singleton", "publication_ids": ["pmid:only"]}],
    )
    write_jsonl(
        config.sample_dir / "benchmark_queries.jsonl",
        [
            {
                "query_id": "query:pmid:only",
                "query_publication_id": "pmid:only",
                "expected_decision": "create_new",
                "expected_study_id": None,
            },
            {
                "query_id": "query:pmid:not-selected",
                "query_publication_id": "pmid:only",
                "expected_decision": "create_new",
                "expected_study_id": None,
            },
        ],
    )
    model = ScriptedToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "MatchDecision",
                        "args": {
                            "decision": "create_new",
                            "matched_study_id": None,
                            "new_study_suggestion": {
                                "suggested_label": "Only report",
                                "seed_publication_id": "pmid:only",
                            },
                            "evidence_publication_ids": ["pmid:only"],
                            "reason_codes": ["no_candidate_evidence"],
                        },
                        "id": "decision",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    )
    manifest = run_sample(
        config,
        run_id="mocked",
        resume=False,
        vector_store=StubVectorStore(),
        model=model,
        query_ids={"query:pmid:only"},
    )
    run_dir = config.runs_dir / "mocked"
    prediction = next(read_jsonl(run_dir / "predictions.jsonl"))
    trace = next(read_jsonl(run_dir / "traces.jsonl"))
    assert manifest["prediction_count"] == 1
    assert manifest["query_count"] == 1
    assert manifest["query_ids"] == ["query:pmid:only"]
    assert prediction["decision"]["decision"] == "create_new"
    assert trace["tool_usage"]["terminated_without_search"] is True
    assert trace["provenance"]["trace_schema_version"] == "2.2"
    assert (run_dir / "failure_summary.json").is_file()
    assert read_json(run_dir / "failure_summary.json")["failure_count"] == 0
    assert (run_dir / "provenance_manifest.json").is_file()
    inspected = inspect_query_trace(
        config,
        run="mocked",
        query_id="query:pmid:only",
    )
    assert inspected["provenance_coverage"]["level"] == "full_observable_event_ledger"
    assert inspected["provenance_coverage"]["hidden_chain_of_thought_recorded"] is False


@pytest.mark.full
def test_local_full_snapshot_prepares_exact_100_studies() -> None:
    root = Path(__file__).resolve().parents[1]
    final_dir = root / ".cache/reproducible_pipeline/07_final"
    if not final_dir.is_dir():
        pytest.skip("Local Stage 07 thesis snapshot is unavailable")
    config = load_config(root / "matcher.toml")
    summary = prepare_mvp_dataset(config)
    assert summary["study_count"] == 100
    assert summary["multi_publication_study_count"] == 80
    assert summary["singleton_study_count"] == 20
    assert summary["publication_count"] >= 100
