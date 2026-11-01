from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
from qdrant_client import QdrantClient

from study_matcher.config import load_config
from study_matcher.failure_analysis import (
    classify_case,
    diagnose_run,
    reclassify_saved_audits,
)
from study_matcher.io import read_json, read_jsonl, write_json, write_jsonl
from study_matcher.vector_store import StudyVectorStore, build_index


class FakeEmbeddings:
    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [digest[index] / 255 for index in range(3)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        raise AssertionError("failure diagnosis must use the stored query vector")


def _config(tmp_path: Path):
    path = tmp_path / "matcher.toml"
    path.write_text(
        """
[paths]
final_dir = "final"
work_dir = "work"

[sample]
name = "mvp"
seed = "failure-test"
multi_studies = 1
singleton_studies = 1

[embedding]
provider = "fake"
model = "fake-model"
dimensions = 3

[qdrant]
url = "http://localhost:6333"
collection_prefix = "failure_test"

[agent]
provider = "fake"
model = "fake-model"
max_steps = 12
default_top_k = 10
max_top_k = 20

[failure_analysis]
audit_top_k = 100
manual_review_all_failures = true

[cost]
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return load_config(path)


def _trace(
    *,
    target: str = "study:target",
    target_rank: int | None = 1,
    inspect: bool = True,
    comparison: dict[str, Any] | None = None,
    predicted: str | None = None,
) -> dict[str, Any]:
    results = []
    if target_rank is not None:
        results.append(
            {
                "rank": target_rank,
                "study_id": target,
                "score": 0.8,
                "publication_hits": [
                    {
                        "publication_id": "pmid:companion",
                        "publication_type": "pubmed_article",
                        "score": 0.8,
                    }
                ],
            }
        )
    events: list[dict[str, Any]] = [
        {
            "sequence": 1,
            "actor": "manager",
            "event_type": "tool_execution",
            "details": {
                "tool": "search_similar_studies",
                "arguments": {"top_k": 10},
                "result": results,
            },
        }
    ]
    if inspect:
        events.append(
            {
                "sequence": 2,
                "actor": "manager",
                "event_type": "tool_execution",
                "details": {
                    "tool": "get_candidate_study",
                    "arguments": {"study_id": target},
                    "result": {
                        "study_id": target,
                        "publications": [{"publication_id": "pmid:companion"}],
                    },
                },
            }
        )
    if comparison is not None:
        events.append(
            {
                "sequence": 3,
                "actor": "comparison_subagent",
                "event_type": "tool_execution",
                "details": {
                    "tool": "compare_candidate_studies",
                    "arguments": {"study_ids": [target]},
                    "result": comparison,
                },
            }
        )
    return {
        "query_id": "q",
        "query_publication_id": "pmid:query",
        "provenance": {"events": events},
        "decision": {
            "decision": "match_existing" if predicted else "create_new",
            "matched_study_id": predicted,
        },
    }


def _records(*, target_rank: int | None = 1, data_issues: list[str] | None = None):
    index = {
        "indexed_companion_ids": ["pmid:companion"],
        "query_profile_issues": [],
        "data_issues": data_issues or [],
    }
    retrieval = {
        "target_rank": target_rank,
        "target_score": 0.8 if target_rank is not None else None,
        "query_publication_excluded": True,
    }
    return index, retrieval


def _existing_prediction(*, matched_study_id: str | None = None):
    return {
        "query_id": "q",
        "status": "completed",
        "error": None,
        "decision": {
            "decision": "match_existing" if matched_study_id else "create_new",
            "matched_study_id": matched_study_id,
            "evidence_publication_ids": ["pmid:query", "pmid:companion"],
            "reason_codes": [],
        },
    }


def _classify(
    trace: dict[str, Any],
    *,
    target_rank: int | None = 1,
    prediction: dict[str, Any] | None = None,
    data_issues: list[str] | None = None,
):
    query = {
        "query_id": "q",
        "query_publication_id": "pmid:query",
        "expected_decision": "match_existing",
        "expected_study_id": "study:target",
    }
    index, retrieval = _records(target_rank=target_rank, data_issues=data_issues)
    return classify_case(
        query,
        prediction or _existing_prediction(),
        trace,
        index,
        retrieval,
        agent_max_search_depth=50,
        manual_review_all_failures=True,
    )


def test_classifies_data_and_retrieval_boundaries() -> None:
    data = _classify(
        _trace(target_rank=None),
        target_rank=None,
        data_issues=["no_valid_companion_in_index"],
    )
    assert (data["primary_cause"], data["subtype"]) == (
        "benchmark_or_data_failure",
        "no_valid_companion_in_index",
    )

    missing = _classify(_trace(target_rank=None), target_rank=None)
    assert (missing["primary_cause"], missing["subtype"]) == (
        "retrieval_failure",
        "target_not_retrieved",
    )

    outside_limit = _classify(_trace(target_rank=None), target_rank=55)
    assert (outside_limit["primary_cause"], outside_limit["subtype"]) == (
        "retrieval_failure",
        "target_outside_tool_limit",
    )

    shallow = _classify(_trace(target_rank=None), target_rank=17)
    assert (shallow["primary_cause"], shallow["subtype"]) == (
        "search_orchestration_failure",
        "insufficient_search_depth",
    )


@pytest.mark.parametrize(
    ("searched", "route_ranks", "expected_subtype"),
    [
        ({"lexical": 5}, {"lexical": 7, "dense": 2}, "relevant_search_route_not_called"),
        ({"lexical": 5, "dense": 5}, {"lexical": 12, "dense": 58}, "insufficient_search_depth"),
        ({"lexical": 5}, {"lexical": 2, "dense": 1}, "target_disclosure_inconsistency"),
    ],
)
def test_disclosure_diagnosis_respects_search_routes(
    searched: dict[str, int], route_ranks: dict[str, int], expected_subtype: str
) -> None:
    trace = _trace(target_rank=None, inspect=False)
    trace["provenance"]["events"] = [
        {
            "sequence": index,
            "actor": "manager",
            "event_type": "tool_execution",
            "details": {
                "tool": "search_lexical_candidates" if route == "lexical" else "search_semantic_candidates",
                "arguments": {"top_k": depth, "page": 1},
                "diagnostics": {"route": route, "rank_end": depth},
                "result": [],
            },
        }
        for index, (route, depth) in enumerate(searched.items(), start=1)
    ]
    query = {
        "query_id": "q",
        "query_publication_id": "pmid:query",
        "expected_decision": "match_existing",
        "expected_study_id": "study:target",
    }
    index, retrieval = _records(target_rank=min(route_ranks.values()))
    retrieval["ranked_candidates"] = [
        {"study_id": "study:target", "route_ranks": route_ranks}
    ]
    prediction = _existing_prediction()
    prediction["decision"]["evidence_publication_ids"] = ["pmid:query"]
    result = classify_case(
        query,
        prediction,
        trace,
        index,
        retrieval,
        agent_max_search_depth=50,
        manual_review_all_failures=True,
    )
    assert result["subtype"] == expected_subtype
    assert result["evidence"]["searched_route_depths"] == searched
    assert result["evidence"]["target_route_ranks"] == route_ranks


def test_classifies_inspection_comparison_and_manager_failures() -> None:
    not_inspected = _classify(_trace(inspect=False))
    assert not_inspected["subtype"] == "target_not_inspected"

    not_compared = _classify(_trace())
    assert not_compared["subtype"] == "target_inspected_not_compared"

    inconsistent = _classify(
        _trace(
            comparison={
                "best_study_id": None,
                "compatible_study_ids": ["study:target"],
                "contradictory_study_ids": ["study:target"],
                "evidence": [],
            }
        )
    )
    assert inconsistent["subtype"] == "inconsistent_comparison_output"

    manager = _classify(
        _trace(
            comparison={
                "best_study_id": "study:target",
                "compatible_study_ids": ["study:target"],
                "contradictory_study_ids": [],
                "evidence": ["Exact registration ID"],
            }
        )
    )
    assert (manager["primary_cause"], manager["subtype"]) == (
        "final_decision_failure",
        "manager_rejected_supported_target",
    )


def test_undiscovered_placeholder_is_secondary_to_existing_study_cause() -> None:
    failed_prediction = {
        "query_id": "q",
        "status": "run_failed",
        "error": "ValueError: Manager selected a study that was not discovered by a tool",
        "decision": None,
    }

    not_inspected = _classify(
        _trace(inspect=False),
        prediction=failed_prediction,
    )
    assert (not_inspected["primary_cause"], not_inspected["subtype"]) == (
        "candidate_inspection_failure",
        "target_not_inspected",
    )
    assert "undiscovered_study_reference" in not_inspected["secondary_tags"]

    shallow = _classify(
        _trace(target_rank=None, inspect=False),
        target_rank=32,
        prediction=failed_prediction,
    )
    assert (shallow["primary_cause"], shallow["subtype"]) == (
        "search_orchestration_failure",
        "insufficient_search_depth",
    )
    assert "undiscovered_study_reference" in shallow["secondary_tags"]


def test_old_comparison_graph_recursion_has_specific_execution_subtype() -> None:
    prediction = {
        "query_id": "q",
        "status": "run_failed",
        "error": "GraphRecursionError: Recursion limit of 24 reached",
        "decision": None,
        "tool_usage": {"comparison_agent_calls": 1},
    }
    result = _classify(_trace(), prediction=prediction)
    assert (result["primary_cause"], result["subtype"]) == (
        "execution_failure",
        "comparison_structured_output_retry_exhausted",
    )

    completed_comparison_trace = _trace(
        comparison={
            "best_study_id": "study:target",
            "compatible_study_ids": ["study:target"],
        }
    )
    manager_graph_failure = _classify(
        completed_comparison_trace,
        prediction=prediction,
    )
    assert (manager_graph_failure["primary_cause"], manager_graph_failure["subtype"]) == (
        "execution_failure",
        "graph_recursion_limit",
    )


def test_unavailable_target_comparison_is_a_comparison_failure() -> None:
    trace = _trace(
        comparison={
            "error": "comparison unavailable",
            "error_type": "comparison_structured_output_retry_exhausted",
        }
    )
    result = _classify(trace)
    assert (result["primary_cause"], result["subtype"]) == (
        "comparison_failure",
        "comparison_structured_output_retry_exhausted",
    )


def test_new_study_placeholder_is_wrong_terminal_tool() -> None:
    query = {
        "query_id": "q",
        "query_publication_id": "pmid:query",
        "expected_decision": "create_new",
        "expected_study_id": None,
        "source_study_id": "study:source",
    }
    prediction = {
        "query_id": "q",
        "status": "run_failed",
        "error": "ValueError: Manager selected a study that was not discovered by a tool",
        "decision": None,
    }
    trace = _trace(target_rank=None, inspect=False)
    index, retrieval = _records(target_rank=None)
    index["indexed_companion_ids"] = []

    result = classify_case(
        query,
        prediction,
        trace,
        index,
        retrieval,
        agent_max_search_depth=50,
        manual_review_all_failures=True,
    )

    assert (result["primary_cause"], result["subtype"]) == (
        "final_decision_failure",
        "wrong_terminal_tool",
    )
    assert "undiscovered_study_reference" in result["secondary_tags"]


@pytest.mark.parametrize(
    ("comparison", "expected_cause", "expected_subtype"),
    [
        (
            {
                "best_study_id": "study:distractor",
                "compatible_study_ids": ["study:distractor"],
                "contradictory_study_ids": [],
            },
            "comparison_failure",
            "comparison_false_support",
        ),
        (
            {
                "best_study_id": None,
                "compatible_study_ids": [],
                "contradictory_study_ids": ["study:distractor"],
            },
            "final_decision_failure",
            "manager_overrode_contradiction",
        ),
    ],
)
def test_classifies_new_study_false_matches(
    comparison: dict[str, Any], expected_cause: str, expected_subtype: str
) -> None:
    query = {
        "query_id": "q",
        "query_publication_id": "pmid:query",
        "expected_decision": "create_new",
        "expected_study_id": None,
        "source_study_id": "study:source",
    }
    prediction = _existing_prediction(matched_study_id="study:distractor")
    trace = _trace(target="study:distractor", comparison=comparison, predicted="study:distractor")
    index, retrieval = _records()
    index["indexed_companion_ids"] = []
    result = classify_case(
        query,
        prediction,
        trace,
        index,
        retrieval,
        agent_max_search_depth=50,
        manual_review_all_failures=True,
    )
    assert (result["primary_cause"], result["subtype"]) == (
        expected_cause,
        expected_subtype,
    )


def test_diagnose_run_uses_stored_vectors_and_writes_canonical_artifacts(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    publications = [
        {
            "publication_id": "pmid:query",
            "publication_type": "pubmed_article",
            "title": "Query",
            "abstract": "Same trial",
            "embedding_text": "same trial",
            "embedding_text_sha256": "query-hash",
            "embedding_eligible": True,
        },
        {
            "publication_id": "pmid:companion",
            "publication_type": "pubmed_article",
            "title": "Companion",
            "abstract": "Same trial",
            "embedding_text": "same trial",
            "embedding_text_sha256": "companion-hash",
            "embedding_eligible": True,
        },
        {
            "publication_id": "pmid:distractor",
            "publication_type": "pubmed_article",
            "title": "Other",
            "abstract": "Other trial",
            "embedding_text": "other trial",
            "embedding_text_sha256": "distractor-hash",
            "embedding_eligible": True,
        },
    ]
    studies = [
        {
            "study_id": "study:target",
            "publication_ids": ["pmid:query", "pmid:companion"],
        },
        {"study_id": "study:other", "publication_ids": ["pmid:distractor"]},
    ]
    query = {
        "query_id": "q",
        "query_publication_id": "pmid:query",
        "expected_decision": "match_existing",
        "expected_study_id": "study:target",
        "source_study_id": "study:target",
    }
    write_jsonl(config.sample_dir / "publication_profiles.jsonl", publications)
    write_jsonl(config.sample_dir / "study_profiles.jsonl", studies)
    write_jsonl(config.sample_dir / "benchmark_queries.jsonl", [query])
    client = QdrantClient(":memory:")
    build_index(config, embedding_client=FakeEmbeddings(), qdrant_client=client)
    store = StudyVectorStore(
        config, qdrant_client=client, embedding_client=FakeEmbeddings()
    )
    run_dir = config.runs_dir / "diagnosed"
    prediction = _existing_prediction()
    trace = _trace(
        comparison={
            "best_study_id": "study:target",
            "compatible_study_ids": ["study:target"],
            "contradictory_study_ids": [],
            "evidence": ["Same trial"],
        }
    )
    write_jsonl(run_dir / "predictions.jsonl", [prediction])
    write_jsonl(run_dir / "traces.jsonl", [trace])
    write_json(run_dir / "run_manifest.json", {"query_ids": ["q"]})

    first = diagnose_run(config, run_dir, vector_store=store, audit_top_k=100)
    first_failure_bytes = (run_dir / "failure_cases.jsonl").read_bytes()
    second = diagnose_run(config, run_dir, vector_store=store, audit_top_k=100)
    adjudication = next(read_jsonl(run_dir / "manual_adjudication.jsonl"))
    adjudication["notes"] = "Reviewed source metadata"
    adjudication["automatic_subtype"] = "outdated"
    write_jsonl(run_dir / "manual_adjudication.jsonl", [adjudication])
    reused = reclassify_saved_audits(config, run_dir)

    assert first["failure_count"] == 1
    assert first["primary_causes"] == {
        "final_decision_failure": {
            "count": 1,
            "subtypes": {"manager_rejected_supported_target": 1},
        }
    }
    assert first == second
    assert reused["failure_count"] == first["failure_count"]
    updated_adjudication = next(read_jsonl(run_dir / "manual_adjudication.jsonl"))
    assert updated_adjudication["notes"] == "Reviewed source metadata"
    assert updated_adjudication["automatic_subtype"] == "manager_rejected_supported_target"
    assert (run_dir / "failure_cases.jsonl").read_bytes() == first_failure_bytes
    failure = next(read_jsonl(run_dir / "failure_cases.jsonl"))
    assert failure["primary_cause"] == "final_decision_failure"
    retrieval = next(read_jsonl(run_dir / "retrieval_audit.jsonl"))
    assert retrieval["target_rank"] == 1
    assert retrieval["query_publication_excluded"] is True
    manifest = read_json(run_dir / "failure_analysis_manifest.json")
    assert manifest["external_model_calls"] == 0
    assert manifest["external_embedding_calls"] == 0
    assert (run_dir / "manual_adjudication_template.jsonl").is_file()
    assert all(not key.startswith("/") for key in manifest["input_sha256"])
