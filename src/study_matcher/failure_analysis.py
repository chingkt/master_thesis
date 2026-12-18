from __future__ import annotations

import csv
import io
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

from .config import MatcherConfig
from .io import read_json, read_jsonl, sha256_file, write_json, write_jsonl, write_text
from .retrieval import merge_independent_rankings
from .vector_store import StudyVectorStore, collection_name


FAILURE_ANALYSIS_SCHEMA_VERSION = "1.4"


def _by_id(rows: Iterable[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    return {str(row[key]): row for row in rows}


def _profile_issues(profile: dict[str, Any] | None) -> list[str]:
    if profile is None:
        return ["missing_publication_profile"]
    issues: list[str] = []
    if not profile.get("embedding_eligible"):
        issues.append("not_embedding_eligible")
    if not str(profile.get("embedding_text") or "").strip():
        issues.append("empty_embedding_text")
    if not str(profile.get("title") or "").strip():
        issues.append("missing_title")
    if (
        profile.get("publication_type") == "pubmed_article"
        and not str(profile.get("abstract") or "").strip()
    ):
        issues.append("missing_abstract")
    return issues


def audit_index(
    queries: Sequence[dict[str, Any]],
    studies: dict[str, dict[str, Any]],
    publications: dict[str, dict[str, Any]],
    vector_store: StudyVectorStore,
) -> list[dict[str, Any]]:
    publication_ids = sorted(publications)
    indexed_payloads = vector_store.publication_payloads(publication_ids)
    records: list[dict[str, Any]] = []
    for query in sorted(queries, key=lambda row: str(row["query_id"])):
        query_id = str(query["query_id"])
        query_publication_id = str(query["query_publication_id"])
        expected_existing = query.get("expected_decision") == "match_existing"
        study_id_value = (
            query.get("expected_study_id")
            if expected_existing
            else query.get("source_study_id")
        )
        if not expected_existing and study_id_value is None:
            inferred = [
                study_id
                for study_id, study in studies.items()
                if query_publication_id
                in {str(value) for value in study.get("publication_ids") or []}
            ]
            if len(inferred) == 1:
                study_id_value = inferred[0]
        study_id = str(study_id_value) if study_id_value is not None else None
        study = studies.get(study_id) if study_id is not None else None
        publication_ids_for_study = [
            str(value) for value in (study or {}).get("publication_ids") or []
        ]
        companions = sorted(
            value for value in publication_ids_for_study if value != query_publication_id
        )
        indexed_companions: list[str] = []
        missing_companions: list[str] = []
        payload_mismatches: list[dict[str, Any]] = []
        profile_issues: dict[str, list[str]] = {}
        for publication_id in companions:
            issues = _profile_issues(publications.get(publication_id))
            if issues:
                profile_issues[publication_id] = issues
            payload = indexed_payloads.get(publication_id)
            if payload is None:
                missing_companions.append(publication_id)
                continue
            mismatch: dict[str, Any] = {}
            if str(payload.get("study_id")) != study_id:
                mismatch["study_id"] = payload.get("study_id")
            expected_hash = (publications.get(publication_id) or {}).get(
                "embedding_text_sha256"
            )
            if expected_hash and payload.get("embedding_text_sha256") != expected_hash:
                mismatch["embedding_text_sha256"] = payload.get(
                    "embedding_text_sha256"
                )
            if mismatch:
                payload_mismatches.append(
                    {"publication_id": publication_id, "observed": mismatch}
                )
            else:
                indexed_companions.append(publication_id)

        data_issues: list[str] = []
        if study is None:
            data_issues.append("missing_study_profile")
        if expected_existing:
            if not companions:
                data_issues.append("no_companion_after_withholding")
            if companions and not indexed_companions:
                data_issues.append("no_valid_companion_in_index")
        elif companions:
            data_issues.append("new_study_benchmark_has_companions")
        if payload_mismatches:
            data_issues.append("companion_payload_mismatch")

        query_payload = indexed_payloads.get(query_publication_id)
        query_profile_issues = _profile_issues(publications.get(query_publication_id))
        if query_payload is None:
            data_issues.append("query_publication_missing_from_index")
        records.append(
            {
                "query_id": query_id,
                "query_publication_id": query_publication_id,
                "expected_decision": query.get("expected_decision"),
                "expected_study_id": query.get("expected_study_id"),
                "source_study_id": query.get("source_study_id"),
                "study_profile_found": study is not None,
                "companion_publication_ids": companions,
                "indexed_companion_ids": indexed_companions,
                "missing_companion_ids": missing_companions,
                "payload_mismatches": payload_mismatches,
                "query_indexed": query_payload is not None,
                "query_profile_issues": query_profile_issues,
                "companion_profile_issues": profile_issues,
                "target_study_searchable": bool(indexed_companions)
                if expected_existing
                else None,
                "benchmark_valid_for_automatic_analysis": not data_issues,
                "data_issues": data_issues,
            }
        )
    return records


def audit_retrieval(
    queries: Sequence[dict[str, Any]],
    publications: dict[str, dict[str, Any]],
    vector_store: StudyVectorStore,
    *,
    audit_top_k: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for query in sorted(queries, key=lambda row: str(row["query_id"])):
        query_publication_id = str(query["query_publication_id"])
        profile = publications[query_publication_id]
        route_method = getattr(vector_store, "search_enabled_routes", None)
        if callable(route_method):
            route_results = route_method(profile, top_k=audit_top_k)
            candidates = merge_independent_rankings(route_results)
            retrieval_diagnostics = {
                "mode": "independent_search_tools",
                "routes_attempted": sorted(route_results),
                "route_study_counts": {
                    route: len(rows) for route, rows in sorted(route_results.items())
                },
            }
        else:
            candidates = vector_store.search(profile, top_k=audit_top_k)
            retrieval_diagnostics = {
                "routes_attempted": ["dense"],
                "fusion": "dense_only_store",
            }
        expected_study_id = query.get("expected_study_id")
        target = next(
            (
                candidate
                for candidate in candidates
                if str(candidate.get("study_id")) == str(expected_study_id)
            ),
            None,
        ) if expected_study_id is not None else None
        query_excluded = all(
            str(hit.get("publication_id")) != query_publication_id
            for candidate in candidates
            for hit in candidate.get("publication_hits") or []
        )
        records.append(
            {
                "query_id": str(query["query_id"]),
                "query_publication_id": query_publication_id,
                "expected_study_id": expected_study_id,
                "audit_top_k": audit_top_k,
                "returned_study_count": len(candidates),
                "retrieval_diagnostics": retrieval_diagnostics,
                "target_retrieved": target is not None
                if expected_study_id is not None
                else None,
                "target_rank": int(target["rank"]) if target is not None else None,
                "target_score": float(target["score"]) if target is not None else None,
                "query_publication_excluded": query_excluded,
                "ranked_candidates": candidates,
            }
        )
    return records


def normalize_trace(
    trace: dict[str, Any], *, expected_study_id: str | None
) -> dict[str, Any]:
    events = list((trace.get("provenance") or {}).get("events") or [])
    search_events: list[dict[str, Any]] = []
    inspected: dict[str, list[int]] = {}
    comparisons: list[dict[str, Any]] = []
    disclosed_studies: set[str] = set()
    disclosed_publications: set[str] = {str(trace.get("query_publication_id"))}
    for event in events:
        details = event.get("details") or {}
        if event.get("event_type") != "tool_execution":
            continue
        tool = details.get("tool")
        sequence = int(event.get("sequence") or 0)
        if tool in {
            "search_semantic_candidates",
            "search_lexical_candidates",
            "search_identifier_candidates",
            "search_participant_candidates",
            "search_intervention_candidates",
            "search_condition_candidates",
            "search_outcome_candidates",
            "search_candidate_studies",
            "search_similar_studies",
        }:
            result = details.get("result") if isinstance(details.get("result"), list) else []
            arguments = details.get("arguments") or {}
            diagnostics = details.get("diagnostics") or {}
            requested_top_k = int(arguments.get("top_k") or 0)
            requested_page = int(arguments.get("page") or 1)
            search_events.append(
                {
                    "sequence": sequence,
                    "route": diagnostics.get("route"),
                    "requested_top_k": requested_top_k,
                    "requested_page": requested_page,
                    "requested_depth": (
                        0
                        if diagnostics.get("error")
                        else int(
                            diagnostics.get("rank_end")
                            or requested_top_k * requested_page
                        )
                    ),
                    "results": result,
                }
            )
            for candidate in result:
                disclosed_studies.add(str(candidate.get("study_id")))
                for hit in candidate.get("publication_hits") or []:
                    disclosed_publications.add(str(hit.get("publication_id")))
        elif tool == "get_candidate_study":
            study_id = str((details.get("arguments") or {}).get("study_id"))
            if not (details.get("result") or {}).get("error"):
                inspected.setdefault(study_id, []).append(sequence)
                for publication in (details.get("result") or {}).get("publications") or []:
                    disclosed_publications.add(str(publication.get("publication_id")))
        elif tool in {"compare_candidate_studies", "verify_candidate_study"}:
            arguments = details.get("arguments") or {}
            result = details.get("result") if isinstance(details.get("result"), dict) else {}
            from .pairwise_contract import packet_studies, legacy_diagnostic_result
            if tool == "verify_candidate_study":
                sid = arguments.get("study_id")
                arguments = {**arguments, "study_ids": [sid] if sid else []}
                result = legacy_diagnostic_result(result, sid)
            for candidate in packet_studies(details.get("input") or {}):
                study_id = str(candidate.get("study_id"))
                inspected.setdefault(study_id, []).append(sequence)
                for publication in candidate.get("publications") or []:
                    disclosed_publications.add(str(publication.get("publication_id")))
            comparisons.append(
                {
                    "sequence": sequence,
                    "study_ids": [str(value) for value in arguments.get("study_ids") or []],
                    "result": result,
                    "available": not bool(result.get("error")),
                }
            )

    expected = str(expected_study_id) if expected_study_id is not None else None
    disclosed_rank = None
    disclosure_sequences: list[int] = []
    if expected is not None:
        ranks: list[int] = []
        for search in search_events:
            for candidate in search["results"]:
                if str(candidate.get("study_id")) == expected:
                    ranks.append(int(candidate.get("rank") or 0))
                    disclosure_sequences.append(search["sequence"])
        disclosed_rank = min(ranks) if ranks else None
    target_comparison_attempts = [
        value for value in comparisons if expected is not None and expected in value["study_ids"]
    ]
    target_comparisons = [
        value for value in target_comparison_attempts if value["available"]
    ]
    target_comparison = target_comparisons[-1] if target_comparisons else None
    searched_route_depths: dict[str, int] = {}
    for search in search_events:
        if search["route"]:
            route = str(search["route"])
            searched_route_depths[route] = max(
                searched_route_depths.get(route, 0), search["requested_depth"]
            )
    target_comparison_error = (
        (target_comparison_attempts[-1].get("result") or {}).get("error_type")
        if target_comparison_attempts and not target_comparison_attempts[-1]["available"]
        else None
    )
    comparison_result = (target_comparison or {}).get("result") or {}
    compatible = {str(value) for value in comparison_result.get("compatible_study_ids") or []}
    contradictory = {
        str(value) for value in comparison_result.get("contradictory_study_ids") or []
    }
    best = comparison_result.get("best_study_id")
    best = str(best) if best is not None else None
    comparison_inconsistent = bool(
        expected is not None
        and (expected in compatible and expected in contradictory)
    ) or bool(best is not None and best in contradictory)
    return {
        "trace_has_event_ledger": bool(events),
        "search_call_count": len(search_events),
        "maximum_requested_top_k": max(
            (value["requested_top_k"] for value in search_events), default=0
        ),
        "maximum_requested_rank": max(
            (value["requested_depth"] for value in search_events), default=0
        ),
        "searched_route_depths": searched_route_depths,
        "search_sequences": [value["sequence"] for value in search_events],
        "disclosed_study_ids": sorted(disclosed_studies),
        "target_disclosed": expected in disclosed_studies if expected is not None else None,
        "target_disclosed_rank": disclosed_rank,
        "target_disclosure_sequences": disclosure_sequences,
        "inspected_study_ids": sorted(inspected),
        "target_inspected": expected in inspected if expected is not None else None,
        "target_inspection_sequences": inspected.get(expected, []) if expected else [],
        "comparison_count": len(comparisons),
        "comparison_study_ids": sorted(
            {study_id for value in comparisons for study_id in value["study_ids"]}
        ),
        "target_compared": bool(target_comparisons) if expected is not None else None,
        "target_comparison_attempted": bool(target_comparison_attempts)
        if expected is not None
        else None,
        "target_comparison_error_type": target_comparison_error,
        "target_comparison_sequence": (target_comparison or {}).get("sequence"),
        "comparison_best_study_id": best,
        "comparison_compatible_study_ids": sorted(compatible),
        "comparison_contradictory_study_ids": sorted(contradictory),
        "comparison_inconsistent": comparison_inconsistent,
        "comparison_evidence": list(comparison_result.get("evidence") or []),
        "comparisons": comparisons,
        "disclosed_publication_ids": sorted(disclosed_publications),
    }


def _outcome(query: dict[str, Any], prediction: dict[str, Any]) -> str:
    if prediction.get("status") != "completed" or not prediction.get("decision"):
        return "execution_failure"
    expected_existing = query.get("expected_decision") == "match_existing"
    decision = prediction.get("decision") or {}
    predicted_existing = decision.get("decision") == "match_existing"
    if expected_existing:
        if predicted_existing and str(decision.get("matched_study_id")) == str(
            query.get("expected_study_id")
        ):
            return "correct"
        if predicted_existing:
            return "wrong_study_assignment"
        return "missed_existing_study"
    return "false_match" if predicted_existing else "correct"


def _execution_subtype(
    error: Any,
    prediction: dict[str, Any] | None = None,
    normalized_trace: dict[str, Any] | None = None,
) -> str:
    text = str(error or "").casefold()
    if (
        "comparison_structured_output_retry_exhausted" in text
        or "comparisonattemptlimiterror" in text
    ):
        return "comparison_structured_output_retry_exhausted"
    if "managersteplimiterror" in text or "model-step limit" in text:
        return "manager_step_limit"
    if "graphrecursionerror" in text or "recursion" in text:
        comparison_calls = int(
            ((prediction or {}).get("tool_usage") or {}).get(
                "comparison_agent_calls", 0
            )
            or 0
        )
        completed_comparisons = int(
            (normalized_trace or {}).get("comparison_count") or 0
        )
        return (
            "comparison_structured_output_retry_exhausted"
            if comparison_calls > completed_comparisons
            else "graph_recursion_limit"
        )
    if "timeout" in text:
        return "timeout"
    if "schema" in text or "structured" in text:
        return "invalid_structured_response"
    if "undiscovered publication" in text:
        return "invalid_evidence_reference"
    if "not discovered" in text:
        return "undiscovered_study_reference"
    return "model_or_tool_error"


def _comparison_for_study(
    normalized: dict[str, Any], study_id: str
) -> dict[str, Any] | None:
    matches = [
        value
        for value in normalized.get("comparisons") or []
        if study_id in value["study_ids"]
    ]
    return matches[-1] if matches else None


def classify_case(
    query: dict[str, Any],
    prediction: dict[str, Any],
    trace: dict[str, Any],
    index_record: dict[str, Any],
    retrieval_record: dict[str, Any],
    *,
    agent_max_search_depth: int,
    manual_review_all_failures: bool,
) -> dict[str, Any]:
    query_id = str(query["query_id"])
    expected_study_id = query.get("expected_study_id")
    normalized = normalize_trace(trace, expected_study_id=expected_study_id)
    target_candidate = next(
        (
            candidate
            for candidate in retrieval_record.get("ranked_candidates") or []
            if str(candidate.get("study_id")) == str(expected_study_id)
        ),
        None,
    )
    target_route_ranks = {
        str(route): int(rank)
        for route, rank in ((target_candidate or {}).get("route_ranks") or {}).items()
    }
    outcome = _outcome(query, prediction)
    comparison_enabled = (prediction.get("tool_usage") or {}).get("comparison_enabled", True)
    decision = prediction.get("decision") or {}
    evidence_ids = [str(value) for value in decision.get("evidence_publication_ids") or []]
    invalid_evidence_ids = sorted(
        set(evidence_ids) - set(normalized["disclosed_publication_ids"])
    )
    predicted_study_id = decision.get("matched_study_id")
    matched_study_was_disclosed = (
        str(predicted_study_id) in normalized["disclosed_study_ids"]
        if predicted_study_id is not None
        else None
    )
    primary_cause = None
    subtype = None
    secondary_tags: list[str] = []
    if retrieval_record.get("target_rank") is not None:
        secondary_tags.append(f"target_rank_{retrieval_record['target_rank']}")
    if index_record.get("indexed_companion_ids") and all(
        value.startswith("who_trialsearch:")
        for value in index_record["indexed_companion_ids"]
    ):
        secondary_tags.append("who_only_companion_evidence")
    if len(index_record.get("indexed_companion_ids") or []) == 1:
        secondary_tags.append("single_indexed_companion")
    if index_record.get("query_profile_issues"):
        secondary_tags.extend(index_record["query_profile_issues"])
    if invalid_evidence_ids:
        secondary_tags.append("invalid_evidence_reference")
    if retrieval_record.get("query_publication_excluded") is False:
        secondary_tags.append("query_publication_not_excluded")

    execution_subtype = (
        _execution_subtype(prediction.get("error"), prediction, normalized)
        if outcome == "execution_failure"
        else None
    )
    deferred_undiscovered_study = (
        execution_subtype == "undiscovered_study_reference"
    )
    if deferred_undiscovered_study:
        secondary_tags.append("undiscovered_study_reference")

    if outcome != "correct":
        if index_record.get("data_issues"):
            primary_cause = "benchmark_or_data_failure"
            subtype = str(index_record["data_issues"][0])
        elif outcome == "execution_failure" and not deferred_undiscovered_study:
            primary_cause = "execution_failure"
            subtype = execution_subtype
        elif (
            invalid_evidence_ids or matched_study_was_disclosed is False
        ) and not deferred_undiscovered_study:
            primary_cause = "execution_failure"
            subtype = (
                "invalid_evidence_reference"
                if invalid_evidence_ids
                else "undisclosed_study_reference"
            )
        elif query.get("expected_decision") == "match_existing":
            target_rank = retrieval_record.get("target_rank")
            trace_only = (
                retrieval_record.get("status") == "skipped_target_disclosed"
                and normalized["target_disclosed"]
            )
            if target_rank is None and not trace_only:
                primary_cause = "retrieval_failure"
                subtype = "target_not_retrieved"
            elif target_rank is not None and int(target_rank) > agent_max_search_depth:
                primary_cause = "retrieval_failure"
                subtype = "target_outside_tool_limit"
            elif normalized["search_call_count"] == 0:
                primary_cause = "search_orchestration_failure"
                subtype = "manager_did_not_search"
            elif not normalized["target_disclosed"]:
                searched_depths = normalized["searched_route_depths"]
                if target_route_ranks:
                    if any(
                        searched_depths.get(route, 0) >= rank
                        for route, rank in target_route_ranks.items()
                        if route in searched_depths
                    ):
                        primary_cause = "retrieval_failure"
                        subtype = "target_disclosure_inconsistency"
                    elif any(
                        route not in searched_depths and rank <= agent_max_search_depth
                        for route, rank in target_route_ranks.items()
                    ):
                        primary_cause = "search_orchestration_failure"
                        subtype = "relevant_search_route_not_called"
                    else:
                        primary_cause = "search_orchestration_failure"
                        subtype = "insufficient_search_depth"
                elif normalized["maximum_requested_rank"] < int(target_rank):
                    primary_cause = "search_orchestration_failure"
                    subtype = "insufficient_search_depth"
                else:
                    primary_cause = "retrieval_failure"
                    subtype = "target_disclosure_inconsistency"
            elif not normalized["target_inspected"]:
                primary_cause = "candidate_inspection_failure"
                subtype = "target_not_inspected"
            elif not comparison_enabled:
                primary_cause = "final_decision_failure"
                subtype = "manager_direct_identity_error"
            elif normalized["target_comparison_error_type"]:
                primary_cause = "comparison_failure"
                subtype = normalized["target_comparison_error_type"]
            elif not normalized["target_compared"]:
                primary_cause = "candidate_inspection_failure"
                subtype = "target_inspected_not_compared"
            elif normalized["comparison_inconsistent"]:
                primary_cause = "comparison_failure"
                subtype = "inconsistent_comparison_output"
            elif normalized["comparison_best_study_id"] != str(expected_study_id):
                primary_cause = "comparison_failure"
                subtype = (
                    "target_marked_contradictory"
                    if str(expected_study_id)
                    in normalized["comparison_contradictory_study_ids"]
                    else "target_not_selected_as_best"
                )
            else:
                primary_cause = "final_decision_failure"
                subtype = "manager_rejected_supported_target"
        else:
            if deferred_undiscovered_study:
                primary_cause = "final_decision_failure"
                subtype = "wrong_terminal_tool"
            else:
                predicted = str(predicted_study_id)
                inspected = predicted in normalized["inspected_study_ids"]
                comparison = _comparison_for_study(normalized, predicted)
                if not inspected:
                    primary_cause = "final_decision_failure"
                    subtype = "premature_false_match"
                elif comparison is None and not comparison_enabled:
                    primary_cause = "final_decision_failure"
                    subtype = "manager_direct_false_match"
                elif comparison is None:
                    primary_cause = "candidate_inspection_failure"
                    subtype = "insufficient_verification"
                else:
                    result = comparison.get("result") or {}
                    compatible = {
                        str(value)
                        for value in result.get("compatible_study_ids") or []
                    }
                    contradictory = {
                        str(value) for value in result.get("contradictory_study_ids") or []
                    }
                    if predicted in contradictory:
                        primary_cause = "final_decision_failure"
                        subtype = "manager_overrode_contradiction"
                    elif (
                        str(result.get("best_study_id")) == predicted
                        or predicted in compatible
                    ):
                        primary_cause = "comparison_failure"
                        subtype = "comparison_false_support"
                    else:
                        primary_cause = "final_decision_failure"
                        subtype = "manager_forced_unsupported_match"

    trace_sequences = sorted(
        set(
            normalized["search_sequences"]
            + normalized["target_disclosure_sequences"]
            + normalized["target_inspection_sequences"]
            + ([normalized["target_comparison_sequence"]]
               if normalized["target_comparison_sequence"] is not None else [])
        )
    )
    return {
        "query_id": query_id,
        "query_publication_id": query.get("query_publication_id"),
        "expected_decision": query.get("expected_decision"),
        "expected_study_id": expected_study_id,
        "observed_decision": decision.get("decision"),
        "observed_study_id": predicted_study_id,
        "outcome": outcome,
        "primary_cause": primary_cause,
        "subtype": subtype,
        "secondary_tags": sorted(set(secondary_tags)),
        "automatic_classification": outcome == "correct" or primary_cause is not None,
        "manual_review_required": bool(
            outcome != "correct" and manual_review_all_failures
        ),
        "evidence": {
            "target_indexed_companion_ids": index_record.get("indexed_companion_ids") or [],
            "target_rank": retrieval_record.get("target_rank"),
            "target_route_ranks": target_route_ranks,
            "target_score": retrieval_record.get("target_score"),
            "maximum_requested_top_k": normalized["maximum_requested_top_k"],
            "maximum_requested_rank": normalized["maximum_requested_rank"],
            "searched_route_depths": normalized["searched_route_depths"],
            "target_disclosed": normalized["target_disclosed"],
            "target_inspected": normalized["target_inspected"],
            "target_compared": normalized["target_compared"],
            "comparison_best_study_id": normalized["comparison_best_study_id"],
            "comparison_compatible_study_ids": normalized[
                "comparison_compatible_study_ids"
            ],
            "comparison_contradictory_study_ids": normalized[
                "comparison_contradictory_study_ids"
            ],
            "comparison_inconsistent": normalized["comparison_inconsistent"],
            "invalid_evidence_publication_ids": invalid_evidence_ids,
            "matched_study_was_disclosed": matched_study_was_disclosed,
            "trace_sequences": trace_sequences,
        },
    }


def _summary(cases: Sequence[dict[str, Any]], *, run_id: str, audit_top_k: int) -> dict[str, Any]:
    failures = [row for row in cases if row["outcome"] != "correct"]
    failures_by_cause: dict[str, list[dict[str, Any]]] = {}
    for row in failures:
        failures_by_cause.setdefault(str(row["primary_cause"]), []).append(row)
    primary_causes = {
        cause: {
            "count": len(rows),
            "subtypes": dict(
                sorted(Counter(str(row["subtype"]) for row in rows).items())
            ),
        }
        for cause, rows in sorted(failures_by_cause.items())
    }
    return {
        "schema_version": FAILURE_ANALYSIS_SCHEMA_VERSION,
        "run_id": run_id,
        "audit_top_k": audit_top_k,
        "query_count": len(cases),
        "correct_count": len(cases) - len(failures),
        "failure_count": len(failures),
        "manual_review_required_count": sum(
            bool(row["manual_review_required"]) for row in failures
        ),
        "outcomes": dict(sorted(Counter(row["outcome"] for row in cases).items())),
        "primary_causes": primary_causes,
        "secondary_tags": dict(
            sorted(
                Counter(
                    tag
                    for row in failures
                    for tag in row.get("secondary_tags") or []
                ).items()
            )
        ),
    }


def _failure_csv(rows: Sequence[dict[str, Any]]) -> str:
    output = io.StringIO(newline="")
    fields = (
        "query_id",
        "query_publication_id",
        "expected_decision",
        "expected_study_id",
        "observed_decision",
        "observed_study_id",
        "outcome",
        "primary_cause",
        "subtype",
        "secondary_tags",
        "target_rank",
        "manual_review_required",
    )
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                **{key: row.get(key) for key in fields},
                "secondary_tags": "|".join(row.get("secondary_tags") or []),
                "target_rank": (row.get("evidence") or {}).get("target_rank"),
            }
        )
    return output.getvalue()


def diagnose_run(
    config: MatcherConfig,
    run_dir: Path,
    *,
    vector_store: StudyVectorStore | None = None,
    audit_top_k: int | None = None,
) -> dict[str, Any]:
    depth = int(audit_top_k or config.failure_analysis.audit_top_k)
    if depth < config.agent.max_search_depth:
        raise ValueError(
            "Diagnostic audit depth must be at least agent max_search_depth"
        )
    queries = list(read_jsonl(config.sample_dir / "benchmark_queries.jsonl"))
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.is_file():
        selected_ids = {str(value) for value in read_json(manifest_path).get("query_ids") or []}
        if selected_ids:
            queries = [row for row in queries if str(row["query_id"]) in selected_ids]
    studies = _by_id(read_jsonl(config.sample_dir / "study_profiles.jsonl"), "study_id")
    publications = _by_id(
        read_jsonl(config.sample_dir / "publication_profiles.jsonl"), "publication_id"
    )
    predictions = _by_id(read_jsonl(run_dir / "predictions.jsonl"), "query_id")
    trace_path = run_dir / "traces.jsonl"
    traces = _by_id(read_jsonl(trace_path), "query_id") if trace_path.is_file() else predictions
    missing_predictions = sorted(
        str(row["query_id"]) for row in queries if str(row["query_id"]) not in predictions
    )
    if missing_predictions:
        raise ValueError(
            "Cannot diagnose incomplete run; missing predictions for: "
            + ", ".join(missing_predictions)
        )
    store = vector_store or StudyVectorStore(config)
    configure_profiles = getattr(store, "configure_profiles", None)
    if callable(configure_profiles):
        configure_profiles(publications, studies)
    index_records = audit_index(queries, studies, publications, store)
    retrieval_records = audit_retrieval(
        queries, publications, store, audit_top_k=depth
    )
    return _write_diagnosis(
        config, run_dir, queries, predictions, traces, index_records,
        retrieval_records, depth=depth, audit_source="fresh",
    )


def reclassify_saved_audits(config: MatcherConfig, run_dir: Path) -> dict[str, Any]:
    """Apply current classification rules to saved audits without contacting Qdrant."""
    queries = list(read_jsonl(config.sample_dir / "benchmark_queries.jsonl"))
    manifest_path = run_dir / "run_manifest.json"
    if manifest_path.is_file():
        selected_ids = {str(value) for value in read_json(manifest_path).get("query_ids") or []}
        if selected_ids:
            queries = [row for row in queries if str(row["query_id"]) in selected_ids]
    predictions = _by_id(read_jsonl(run_dir / "predictions.jsonl"), "query_id")
    trace_path = run_dir / "traces.jsonl"
    traces = _by_id(read_jsonl(trace_path), "query_id") if trace_path.is_file() else predictions
    index_records = list(read_jsonl(run_dir / "index_audit.jsonl"))
    retrieval_records = list(read_jsonl(run_dir / "retrieval_audit.jsonl"))
    depth = int(retrieval_records[0]["audit_top_k"])
    if any(int(record["audit_top_k"]) != depth for record in retrieval_records):
        raise ValueError("Saved retrieval audit has inconsistent depths")
    return _write_diagnosis(
        config, run_dir, queries, predictions, traces, index_records,
        retrieval_records, depth=depth, audit_source="saved",
    )


def _write_diagnosis(
    config: MatcherConfig,
    run_dir: Path,
    queries: Sequence[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    traces: dict[str, dict[str, Any]],
    index_records: list[dict[str, Any]],
    retrieval_records: list[dict[str, Any]],
    *,
    depth: int,
    audit_source: str,
) -> dict[str, Any]:
    index_by_query = _by_id(index_records, "query_id")
    retrieval_by_query = _by_id(retrieval_records, "query_id")
    expected_ids = {str(query["query_id"]) for query in queries}
    for label, rows in (
        ("predictions", predictions),
        ("index audit", index_by_query),
        ("retrieval audit", retrieval_by_query),
    ):
        missing = expected_ids - rows.keys()
        if missing:
            raise ValueError(f"Missing {label} for {len(missing)} queries")
    cases = [
        classify_case(
            query,
            predictions[str(query["query_id"])],
            traces.get(str(query["query_id"]), predictions[str(query["query_id"])]),
            index_by_query[str(query["query_id"])],
            retrieval_by_query[str(query["query_id"])],
            agent_max_search_depth=config.agent.max_search_depth,
            manual_review_all_failures=config.failure_analysis.manual_review_all_failures,
        )
        for query in sorted(queries, key=lambda row: str(row["query_id"]))
    ]
    failures = [row for row in cases if row["outcome"] != "correct"]
    summary = _summary(cases, run_id=run_dir.name, audit_top_k=depth)
    write_jsonl(run_dir / "index_audit.jsonl", index_records)
    write_jsonl(run_dir / "retrieval_audit.jsonl", retrieval_records)
    write_jsonl(run_dir / "diagnostic_cases.jsonl", cases)
    write_jsonl(run_dir / "failure_cases.jsonl", failures)
    write_json(run_dir / "failure_summary.json", summary)
    write_text(run_dir / "failure_summary.csv", _failure_csv(failures))
    adjudication_rows = [
        {
            "query_id": row["query_id"],
            "automatic_primary_cause": row["primary_cause"],
            "automatic_subtype": row["subtype"],
            "reviewer_id": None,
            "benchmark_quality": "unreviewed",
            "adjudicated_primary_cause": None,
            "adjudicated_subtype": None,
            "notes": None,
        }
        for row in failures
    ]
    adjudication_template_path = run_dir / "manual_adjudication_template.jsonl"
    write_jsonl(adjudication_template_path, adjudication_rows)
    adjudication_path = run_dir / "manual_adjudication.jsonl"
    if adjudication_path.exists():
        existing_adjudications = _by_id(read_jsonl(adjudication_path), "query_id")
        adjudication_rows = [
            {**row, **existing_adjudications.get(row["query_id"], {}),
             "automatic_primary_cause": row["automatic_primary_cause"],
             "automatic_subtype": row["automatic_subtype"]}
            for row in adjudication_rows
        ]
    write_jsonl(adjudication_path, adjudication_rows)
    input_paths = [
        config.sample_dir / "benchmark_queries.jsonl",
        config.sample_dir / "study_profiles.jsonl",
        config.sample_dir / "publication_profiles.jsonl",
        config.sample_dir / "index_manifest.json",
        run_dir / "predictions.jsonl",
        run_dir / "traces.jsonl",
    ]
    output_paths = [
        run_dir / "index_audit.jsonl",
        run_dir / "retrieval_audit.jsonl",
        run_dir / "diagnostic_cases.jsonl",
        run_dir / "failure_cases.jsonl",
        run_dir / "failure_summary.json",
        run_dir / "failure_summary.csv",
        adjudication_template_path,
    ]
    root = config.config_path.parent

    def stable_path(path: Path) -> str:
        try:
            return str(path.relative_to(root))
        except ValueError:
            return str(path)

    diagnosis_manifest = {
        "schema_version": FAILURE_ANALYSIS_SCHEMA_VERSION,
        "run_id": run_dir.name,
        "config_hash": config.config_hash,
        "qdrant_collection": collection_name(config),
        "audit_top_k": depth,
        "audit_source": audit_source,
        "input_sha256": {
            stable_path(path): sha256_file(path) for path in input_paths if path.is_file()
        },
        "output_sha256": {
            path.name: sha256_file(path) for path in output_paths if path.is_file()
        },
        "external_model_calls": 0,
        "external_embedding_calls": 0,
    }
    write_json(run_dir / "failure_analysis_manifest.json", diagnosis_manifest)
    return {**summary, "artifacts": {path.name: str(path) for path in output_paths}}
