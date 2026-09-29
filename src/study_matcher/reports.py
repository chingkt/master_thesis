from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Sequence

from .io import write_text


RATIONALE_REPORT_SCHEMA_VERSION = "study-matcher-rationale-report-v6"


def _filename(query_id: str) -> str:
    readable = re.sub(r"[^A-Za-z0-9._-]+", "_", query_id).strip("._-")
    digest = hashlib.sha256(query_id.encode("utf-8")).hexdigest()[:8]
    return f"{readable or 'query'}_{digest}.txt"


def _one_line(value: Any) -> str:
    return " ".join(str(value or "").split())


def _excerpt(value: Any, limit: int = 500) -> str:
    text = _one_line(value)
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _publication_lines(publication: dict[str, Any], indent: str = "  ") -> list[str]:
    lines = [
        f"{indent}- {publication.get('publication_id')} "
        f"[{publication.get('publication_type') or 'unknown'}] "
        f"year={publication.get('year') or 'unknown'}",
        f"{indent}  Title: {_one_line(publication.get('title')) or 'none'}",
    ]
    if publication.get("abstract"):
        lines.append(f"{indent}  Abstract excerpt: {_excerpt(publication['abstract'])}")
    identifiers = []
    if publication.get("doi"):
        identifiers.append(f"DOI={publication['doi']}")
    identifiers.extend(
        f"registration={value}"
        for value in publication.get("registration_ids") or []
    )
    if publication.get("trial_registration_id"):
        identifiers.append(f"registration={publication['trial_registration_id']}")
    if identifiers:
        lines.append(f"{indent}  Identifiers: " + ", ".join(sorted(set(identifiers))))
    return lines


def _decision_is_correct(
    query: dict[str, Any], decision: dict[str, Any] | None
) -> bool:
    if not decision:
        return False
    if query.get("expected_decision") == "create_new":
        return decision.get("decision") == "create_new"
    return (
        decision.get("decision") == "match_existing"
        and str(decision.get("matched_study_id"))
        == str(query.get("expected_study_id"))
    )


def render_rationale_report(
    *,
    run_id: str,
    query: dict[str, Any],
    prediction: dict[str, Any],
    trace: dict[str, Any],
    publication: dict[str, Any],
) -> str:
    query_id = str(query["query_id"])
    decision = prediction.get("decision")
    events = list((trace.get("provenance") or {}).get("events") or [])
    input_event = next(
        (event for event in events if event.get("event_type") == "input_received"),
        {},
    )
    maximum_agent_steps = (input_event.get("details") or {}).get(
        "maximum_agent_steps"
    )
    maximum_comparison_attempts = (input_event.get("details") or {}).get(
        "maximum_comparison_model_attempts"
    )
    lines = [
        "STUDY MATCHER EVALUATION RATIONALE",
        f"Schema: {RATIONALE_REPORT_SCHEMA_VERSION}",
        f"Run: {run_id}",
        f"Query: {query_id}",
        "",
        "AGENT-VISIBLE INPUT",
        f"Publication ID: {publication.get('publication_id')}",
        f"Type: {publication.get('publication_type')}",
        f"Year: {publication.get('year')}",
        f"Title: {_one_line(publication.get('title'))}",
        f"Abstract: {_one_line(publication.get('abstract'))}",
        f"Maximum manager model turns: {maximum_agent_steps or 'unknown'}",
        "Maximum model attempts per comparison: "
        f"{maximum_comparison_attempts or 'unknown'}",
        "",
        "OBSERVABLE AGENT STEPS",
    ]
    action_number = 0
    for event in events:
        details = event.get("details") or {}
        event_type = event.get("event_type")
        if event_type == "input_received":
            continue
        action_number += 1
        actor = str(event.get("actor") or "unknown")
        if event_type == "tool_execution":
            tool = str(details.get("tool") or "unknown_tool")
            arguments = details.get("arguments") or {}
            diagnostics = details.get("diagnostics") or {}
            rationale = _one_line(arguments.get("rationale"))
            result = details.get("result")
            lines.extend(
                [
                    "",
                    f"Step {action_number}: {tool}",
                    f"Actor: {actor}",
                    f"AI rationale: {rationale or '[not provided]'}",
                ]
            )
            if "page" in diagnostics:
                lines.append(
                    "Pagination: "
                    f"page={diagnostics.get('page')} "
                    f"page_size={diagnostics.get('page_size')} "
                    f"ranks={diagnostics.get('rank_start') or 'none'}-"
                    f"{diagnostics.get('rank_end') or 'none'} "
                    f"next_page={diagnostics.get('next_page') or 'none'}"
                )
                if diagnostics.get("error"):
                    lines.append(
                        "Pagination notice: " + _one_line(diagnostics.get("error"))
                    )
            if isinstance(result, list):
                lines.append(f"Result: {len(result)} candidate studies returned")
                for candidate in result[:5]:
                    lines.append(
                        "  - "
                        f"{candidate.get('study_id')} rank={candidate.get('rank')} "
                        f"route={candidate.get('retrieval_route') or 'unknown'} "
                        f"score={candidate.get('score')}"
                    )
                    for hit in candidate.get("publication_hits") or []:
                        lines.append(
                            "      publication: "
                            f"{hit.get('publication_id')} "
                            f"type={hit.get('publication_type') or 'unknown'} "
                            f"score={hit.get('score')}"
                        )
                        lines.append(
                            "        title: "
                            f"{_one_line(hit.get('title')) or 'none'}"
                        )
                        if hit.get("abstract"):
                            lines.append(
                                "        abstract excerpt: "
                                f"{_excerpt(hit.get('abstract'))}"
                            )
                    for match in candidate.get("exact_identifier_matches") or []:
                        lines.append(
                            "      exact identifier: "
                            f"{match.get('identifier_type')}="
                            f"{match.get('normalized_value')} "
                            f"status={match.get('ambiguity')} "
                            f"matching_studies={match.get('matching_study_count')}"
                        )
                if len(result) > 5:
                    lines.append(f"  ... {len(result) - 5} additional candidates omitted")
            elif isinstance(result, dict):
                if result.get("error"):
                    lines.append(f"Result error: {_one_line(result.get('error'))}")
                    if result.get("error_type"):
                        lines.append(
                            "Error type: " + _one_line(result.get("error_type"))
                        )
                    if result.get("attempt_count") is not None:
                        lines.append(
                            "Comparison attempts: "
                            f"{result.get('attempt_count')}/"
                            f"{result.get('maximum_attempts') or 'unknown'}"
                        )
                elif tool == "get_candidate_study":
                    lines.append(
                        "Result: "
                        f"{result.get('publication_count_available', 0)} publications "
                        f"returned for {result.get('study_id')}"
                    )
                    lines.append(
                        "Study names: "
                        + (", ".join(result.get("study_names") or []) or "none")
                    )
                    lines.append(
                        "Categories: "
                        + (", ".join(result.get("category_ids") or []) or "none")
                    )
                    lines.append(
                        "Study registration IDs: "
                        + (
                            ", ".join(result.get("trial_registration_ids") or [])
                            or "none"
                        )
                    )
                    for review in result.get("source_reviews") or []:
                        lines.append(
                            "  - source review: "
                            f"{_one_line(review.get('review_title'))} "
                            f"[{review.get('review_doi') or 'no DOI'}]"
                        )
                    for dimension, values in (
                        result.get("characteristics") or {}
                    ).items():
                        if values:
                            lines.append(
                                f"  - {dimension}: "
                                + " | ".join(_one_line(value) for value in values)
                            )
                    lines.append("Visible linked publications:")
                    for candidate_publication in result.get("publications") or []:
                        lines.extend(_publication_lines(candidate_publication, indent="  "))
                elif tool == "compare_candidate_studies":
                    lines.append(
                        f"Verifier best study: {result.get('best_study_id') or 'none'}"
                    )
                    lines.append(
                        "Compatible studies: "
                        + (", ".join(result.get("compatible_study_ids") or []) or "none")
                    )
                    lines.append(
                        "Contradictory studies: "
                        + (
                            ", ".join(result.get("contradictory_study_ids") or [])
                            or "none"
                        )
                    )
                    for evidence in result.get("evidence") or []:
                        lines.append(f"  - overall evidence: {_one_line(evidence)}")
                    for assessment in result.get("dimension_assessments") or []:
                        evidence = "; ".join(
                            _one_line(value) for value in assessment.get("evidence") or []
                        )
                        lines.append(
                            "  - "
                            f"{assessment.get('study_id')} / {assessment.get('dimension')}: "
                            f"{assessment.get('judgment')}"
                            + (f"; {evidence}" if evidence else "")
                        )
                        cited = assessment.get("evidence_publication_ids") or []
                        if cited:
                            lines.append(
                                "      evidence publications: " + ", ".join(cited)
                            )
                elif tool == "check_evidence_coverage":
                    lines.append(
                        "Coverage sufficient for create_new: "
                        f"{result.get('sufficient_for_create_new')}"
                    )
                    missing = result.get("missing_requirements") or []
                    lines.append(
                        "Missing requirements: " + (", ".join(missing) if missing else "none")
                    )
                    lines.append(
                        "Routes attempted: "
                        + (", ".join(result.get("routes_attempted") or []) or "none")
                    )
                    lines.append(
                        "Candidate evidence: "
                        f"disclosed={result.get('candidate_studies_disclosed', 0)}, "
                        f"inspected={result.get('candidate_studies_inspected', 0)}, "
                        f"compared={result.get('candidate_studies_compared', 0)}, "
                        f"maximum_search_depth={result.get('maximum_search_depth', 0)}"
                    )
                    for check, passed in sorted((result.get("checks") or {}).items()):
                        lines.append(f"  - {check}: {passed}")
                elif tool == "read_full_text_evidence":
                    lines.append(
                        f"Full-text status: {result.get('status')}; "
                        f"snippets={len(result.get('snippets') or [])}"
                    )
                    if result.get("failure_reason"):
                        lines.append(f"Failure reason: {result['failure_reason']}")
                    if result.get("pages_examined") is not None:
                        lines.append(f"Pages examined: {result['pages_examined']}")
                    for snippet in result.get("snippets") or []:
                        lines.append(
                            "  - page "
                            f"{snippet.get('page_number')}; terms="
                            f"{', '.join(snippet.get('matched_terms') or [])}"
                        )
                        lines.append(f"    Excerpt: {_one_line(snippet.get('excerpt'))}")
        elif event_type == "comparison_started":
            lines.extend(
                [
                    "",
                    f"Step {action_number}: comparison_started",
                    f"Actor: {actor}",
                    "Candidate studies: "
                    + (
                        ", ".join((details.get("arguments") or {}).get("study_ids") or [])
                        or "none"
                    ),
                    "AI rationale: "
                    + (
                        _one_line((details.get("arguments") or {}).get("rationale"))
                        or "[not provided]"
                    ),
                    "Maximum model attempts: "
                    + str(details.get("maximum_model_attempts") or "unknown"),
                ]
            )
            compaction = details.get("model_input_compaction")
            if compaction:
                lines.append(
                    "Input compaction: "
                    f"estimated tokens {compaction.get('estimated_tokens_before')} -> "
                    f"{compaction.get('estimated_tokens_after')}"
                )
        elif event_type == "model_attempt" and actor == "comparison_subagent":
            lines.extend(
                [
                    "",
                    f"Step {action_number}: comparison_model_attempt",
                    f"Actor: {actor}",
                    "Attempt: "
                    f"{details.get('attempt')}/{details.get('maximum_attempts')}",
                    f"Status: {details.get('status') or 'unknown'}",
                    f"Finish reason: {details.get('finish_reason') or 'unknown'}",
                    "Token usage: "
                    + json.dumps(
                        details.get("token_usage") or {},
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                ]
            )
            raw_calls = details.get("raw_tool_calls") or []
            emitted_calls = raw_calls or details.get("structured_output_calls") or []
            if emitted_calls:
                lines.append(
                    "Emitted structured-output call: "
                    + _excerpt(
                        json.dumps(emitted_calls, ensure_ascii=False, sort_keys=True),
                        limit=2000,
                    )
                )
            if details.get("validation_error"):
                lines.append(
                    "Validation feedback: "
                    + _excerpt(details.get("validation_error"), limit=2000)
                )
            if details.get("content_json_normalized"):
                lines.append(
                    "Structured output: validated from JSON in model content"
                )
            elif details.get("content_normalization_error"):
                lines.append(
                    "Content normalization error: "
                    + _excerpt(details.get("content_normalization_error"), limit=2000)
                )
            if details.get("error"):
                lines.append("Model error: " + _one_line(details.get("error")))
        elif event_type == "structured_output_normalization":
            lines.extend(
                [
                    "",
                    f"Step {action_number}: structured_output_normalization",
                    f"Actor: {actor}",
                    f"Target schema: {details.get('target_schema') or 'unknown'}",
                    f"Source: {details.get('source') or 'unknown'}",
                    f"Comparison attempt: {details.get('attempt') or 'unknown'}",
                ]
            )
        elif event_type == "final_decision":
            recorded = details.get("decision") or decision or {}
            lines.extend(
                [
                    "",
                    f"Step {action_number}: final_decision",
                    f"Actor: {actor}",
                    "AI rationale codes: "
                    + (", ".join(recorded.get("reason_codes") or []) or "[not provided]"),
                    "Evidence publications: "
                    + (", ".join(recorded.get("evidence_publication_ids") or []) or "none"),
                    f"Decision: {recorded.get('decision')}",
                    f"Matched study: {recorded.get('matched_study_id') or 'none'}",
                ]
            )
        elif event_type == "run_failed":
            lines.extend(
                [
                    "",
                    f"Step {action_number}: run_failed",
                    f"Error: {_one_line(details.get('error'))}",
                ]
            )

    lines.extend(
        [
            "",
            "EVALUATION LABEL (NOT SHOWN TO THE AGENT)",
            f"Expected decision: {query.get('expected_decision')}",
            f"Expected study: {query.get('expected_study_id') or 'none'}",
            f"Prediction correct: {_decision_is_correct(query, decision)}",
            "",
            "TOOL USAGE",
            f"Total candidate searches: {(prediction.get('tool_usage') or {}).get('search_calls', 0)}",
            "Calls by route: "
            + str((prediction.get("tool_usage") or {}).get("search_route_calls") or {}),
            f"Candidate detail calls: {(prediction.get('tool_usage') or {}).get('candidate_detail_calls', 0)}",
            f"Comparison calls: {(prediction.get('tool_usage') or {}).get('comparison_agent_calls', 0)}",
            f"Comparison model attempts: {(prediction.get('tool_usage') or {}).get('comparison_model_attempts', 0)}",
            f"Unavailable comparisons: {(prediction.get('tool_usage') or {}).get('comparison_agent_failures', 0)}",
            f"Comparison retry exhaustions: {(prediction.get('tool_usage') or {}).get('comparison_retry_exhaustions', 0)}",
            f"Evidence coverage calls: {(prediction.get('tool_usage') or {}).get('evidence_coverage_calls', 0)}",
            f"Full-text calls: {(prediction.get('tool_usage') or {}).get('full_text_calls', 0)}",
            "",
            "PROVENANCE NOTE",
            "This report contains explicit action rationales, tool inputs and outputs, and structured evidence.",
            "Hidden chain-of-thought is not available and is not represented as provenance.",
            "",
        ]
    )
    return "\n".join(lines)


def write_rationale_reports(
    run_dir: Path,
    *,
    queries: Sequence[dict[str, Any]],
    predictions: Sequence[dict[str, Any]],
    traces: Sequence[dict[str, Any]],
    publications: dict[str, dict[str, Any]],
) -> list[Path]:
    query_by_id = {str(row["query_id"]): row for row in queries}
    trace_by_id = {str(row["query_id"]): row for row in traces}
    output_dir = run_dir / "rationales"
    paths: list[Path] = []
    for prediction in sorted(predictions, key=lambda row: str(row["query_id"])):
        query_id = str(prediction["query_id"])
        query = query_by_id[query_id]
        trace = trace_by_id[query_id]
        publication = publications[str(query["query_publication_id"])]
        path = output_dir / _filename(query_id)
        write_text(
            path,
            render_rationale_report(
                run_id=run_dir.name,
                query=query,
                prediction=prediction,
                trace=trace,
                publication=publication,
            ),
        )
        paths.append(path)
    return paths
