from __future__ import annotations

import re
import textwrap
from html import escape
from pathlib import Path
from typing import Any

from .config import MatcherConfig
from .io import read_json, read_jsonl, sha256_file, write_json, write_text
from .runner import resolve_run_dir


WIDTH = 1800
BLUE = "#0065BD"
NAVY = "#003359"
TEAL = "#00778A"
GREEN = "#2E7D32"
RED = "#C4071B"
AMBER = "#A15C00"
INK = "#1A1A1A"
MUTED = "#56616A"
LINE = "#CAD4DB"
PALE_BLUE = "#EAF4FB"
PALE_GREEN = "#EAF5EC"
PALE_RED = "#FCECEF"
PALE_AMBER = "#FFF3DE"


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def _number(value: int | float) -> str:
    if isinstance(value, float) and not value.is_integer():
        return f"{value:,.2f}"
    return f"{int(value):,}"


def _lines(text: Any, width: int, limit: int) -> list[str]:
    normalized = " ".join(str(text or "").split())
    if not normalized:
        return ["Not available"]
    wrapped = textwrap.wrap(normalized, width=width, break_long_words=False)
    if len(wrapped) > limit:
        wrapped = wrapped[:limit]
        wrapped[-1] = wrapped[-1].rstrip(" .") + "..."
    return wrapped


def _text_block(
    svg: list[str],
    text: Any,
    *,
    x: float,
    y: float,
    width: int,
    limit: int,
    css: str,
    line_height: int = 24,
) -> float:
    lines = _lines(text, width, limit)
    for index, line in enumerate(lines):
        svg.append(
            f'<text class="{css}" x="{x}" y="{y + index * line_height}">'
            f"{escape(line)}</text>"
        )
    return y + len(lines) * line_height


def _base_svg(height: int, title: str, description: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(description)}</desc>',
        f'<rect width="{WIDTH}" height="{height}" fill="#FFFFFF"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#1A1A1A}'
        '.title{font-size:40px;font-weight:700;fill:#0065BD}'
        '.subtitle{font-size:20px;fill:#56616A}'
        '.section{font-size:25px;font-weight:700;fill:#003359}'
        '.kpi{font-size:34px;font-weight:700;font-variant-numeric:tabular-nums}'
        '.kpi-label{font-size:17px;font-weight:700;fill:#56616A}'
        '.label{font-size:18px;font-weight:700}'
        '.body{font-size:17px}'
        '.small{font-size:15px;fill:#56616A}'
        '.tiny{font-size:13px;fill:#56616A}'
        '.mono{font-family:Menlo,Consolas,monospace;font-size:14px}'
        '.bar-value{font-size:16px;font-weight:700;font-variant-numeric:tabular-nums}'
        '</style>',
    ]


def _card(svg: list[str], x: int, y: int, width: int, height: int, fill: str) -> None:
    svg.append(
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="7" '
        f'fill="{fill}" stroke="{LINE}" stroke-width="1.5"/>'
    )


def render_metrics_dashboard(
    metrics: dict[str, Any],
    run_manifest: dict[str, Any],
    sample_summary: dict[str, Any],
    output_path: Path,
) -> Path:
    matching = metrics["matching_metrics"]
    retrieval = metrics["retrieval_metrics"]
    tools = metrics["tool_usage"]
    tokens = metrics["token_usage"]
    latency = metrics["latency"]
    cost = metrics["estimated_cost"]
    height = 1120
    svg = _base_svg(
        height,
        "Study matcher evaluation",
        "Accuracy, retrieval, orchestration, latency, token, and cost metrics for the 100-study benchmark.",
    )
    svg.extend(
        [
            '<text class="title" x="60" y="62">Study Matcher Evaluation</text>',
            f'<text class="subtitle" x="60" y="100">Run {escape(str(run_manifest["run_id"]))}  |  '
            f'{escape(str(run_manifest["llm_provider"]))} / {escape(str(run_manifest["llm_model"]))}</text>',
        ]
    )

    kpis = [
        ("Exact outcome accuracy", _pct(float(matching["exact_outcome_accuracy"])), PALE_BLUE, BLUE),
        ("Existing-study accuracy", _pct(float(matching["existing_study_accuracy"])), PALE_GREEN, GREEN),
        ("New-study accuracy", _pct(float(matching["new_study_accuracy"])), PALE_GREEN, GREEN),
        ("Failed runs", _number(matching["failed_prediction_count"]), PALE_RED, RED),
    ]
    for index, (label, value, fill, color) in enumerate(kpis):
        x = 60 + index * 430
        _card(svg, x, 135, 390, 130, fill)
        svg.append(f'<text class="kpi" x="{x + 24}" y="198" fill="{color}">{value}</text>')
        svg.append(f'<text class="kpi-label" x="{x + 24}" y="235">{escape(label)}</text>')

    svg.append('<text class="section" x="60" y="325">Decision Outcomes</text>')
    matrix_x, matrix_y = 60, 355
    _card(svg, matrix_x, matrix_y, 620, 265, "#F8FAFB")
    svg.append('<text class="small" x="250" y="390">Predicted existing study</text>')
    svg.append('<text class="small" x="475" y="390">Predicted new study</text>')
    svg.append('<text class="small" x="82" y="455">Actual existing</text>')
    svg.append('<text class="small" x="82" y="555">Actual new</text>')
    matrix = [
        (220, 410, 190, 80, matching["true_positive"], PALE_GREEN, GREEN),
        (430, 410, 190, 80, matching["false_negative"], PALE_AMBER, AMBER),
        (220, 510, 190, 80, matching["false_positive"], PALE_RED, RED),
        (430, 510, 190, 80, matching["true_negative"], PALE_GREEN, GREEN),
    ]
    for x, y, width, box_height, value, fill, color in matrix:
        svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="{box_height}" rx="5" fill="{fill}"/>')
        svg.append(f'<text class="kpi" x="{x + width / 2}" y="{y + 52}" text-anchor="middle" fill="{color}">{value}</text>')

    svg.append('<text class="section" x="745" y="325">Candidate Retrieval</text>')
    _card(svg, 745, 355, 995, 265, "#F8FAFB")
    recalls = retrieval["candidate_recall"]
    for index, cutoff in enumerate(("1", "5", "10")):
        y = 410 + index * 63
        value = float(recalls[cutoff])
        svg.append(f'<text class="label" x="785" y="{y + 21}">Recall@{cutoff}</text>')
        svg.append(f'<rect x="930" y="{y}" width="650" height="26" rx="4" fill="#E4EAEE"/>')
        svg.append(f'<rect x="930" y="{y}" width="{650 * value:.1f}" height="26" rx="4" fill="{TEAL}"/>')
        svg.append(f'<text class="bar-value" x="1605" y="{y + 20}">{_pct(value)}</text>')
    svg.append(f'<text class="small" x="785" y="596">Mean reciprocal rank: {float(retrieval["mean_reciprocal_rank"]):.3f}</text>')

    svg.append('<text class="section" x="60" y="685">Agent Orchestration</text>')
    orchestration = [
        ("Semantic searches", tools.get("dense_search_calls", 0)),
        ("Lexical searches", tools.get("lexical_search_calls", 0)),
        ("Identifier searches", tools.get("identifier_search_calls", 0)),
        ("Study inspections", tools.get("candidate_detail_calls", 0)),
        ("Comparison calls", tools.get("comparison_agent_calls", 0)),
        ("Immediate decisions", tools.get("terminated_without_search", 0)),
        ("Comparison retry exhaustion", tools.get("comparison_retry_exhaustions", 0)),
        ("Manager step-limit failures", tools.get("manager_step_limit_failures", 0)),
    ]
    for index, (label, value) in enumerate(orchestration):
        x = 60 + index * 210
        _card(svg, x, 715, 190, 105, PALE_BLUE if index < 5 else "#F8FAFB")
        svg.append(f'<text class="kpi" x="{x + 20}" y="765">{_number(value)}</text>')
        _text_block(svg, label, x=x + 20, y=795, width=19, limit=2, css="small", line_height=18)

    svg.append('<text class="section" x="60" y="885">Runtime and API Usage</text>')
    _card(svg, 60, 915, 1680, 150, "#F8FAFB")
    runtime = [
        ("Mean latency", f'{latency["mean_seconds"]:.2f} s'),
        ("P95 latency", f'{latency["p95_seconds"]:.2f} s'),
        ("Input tokens", _number(tokens["input_tokens"])),
        ("Cached input", _number(tokens["cached_input_tokens"])),
        ("Output tokens", _number(tokens["output_tokens"])),
        ("Estimated API cost", f'${cost["estimated_total_cost_usd"]:.4f}'),
    ]
    for index, (label, value) in enumerate(runtime):
        x = 90 + index * 273
        svg.append(f'<text class="label" x="{x}" y="965">{escape(value)}</text>')
        svg.append(f'<text class="small" x="{x}" y="996">{escape(label)}</text>')
    svg.append(
        f'<text class="tiny" x="60" y="1095">Benchmark: {sample_summary["study_count"]} studies, '
        f'{sample_summary["existing_study_query_count"]} existing-study queries, '
        f'{sample_summary["new_study_query_count"]} new-study queries, and '
        f'{sample_summary["publication_count"]} indexed publications.</text>'
    )
    svg.append("</svg>")
    write_text(output_path, "\n".join(svg))
    return output_path


def _outcome_type(query: dict[str, Any], prediction: dict[str, Any]) -> str:
    decision = prediction.get("decision") or {}
    expected_existing = query["expected_decision"] == "match_existing"
    predicted_existing = decision.get("decision") == "match_existing"
    exact = predicted_existing and decision.get("matched_study_id") == query.get("expected_study_id")
    if expected_existing and exact:
        return "correct_existing_match"
    if expected_existing:
        return "existing_study_miss"
    if not predicted_existing:
        return "correct_new_study"
    return "new_study_false_match"


def select_case_queries(
    queries: list[dict[str, Any]], predictions: list[dict[str, Any]]
) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    prediction_by_id = {str(row["query_id"]): row for row in predictions}
    grouped: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for query in queries:
        prediction = prediction_by_id.get(str(query["query_id"]))
        if not prediction or prediction.get("status") != "completed":
            continue
        grouped.setdefault(_outcome_type(query, prediction), []).append((query, prediction))

    order = ("correct_existing_match", "existing_study_miss", "correct_new_study")
    selected: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for case_type in order:
        candidates = grouped.get(case_type) or []
        if not candidates:
            continue
        candidates.sort(
            key=lambda item: (
                not bool(item[0].get("has_who_evidence")),
                int((item[1].get("tool_usage") or {}).get("comparison_agent_calls") or 0) == 0,
                str(item[0]["query_id"]),
            )
        )
        query, prediction = candidates[0]
        selected.append((case_type, query, prediction))
    if not selected:
        raise ValueError("Completed run does not contain a visualizable evaluation case")
    return selected


def _case_label(case_type: str) -> tuple[str, str, str]:
    return {
        "correct_existing_match": ("Correct existing-study match", GREEN, PALE_GREEN),
        "existing_study_miss": ("Existing study missed", AMBER, PALE_AMBER),
        "correct_new_study": ("Correct new-study decision", BLUE, PALE_BLUE),
    }[case_type]


def _publication_heading(publication: dict[str, Any]) -> str:
    year = publication.get("year") or "year unknown"
    return f'{publication.get("publication_id")}  |  {year}'


def _excerpt(value: Any, *, limit: int = 600) -> str | None:
    text = " ".join(str(value or "").split())
    if not text:
        return None
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _brief_publication(publication: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "publication_id": publication.get("publication_id"),
        "publication_type": publication.get("publication_type"),
        "title": publication.get("title"),
        "year": publication.get("year"),
    }
    for key in ("journal", "doi", "authors", "registration_ids", "registries"):
        value = publication.get(key)
        if value:
            result[key] = value
    abstract = _excerpt(publication.get("abstract"))
    if abstract:
        result["abstract_excerpt"] = abstract
    who_fields = publication.get("who_fields") or {}
    if who_fields:
        result["registry_record_fields"] = {
            key: who_fields[key]
            for key in (
                "public_title",
                "scientific_title",
                "study_type",
                "study_design",
                "interventions",
                "primary_outcomes",
                "secondary_outcomes",
                "target_sample_size",
                "age_minimum",
                "age_maximum",
                "gender",
                "countries",
            )
            if who_fields.get(key)
        }
    return result


def _brief_study(
    study: dict[str, Any] | None,
    publication_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    if not study:
        return None
    publication_ids = [str(value) for value in study.get("publication_ids") or []]
    return {
        "study_id": study.get("study_id"),
        "category_ids": list(study.get("category_ids") or []),
        "publication_count": study.get("publication_count", len(publication_ids)),
        "publications": [
            _brief_publication(publication_by_id[publication_id])
            for publication_id in publication_ids
            if publication_id in publication_by_id
        ],
    }


def _observable_model_step(step: dict[str, Any]) -> dict[str, Any]:
    result = {
        key: step[key]
        for key in (
            "message_type",
            "message_id",
            "provider",
            "model",
            "finish_reason",
            "tool",
            "tool_call_id",
            "status",
            "tool_calls",
            "usage",
        )
        if step.get(key) is not None
    }
    if step.get("message_type") == "tool_response":
        result["result_recorded_in_event"] = True
    return result


def build_case_inspection(
    *,
    run_id: str,
    case_number: int,
    case_type: str,
    query: dict[str, Any],
    prediction: dict[str, Any],
    trace: dict[str, Any],
    publication_by_id: dict[str, dict[str, Any]],
    study_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build a readable projection of the authoritative observable event ledger."""
    provenance = trace.get("provenance") or {}
    steps: list[dict[str, Any]] = []
    retrieved_candidate_by_id: dict[str, dict[str, Any]] = {}
    for event in provenance.get("events") or []:
        details = event.get("details") or {}
        action = event.get("event_type")
        step: dict[str, Any] = {
            "sequence": event.get("sequence"),
            "actor": event.get("actor"),
            "event_type": event.get("event_type"),
        }
        if action == "input_received":
            publication = details.get("publication") or {}
            step.update(
                {
                    "action": "receive_query_publication",
                    "summary": "The manager received only the query publication record.",
                    "publication": _brief_publication(publication),
                    "maximum_agent_steps": details.get("maximum_agent_steps"),
                    "maximum_search_depth_per_route": details.get(
                        "maximum_search_depth_per_route"
                    ),
                    "reasoning": {
                        "status": "recorded_workflow_rationale",
                        "statement": (
                            "The matching protocol starts from the publication alone so "
                            "the manager cannot use the benchmark study label as evidence."
                        ),
                        "source": "manager input contract",
                    },
                }
            )
        elif action == "tool_execution":
            tool = str(details.get("tool") or "unknown_tool")
            step["action"] = tool
            step["arguments"] = details.get("arguments") or {}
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
                candidates: list[dict[str, Any]] = []
                for candidate in details.get("result") or []:
                    hits: list[dict[str, Any]] = []
                    for hit in candidate.get("publication_hits") or []:
                        publication_id = str(hit.get("publication_id") or "")
                        hit_row = dict(hit)
                        publication = publication_by_id.get(publication_id)
                        if publication:
                            hit_row["publication"] = _brief_publication(publication)
                        hits.append(hit_row)
                    candidates.append(
                        {
                            "rank": candidate.get("rank"),
                            "study_id": candidate.get("study_id"),
                            "score": candidate.get("score"),
                            "retrieval_routes": candidate.get("retrieval_routes") or [],
                            "exact_identifier_matches": candidate.get(
                                "exact_identifier_matches"
                            )
                            or [],
                            "publication_hits": hits,
                        }
                    )
                route = (details.get("diagnostics") or {}).get("route")
                diagnostics = details.get("diagnostics") or {}
                route_label = route or "hybrid"
                page = int(diagnostics.get("page") or 1)
                step["summary"] = (
                    f"The {route_label} search page {page} returned {len(candidates)} "
                    "candidate study groups after excluding the query publication."
                )
                step["pagination"] = {
                    key: diagnostics.get(key)
                    for key in (
                        "page",
                        "page_size",
                        "rank_start",
                        "rank_end",
                        "has_more",
                        "next_page",
                        "already_returned",
                        "error",
                    )
                    if key in diagnostics
                }
                step["candidate_studies"] = candidates
                retrieved_candidate_by_id.update(
                    {
                        str(candidate["study_id"]): candidate
                        for candidate in candidates
                        if candidate.get("study_id")
                    }
                )
                supplied_rationale = step["arguments"].get("rationale")
                step["reasoning"] = {
                    "status": (
                        "recorded_manager_rationale"
                        if supplied_rationale
                        else "audit_interpretation"
                    ),
                    "statement": supplied_rationale
                    or (
                        "The search call shows that the manager chose to gather evidence "
                        "for possible existing studies instead of deciding immediately."
                    ),
                    "observable_basis": {
                        "requested_top_k": step["arguments"].get("top_k"),
                        "returned_candidate_count": len(candidates),
                        "query_publication_excluded": True,
                    },
                }
                if not supplied_rationale:
                    step["reasoning"]["limitation"] = (
                        "The model did not emit an explicit reason for initiating search; "
                        "the statement is inferred from the observable tool choice."
                    )
            elif tool == "get_candidate_study":
                result = details.get("result") or {}
                publications = [
                    _brief_publication(publication)
                    for publication in result.get("publications") or []
                ]
                step["summary"] = (
                    f"The manager inspected {result.get('study_id')} and received "
                    f"{len(publications)} available publications."
                )
                step["candidate_study"] = {
                    "study_id": result.get("study_id"),
                    "study_names": result.get("study_names") or [],
                    "category_ids": result.get("category_ids") or [],
                    "trial_registration_ids": result.get("trial_registration_ids")
                    or [],
                    "source_reviews": result.get("source_reviews") or [],
                    "characteristics": result.get("characteristics") or {},
                    "publication_count_available": result.get(
                        "publication_count_available", len(publications)
                    ),
                    "publications": publications,
                }
                candidate = retrieved_candidate_by_id.get(str(result.get("study_id"))) or {}
                supplied_rationale = step["arguments"].get("rationale")
                step["reasoning"] = {
                    "status": (
                        "recorded_manager_rationale"
                        if supplied_rationale
                        else "not_recorded"
                    ),
                    "statement": supplied_rationale
                    or (
                        "The manager requested the candidate's publication details before "
                        "making a match decision. Its exact reason for choosing this candidate "
                        "rather than another retrieved candidate was not emitted."
                    ),
                    "observable_basis": {
                        "retrieval_rank": candidate.get("rank"),
                        "retrieval_score": candidate.get("score"),
                        "publication_count_returned": len(publications),
                    },
                }
            elif tool == "compare_candidate_studies":
                comparison = details.get("result") or {}
                supplied_rationale = step["arguments"].get("rationale")
                step["summary"] = (
                    "The evidence verifier evaluated the requested candidates and "
                    f"selected {comparison.get('best_study_id')}."
                )
                step["comparison_result"] = comparison
                step["observable_model_steps"] = [
                    _observable_model_step(model_step)
                    for model_step in details.get("observable_model_steps") or []
                ]
                step["reasoning"] = {
                    "status": (
                        "recorded_manager_rationale_and_structured_evidence"
                        if supplied_rationale
                        else "recorded_structured_evidence"
                    ),
                    "statement": supplied_rationale
                    or (
                        f"The comparison subagent judged {comparison.get('best_study_id')} "
                        "to be the best compatible candidate."
                    ),
                    "comparison_conclusion": (
                        f"The comparison subagent selected "
                        f"{comparison.get('best_study_id')} as the best compatible candidate."
                    ),
                    "evidence": list(comparison.get("evidence") or []),
                    "compatible_study_ids": list(
                        comparison.get("compatible_study_ids") or []
                    ),
                    "contradictory_study_ids": list(
                        comparison.get("contradictory_study_ids") or []
                    ),
                    "dimension_assessments": list(
                        comparison.get("dimension_assessments") or []
                    ),
                }
            elif tool == "check_evidence_coverage":
                coverage = details.get("result") or {}
                step["summary"] = (
                    "The manager audited whether retrieval and candidate verification "
                    "were sufficient before creating a new study."
                )
                step["coverage"] = coverage
                step["reasoning"] = {
                    "status": "deterministic_audit",
                    "statement": step["arguments"].get("rationale")
                    or "The coverage result is calculated from observable prior tool calls.",
                    "missing_requirements": coverage.get("missing_requirements") or [],
                }
            elif tool == "read_full_text_evidence":
                evidence = details.get("result") or {}
                step["summary"] = (
                    f"The manager requested targeted full-text evidence from "
                    f"{evidence.get('publication_id') or step['arguments'].get('publication_id')}; "
                    f"the result status was {evidence.get('status') or 'error'}."
                )
                step["full_text_evidence"] = evidence
                step["reasoning"] = {
                    "status": "recorded_manager_rationale",
                    "statement": step["arguments"].get("rationale")
                    or "No explicit full-text rationale was recorded.",
                    "question": step["arguments"].get("question"),
                }
            else:
                step["summary"] = f"The manager executed {tool}."
                step["result"] = details.get("result")
                step["reasoning"] = {
                    "status": "not_recorded",
                    "statement": "No explicit rationale was recorded for this tool call.",
                }
        elif action == "final_decision":
            decision = details.get("decision") or {}
            step.update(
                {
                    "action": "return_structured_decision",
                    "summary": f"The manager returned {decision.get('decision')}.",
                    "decision": decision,
                    "reasoning": {
                        "status": "recorded_structured_decision",
                        "statement": (
                            "The manager selected the existing study based on the recorded "
                            "reason codes and cited publication evidence."
                            if decision.get("decision") == "match_existing"
                            else (
                                "The manager proposed a new study based on the recorded "
                                "reason codes and cited publication evidence."
                            )
                        ),
                        "reason_codes": list(decision.get("reason_codes") or []),
                        "evidence_publication_ids": list(
                            decision.get("evidence_publication_ids") or []
                        ),
                    },
                }
            )
        else:
            step.update(
                {
                    "action": str(action),
                    "details": details,
                    "reasoning": {
                        "status": "not_recorded",
                        "statement": "No explicit rationale was recorded for this event.",
                    },
                }
            )
        steps.append(step)

    decision = prediction.get("decision") or {}
    expected_study_id = query.get("expected_study_id")
    expected_decision = query.get("expected_decision")
    correct = decision.get("decision") == expected_decision
    if expected_decision == "match_existing":
        correct = correct and decision.get("matched_study_id") == expected_study_id
    return {
        "schema_version": "study-matcher-case-inspection-v1",
        "run_id": run_id,
        "case_number": case_number,
        "case_type": case_type,
        "query_id": query.get("query_id"),
        "query_publication": _brief_publication(
            publication_by_id[str(query["query_publication_id"])]
        ),
        "steps": steps,
        "outcome": {
            "correct": correct,
            "decision": decision,
            "case_type": _outcome_type(query, prediction),
        },
        "evaluation_ground_truth_not_seen_by_agent": {
            "expected_decision": expected_decision,
            "expected_study_id": expected_study_id,
            "source_study": _brief_study(
                study_by_id.get(str(query.get("source_study_id"))),
                publication_by_id,
            ),
        },
        "runtime": {
            "latency_seconds": prediction.get("latency_seconds"),
            "tool_usage": prediction.get("tool_usage") or {},
            "token_usage": prediction.get("token_usage") or {},
        },
        "provenance": {
            "trace_schema_version": provenance.get("trace_schema_version"),
            "scope_note": provenance.get("scope_note"),
            "hidden_chain_of_thought_recorded": False,
            "authoritative_source_files": {
                "trace": "traces.jsonl",
                "prediction": "predictions.jsonl",
                "run_manifest": "provenance_manifest.json",
            },
        },
    }


def _study_publication_lines(
    study: dict[str, Any] | None,
    publication_by_id: dict[str, dict[str, Any]],
    *,
    limit: int = 4,
) -> list[str]:
    if not study:
        return ["Study profile unavailable"]
    rows: list[str] = []
    ids = list(study.get("publication_ids") or [])
    for publication_id in ids[:limit]:
        publication = publication_by_id.get(str(publication_id)) or {}
        title = " ".join(str(publication.get("title") or "Untitled record").split())
        rows.append(
            f'{publication_id} ({publication.get("year") or "unknown"}): {title}'
        )
    if len(ids) > limit:
        rows.append(f"+ {len(ids) - limit} additional linked publications")
    return rows


def _trace_steps(trace: dict[str, Any], prediction: dict[str, Any]) -> list[str]:
    provenance = trace.get("provenance") or {}
    events = provenance.get("events") or []
    steps: list[str] = []
    if events:
        steps.append("Manager received the publication record")
        search_event = next(
            (
                event
                for event in events
                if (event.get("details") or {}).get("tool")
                in {
                    "search_semantic_candidates",
                    "search_lexical_candidates",
                    "search_identifier_candidates",
                    "search_candidate_studies",
                    "search_similar_studies",
                }
            ),
            None,
        )
        if search_event:
            result = (search_event.get("details") or {}).get("result") or []
            tool = (search_event.get("details") or {}).get("tool") or "candidate"
            steps.append(f"{tool} returned {len(result)} grouped studies")
        detail_events = [
            event
            for event in events
            if (event.get("details") or {}).get("tool") == "get_candidate_study"
        ]
        if detail_events:
            steps.append(
                f"Manager inspected {len(detail_events)} candidate studies"
            )
        comparison_event = next(
            (
                event
                for event in events
                if (event.get("details") or {}).get("tool")
                == "compare_candidate_studies"
            ),
            None,
        )
        if comparison_event:
            result = (comparison_event.get("details") or {}).get("result") or {}
            if result.get("error"):
                steps.append(
                    "Comparison subagent unavailable: "
                    f'{result.get("error_type") or result.get("error")}'
                )
            else:
                steps.append("Comparison subagent assessed candidates")
        final_event = next(
            (
                event
                for event in reversed(events)
                if event.get("event_type") == "final_decision"
            ),
            None,
        )
        if final_event:
            decision = (final_event.get("details") or {}).get("decision") or {}
            steps.append(f'Final decision: {decision.get("decision")}')
    if steps:
        return steps
    usage = prediction.get("tool_usage") or {}
    return [
        "Manager received the publication record",
        f'Candidate search calls: {usage.get("search_calls", 0)}',
        f'Candidate inspections: {usage.get("candidate_detail_calls", 0)}',
        f'Comparison subagent calls: {usage.get("comparison_agent_calls", 0)}',
        f'Final decision: {(prediction.get("decision") or {}).get("decision")}',
    ]


def render_case_diagram(
    *,
    case_type: str,
    query: dict[str, Any],
    prediction: dict[str, Any],
    trace: dict[str, Any],
    inspection: dict[str, Any],
    publication_by_id: dict[str, dict[str, Any]],
    study_by_id: dict[str, dict[str, Any]],
    output_path: Path,
) -> Path:
    label, color, pale = _case_label(case_type)
    query_publication = publication_by_id[str(query["query_publication_id"])]
    decision = prediction.get("decision") or {}
    expected_id = query.get("expected_study_id") or query.get("source_study_id")
    expected_study = study_by_id.get(str(expected_id))
    inspection_steps = list(inspection.get("steps") or [])
    timeline_y = 520
    timeline_row_height = 125
    timeline_height = 80 + len(inspection_steps) * timeline_row_height
    candidates_title_y = timeline_y + timeline_height + 60
    candidates_card_y = candidates_title_y + 60
    evaluation_title_y = candidates_card_y + 320
    evaluation_card_y = evaluation_title_y + 55
    height = evaluation_card_y + 350
    svg = _base_svg(
        height,
        label,
        "Observable agent steps, publication content, retrieved candidates, structured decision, and evaluation ground truth.",
    )
    svg.append(f'<text class="title" x="60" y="62">{escape(label)}</text>')
    svg.append(f'<text class="subtitle" x="60" y="100">{escape(str(query["query_id"]))}</text>')
    svg.append(f'<rect x="1435" y="38" width="305" height="54" rx="27" fill="{pale}"/>')
    svg.append(f'<text class="label" x="1587" y="72" text-anchor="middle" fill="{color}">{escape(label)}</text>')

    _card(svg, 60, 140, 1040, 330, PALE_BLUE)
    svg.append('<text class="section" x="88" y="180">Query Publication</text>')
    svg.append(f'<text class="mono" x="88" y="212">{escape(_publication_heading(query_publication))}</text>')
    y = _text_block(svg, query_publication.get("title"), x=88, y=248, width=49, limit=3, css="label", line_height=23)
    svg.append('<text class="small" x="88" y="330">Abstract excerpt</text>')
    _text_block(svg, query_publication.get("abstract"), x=88, y=356, width=61, limit=5, css="body", line_height=21)

    _card(svg, 1140, 140, 600, 330, pale)
    svg.append('<text class="section" x="1168" y="180">Decision and Evidence</text>')
    svg.append(f'<text class="kpi" x="1168" y="230" fill="{color}">{escape(str(decision.get("decision")))}</text>')
    if decision.get("matched_study_id"):
        svg.append(f'<text class="mono" x="1168" y="275">{escape(str(decision["matched_study_id"]))}</text>')
    reason_codes = ", ".join(str(value) for value in decision.get("reason_codes") or [])
    svg.append('<text class="small" x="1168" y="330">Reason codes</text>')
    _text_block(svg, reason_codes, x=1168, y=355, width=54, limit=3, css="body", line_height=21)
    evidence = ", ".join(str(value) for value in decision.get("evidence_publication_ids") or [])
    svg.append('<text class="small" x="1168" y="430">Evidence publications</text>')
    _text_block(svg, evidence, x=1168, y=452, width=64, limit=1, css="mono", line_height=18)

    _card(svg, 60, timeline_y, 1680, timeline_height, "#F8FAFB")
    svg.append(
        f'<text class="section" x="88" y="{timeline_y + 42}">'
        "Observable Agent Actions and Rationales</text>"
    )
    rationale_labels = {
        "recorded_workflow_rationale": "Workflow rationale",
        "recorded_manager_rationale": "Manager rationale",
        "recorded_structured_evidence": "Comparison evidence",
        "recorded_manager_rationale_and_structured_evidence": (
            "Manager rationale + comparison evidence"
        ),
        "recorded_structured_decision": "Decision evidence",
        "audit_interpretation": "Audit interpretation",
        "not_recorded": "Rationale unavailable",
    }
    for index, step in enumerate(inspection_steps):
        row_y = timeline_y + 78 + index * timeline_row_height
        reasoning = step.get("reasoning") or {}
        action = str(step.get("action") or step.get("event_type") or "event").replace(
            "_", " "
        )
        status = str(reasoning.get("status") or "not_recorded")
        svg.append(f'<circle cx="94" cy="{row_y + 13}" r="18" fill="{BLUE}"/>')
        svg.append(
            f'<text class="small" x="94" y="{row_y + 19}" text-anchor="middle" '
            f'fill="#FFFFFF">{index + 1}</text>'
        )
        _text_block(
            svg,
            action,
            x=130,
            y=row_y + 8,
            width=27,
            limit=2,
            css="label",
            line_height=21,
        )
        svg.append(
            f'<text class="small" x="130" y="{row_y + 62}">'
            f'{escape(str(step.get("actor") or "agent"))}</text>'
        )
        _text_block(
            svg,
            reasoning.get("statement") or "No rationale recorded.",
            x=430,
            y=row_y + 8,
            width=113,
            limit=3,
            css="body",
            line_height=21,
        )
        supporting_text = None
        if reasoning.get("comparison_conclusion"):
            supporting_text = reasoning["comparison_conclusion"]
        elif reasoning.get("reason_codes"):
            supporting_text = "Reason codes: " + ", ".join(reasoning["reason_codes"])
        if supporting_text:
            _text_block(
                svg,
                supporting_text,
                x=430,
                y=row_y + 82,
                width=118,
                limit=1,
                css="small",
                line_height=18,
            )
        svg.append(
            f'<text class="tiny" x="1690" y="{row_y + 16}" text-anchor="end">'
            f'{escape(rationale_labels.get(status, status))}</text>'
        )
        if index < len(inspection_steps) - 1:
            svg.append(
                f'<line x1="88" y1="{row_y + timeline_row_height - 14}" '
                f'x2="1712" y2="{row_y + timeline_row_height - 14}" '
                f'stroke="{LINE}" stroke-width="1"/>'
            )

    svg.append(
        f'<text class="section" x="60" y="{candidates_title_y}">'
        "Top Retrieved Candidate Studies</text>"
    )
    search_results = list(prediction.get("search_results") or [])[:3]
    all_search_results = list(prediction.get("search_results") or [])
    retrieved_expected = next(
        (
            candidate
            for candidate in all_search_results
            if candidate.get("study_id") == expected_id
        ),
        None,
    )
    if query.get("expected_decision") == "match_existing":
        if retrieved_expected:
            retrieval_note = (
                "Evaluation target retrieved at rank "
                f'{retrieved_expected.get("rank")}; it was available to the manager.'
            )
            retrieval_color = GREEN
        else:
            retrieval_note = (
                f"Evaluation target absent from the top {len(all_search_results)}; "
                "the manager could not inspect or select it."
            )
            retrieval_color = RED
    else:
        retrieval_note = "No existing-study target is expected for this query."
        retrieval_color = MUTED
    svg.append(
        f'<text class="body" x="60" y="{candidates_title_y + 32}" '
        f'fill="{retrieval_color}">{escape(retrieval_note)}</text>'
    )
    for index, candidate in enumerate(search_results):
        x = 60 + index * 560
        fill = PALE_GREEN if candidate.get("study_id") == expected_id else "#F8FAFB"
        _card(svg, x, candidates_card_y, 520, 260, fill)
        svg.append(f'<text class="label" x="{x + 24}" y="{candidates_card_y + 40}">Rank {candidate.get("rank")}  |  score {float(candidate.get("score") or 0):.3f}</text>')
        svg.append(f'<text class="mono" x="{x + 24}" y="{candidates_card_y + 70}">{escape(str(candidate.get("study_id")))}</text>')
        tags: list[str] = []
        if candidate.get("study_id") == expected_id:
            tags.append("evaluation ground truth")
        if candidate.get("study_id") == decision.get("matched_study_id"):
            tags.append("manager selection")
        if tags:
            svg.append(f'<text class="small" x="{x + 24}" y="{candidates_card_y + 98}" fill="{GREEN}">{escape("; ".join(tags))}</text>')
        hit = (candidate.get("publication_hits") or [{}])[0]
        publication = publication_by_id.get(str(hit.get("publication_id"))) or {}
        svg.append(f'<text class="small" x="{x + 24}" y="{candidates_card_y + 131}">Top publication: {escape(str(hit.get("publication_id")))}</text>')
        _text_block(svg, publication.get("title") or "WHO registry record", x=x + 24, y=candidates_card_y + 159, width=52, limit=3, css="body", line_height=21)
        study = study_by_id.get(str(candidate.get("study_id"))) or {}
        svg.append(f'<text class="small" x="{x + 24}" y="{candidates_card_y + 235}">{len(study.get("publication_ids") or [])} publications in candidate profile</text>')

    svg.append(f'<text class="section" x="60" y="{evaluation_title_y}">Evaluation Source Study</text>')
    svg.append(f'<text class="small" x="60" y="{evaluation_title_y + 30}">Ground truth shown for audit only; it was not included in the manager input.</text>')
    _card(svg, 60, evaluation_card_y, 1680, 280, "#F8FAFB")
    svg.append(f'<text class="mono" x="88" y="{evaluation_card_y + 40}">{escape(str(expected_id))}</text>')
    categories = ", ".join(str(value) for value in (expected_study or {}).get("category_ids") or [])
    svg.append(f'<text class="small" x="88" y="{evaluation_card_y + 70}">Categories: {escape(categories or "not available")}</text>')
    publication_lines = _study_publication_lines(expected_study, publication_by_id)
    y = evaluation_card_y + 110
    for line in publication_lines:
        y = _text_block(svg, line, x=88, y=y, width=165, limit=2, css="body", line_height=20) + 8
    svg.append(f'<text class="tiny" x="60" y="{height - 30}">Trace schema: {escape(str((trace.get("provenance") or {}).get("trace_schema_version") or "legacy"))}. Rationales are concise observable action justifications; hidden chain-of-thought is not recorded.</text>')
    svg.append("</svg>")
    write_text(output_path, "\n".join(svg))
    return output_path


def generate_run_visualizations(
    config: MatcherConfig, *, run: str = "latest"
) -> dict[str, Any]:
    run_dir = resolve_run_dir(config, run)
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Evaluate the run before visualizing it: {metrics_path}")
    metrics = read_json(metrics_path)
    run_manifest = read_json(run_dir / "run_manifest.json")
    sample_summary = read_json(config.sample_dir / "sample_summary.json")
    queries = list(read_jsonl(config.sample_dir / "benchmark_queries.jsonl"))
    run_query_ids = {
        str(value) for value in run_manifest.get("query_ids") or []
    }
    if run_query_ids:
        queries = [
            query
            for query in queries
            if str(query["query_id"]) in run_query_ids
        ]
    predictions = list(read_jsonl(run_dir / "predictions.jsonl"))
    traces = {str(row["query_id"]): row for row in read_jsonl(run_dir / "traces.jsonl")}
    publication_by_id = {
        str(row["publication_id"]): row
        for row in read_jsonl(config.sample_dir / "publication_profiles.jsonl")
    }
    study_by_id = {
        str(row["study_id"]): row
        for row in read_jsonl(config.sample_dir / "study_profiles.jsonl")
    }
    output_dir = run_dir / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    dashboard_summary = {
        **sample_summary,
        "study_count": len(queries),
        "existing_study_query_count": metrics["matching_metrics"][
            "existing_study_query_count"
        ],
        "new_study_query_count": metrics["matching_metrics"][
            "new_study_query_count"
        ],
    }
    dashboard = render_metrics_dashboard(
        metrics,
        run_manifest,
        dashboard_summary,
        output_dir / "evaluation_metrics.svg",
    )
    selected = select_case_queries(queries, predictions)
    cases: list[dict[str, Any]] = []
    case_number_by_type = {
        "correct_existing_match": 1,
        "existing_study_miss": 2,
        "correct_new_study": 3,
    }
    for case_type, query, prediction in selected:
        index = case_number_by_type[case_type]
        slug = re.sub(r"[^a-z0-9]+", "_", case_type.casefold()).strip("_")
        path = output_dir / f"case_{index:02d}_{slug}.svg"
        inspection_path = output_dir / f"case_{index:02d}_{slug}.json"
        trace = traces[str(query["query_id"])]
        inspection = build_case_inspection(
            run_id=run_dir.name,
            case_number=index,
            case_type=case_type,
            query=query,
            prediction=prediction,
            trace=trace,
            publication_by_id=publication_by_id,
            study_by_id=study_by_id,
        )
        render_case_diagram(
            case_type=case_type,
            query=query,
            prediction=prediction,
            trace=trace,
            inspection=inspection,
            publication_by_id=publication_by_id,
            study_by_id=study_by_id,
            output_path=path,
        )
        write_json(
            inspection_path,
            inspection,
        )
        cases.append(
            {
                "case_type": case_type,
                "query_id": query["query_id"],
                "path": str(path.relative_to(run_dir)),
                "inspection_json": str(inspection_path.relative_to(run_dir)),
            }
        )
    manifest = {
        "run_id": run_dir.name,
        "visualization_source_sha256": sha256_file(Path(__file__).resolve()),
        "metrics_dashboard": str(dashboard.relative_to(run_dir)),
        "case_visualizations": cases,
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest
