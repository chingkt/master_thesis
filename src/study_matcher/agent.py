from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError

from .config import MatcherConfig
from .models import CandidateComparison, MatchDecision
from .vector_store import StudyVectorStore


MANAGER_PROMPT = """You assign an incoming biomedical publication to an existing study or propose a new study.
You initially receive only the publication. You are free to search for similar studies, inspect discovered
candidate studies, ask the comparison specialist, or return a decision immediately. Never invent a study ID:
a matched study must have been returned by a tool. Prefer create_new when available evidence is insufficient.
Use concise reason codes and cite only publication IDs visible in the input or tool results.
For every tool call, provide a concise one-sentence rationale describing the evidence you intend to obtain or
check. This rationale is an auditable action justification, not hidden chain-of-thought.
"""

COMPARISON_PROMPT = """Compare one biomedical publication with candidate studies represented by their other
publications. Focus on population, interventions, comparators, outcomes, design, sample size, authors, dates,
and trial identifiers. Return structured evidence; do not force a match when evidence conflicts.
"""

TRACE_SCHEMA_VERSION = "2.2"
MANAGER_PROMPT_VERSION = "3"
COMPARISON_PROMPT_VERSION = "1"


def create_chat_model(config: MatcherConfig) -> BaseChatModel:
    if not config.agent.provider or not config.agent.model:
        raise ValueError("MATCHER_LLM_PROVIDER and MATCHER_LLM_MODEL must be configured")
    provider_options: dict[str, Any] = {}
    if config.agent.provider.casefold() == "openai":
        # Current OpenAI reasoning models require the Responses API when used
        # with function tools. Other LangChain providers receive no OpenAI-only
        # transport option.
        provider_options["use_responses_api"] = True
    return init_chat_model(
        config.agent.model,
        model_provider=config.agent.provider,
        timeout=config.agent.timeout_seconds,
        max_retries=config.agent.max_retries,
        **provider_options,
    )


def agent_publication(profile: dict[str, Any]) -> dict[str, Any]:
    allowed = (
        "publication_id",
        "publication_type",
        "pmid",
        "title",
        "abstract",
        "authors",
        "doi",
        "journal",
        "year",
        "mesh_terms",
        "registration_ids",
        "local_pdf",
        "trial_registration_id",
        "registries",
        "who_fields",
    )
    return {key: profile.get(key) for key in allowed if profile.get(key) is not None}


@dataclass
class QueryTrace:
    discovered_study_ids: set[str] = field(default_factory=set)
    discovered_publication_ids: set[str] = field(default_factory=set)
    search_calls: int = 0
    candidate_detail_calls: int = 0
    comparison_agent_calls: int = 0
    search_results: list[dict[str, Any]] = field(default_factory=list)
    subagent_token_usage: dict[str, int] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)

    def record(
        self,
        *,
        actor: str,
        event_type: str,
        details: dict[str, Any],
    ) -> None:
        self.events.append(
            {
                "sequence": len(self.events) + 1,
                "actor": actor,
                "event_type": event_type,
                "details": details,
            }
        )


def _usage_from_messages(messages: list[Any]) -> dict[str, int]:
    totals = {
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "reasoning_output_tokens": 0,
        "total_tokens": 0,
    }
    for message in messages:
        usage = getattr(message, "usage_metadata", None) or {}
        totals["input_tokens"] += int(usage.get("input_tokens") or 0)
        totals["output_tokens"] += int(usage.get("output_tokens") or 0)
        totals["total_tokens"] += int(usage.get("total_tokens") or 0)
        input_details = usage.get("input_token_details") or {}
        output_details = usage.get("output_token_details") or {}
        totals["cached_input_tokens"] += int(
            input_details.get("cache_read")
            or input_details.get("cached_tokens")
            or 0
        )
        totals["reasoning_output_tokens"] += int(
            output_details.get("reasoning")
            or output_details.get("reasoning_tokens")
            or 0
        )
    return totals


def _combine_usage(*items: dict[str, int]) -> dict[str, int]:
    keys = {key for item in items for key in item}
    return {key: sum(int(item.get(key) or 0) for item in items) for key in sorted(keys)}


def _observable_model_steps(messages: list[Any]) -> list[dict[str, Any]]:
    """Serialize observable API/tool activity without hidden reasoning content."""
    steps: list[dict[str, Any]] = []
    for message in messages:
        message_type = str(getattr(message, "type", message.__class__.__name__)).casefold()
        if message_type == "ai":
            response_metadata = getattr(message, "response_metadata", None) or {}
            steps.append(
                {
                    "message_type": "model_response",
                    "message_id": getattr(message, "id", None),
                    "model": response_metadata.get("model_name")
                    or response_metadata.get("model"),
                    "provider": response_metadata.get("model_provider"),
                    "finish_reason": response_metadata.get("finish_reason"),
                    "system_fingerprint": response_metadata.get("system_fingerprint"),
                    "usage": _usage_from_messages([message]),
                    "tool_calls": [
                        {
                            "name": call.get("name"),
                            "arguments": call.get("args") or {},
                            "tool_call_id": call.get("id"),
                        }
                        for call in (getattr(message, "tool_calls", None) or [])
                    ],
                }
            )
        elif message_type == "tool":
            steps.append(
                {
                    "message_type": "tool_response",
                    "tool": getattr(message, "name", None),
                    "tool_call_id": getattr(message, "tool_call_id", None),
                    "status": getattr(message, "status", None),
                    "output": getattr(message, "content", None),
                }
            )
    return steps


def run_query(
    config: MatcherConfig,
    query_profile: dict[str, Any],
    study_by_id: dict[str, dict[str, Any]],
    publication_by_id: dict[str, dict[str, Any]],
    vector_store: StudyVectorStore,
    *,
    model: BaseChatModel | None = None,
    manager_prompt: str = MANAGER_PROMPT,
    comparison_prompt: str = COMPARISON_PROMPT,
) -> dict[str, Any]:
    chat_model = model or create_chat_model(config)
    trace = QueryTrace()
    query_view = agent_publication(query_profile)
    trace.record(
        actor="manager",
        event_type="input_received",
        details={"publication": query_view},
    )

    def candidate_payload(study_id: str) -> dict[str, Any]:
        study = study_by_id[study_id]
        publications = []
        for publication_id in study.get("publication_ids") or []:
            if publication_id == query_profile["publication_id"]:
                continue
            profile = publication_by_id.get(str(publication_id))
            if profile:
                publications.append(agent_publication(profile))
                trace.discovered_publication_ids.add(str(publication_id))
        return {
            "study_id": study_id,
            "publication_count_available": len(publications),
            "publications": publications,
        }

    @tool
    def search_similar_studies(
        top_k: int = config.agent.default_top_k,
        rationale: str = "",
    ) -> str:
        """Search the current publication against publication embeddings and return studies grouped by ID."""
        bounded_top_k = max(1, min(int(top_k), config.agent.max_top_k))
        candidates = vector_store.search(query_profile, top_k=bounded_top_k)
        trace.search_calls += 1
        trace.search_results = candidates
        for candidate in candidates:
            trace.discovered_study_ids.add(str(candidate["study_id"]))
            for hit in candidate.get("publication_hits") or []:
                trace.discovered_publication_ids.add(str(hit["publication_id"]))
        trace.record(
            actor="manager",
            event_type="tool_execution",
            details={
                "tool": "search_similar_studies",
                "arguments": {
                    "top_k": bounded_top_k,
                    "rationale": rationale or None,
                },
                "result": candidates,
            },
        )
        return json.dumps(candidates, ensure_ascii=False, sort_keys=True)

    @tool
    def get_candidate_study(study_id: str, rationale: str = "") -> str:
        """Fetch publication details for a study returned by search_similar_studies."""
        if study_id not in trace.discovered_study_ids:
            result = {"error": "study_id was not discovered by a prior tool call"}
            trace.record(
                actor="manager",
                event_type="tool_execution",
                details={
                    "tool": "get_candidate_study",
                    "arguments": {
                        "study_id": study_id,
                        "rationale": rationale or None,
                    },
                    "result": result,
                },
            )
            return json.dumps(result)
        trace.candidate_detail_calls += 1
        result = candidate_payload(study_id)
        trace.record(
            actor="manager",
            event_type="tool_execution",
            details={
                "tool": "get_candidate_study",
                "arguments": {
                    "study_id": study_id,
                    "rationale": rationale or None,
                },
                "result": result,
            },
        )
        return json.dumps(result, ensure_ascii=False, sort_keys=True)

    comparison_agent = create_agent(
        chat_model,
        tools=[],
        system_prompt=comparison_prompt,
        response_format=ToolStrategy(CandidateComparison),
        name="candidate_comparison_specialist",
    )

    @tool
    def compare_candidate_studies(
        study_ids: list[str],
        rationale: str = "",
    ) -> str:
        """Ask a specialist to compare the current publication with previously discovered candidate studies."""
        unique_ids = list(dict.fromkeys(str(value) for value in study_ids))[:5]
        invalid = [value for value in unique_ids if value not in trace.discovered_study_ids]
        if invalid:
            error_result = {"error": "undiscovered study IDs", "study_ids": invalid}
            trace.record(
                actor="manager",
                event_type="tool_execution",
                details={
                    "tool": "compare_candidate_studies",
                    "arguments": {
                        "study_ids": unique_ids,
                        "rationale": rationale or None,
                    },
                    "result": error_result,
                },
            )
            return json.dumps(error_result)
        trace.comparison_agent_calls += 1
        payload = {
            "query_publication": query_view,
            "candidate_studies": [candidate_payload(value) for value in unique_ids],
        }
        result = comparison_agent.invoke(
            {"messages": [{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]},
            config={"recursion_limit": max(4, config.agent.max_steps)},
        )
        trace.subagent_token_usage = _combine_usage(
            trace.subagent_token_usage,
            _usage_from_messages(result.get("messages") or []),
        )
        response = result.get("structured_response")
        if not isinstance(response, CandidateComparison):
            error_result = {"error": "comparison agent returned no structured response"}
            trace.record(
                actor="comparison_subagent",
                event_type="tool_execution",
                details={
                    "tool": "compare_candidate_studies",
                    "arguments": {
                        "study_ids": unique_ids,
                        "rationale": rationale or None,
                    },
                    "result": error_result,
                    "observable_model_steps": _observable_model_steps(
                        result.get("messages") or []
                    ),
                },
            )
            return json.dumps(error_result)
        comparison_result = response.model_dump(mode="json")
        trace.record(
            actor="comparison_subagent",
            event_type="tool_execution",
            details={
                "tool": "compare_candidate_studies",
                "arguments": {
                    "study_ids": unique_ids,
                    "rationale": rationale or None,
                },
                "result": comparison_result,
                "observable_model_steps": _observable_model_steps(
                    result.get("messages") or []
                ),
            },
        )
        return response.model_dump_json()

    manager = create_agent(
        chat_model,
        tools=[search_similar_studies, get_candidate_study, compare_candidate_studies],
        system_prompt=manager_prompt,
        response_format=ToolStrategy(MatchDecision),
        name="study_matching_manager",
    )
    started = time.monotonic()
    try:
        result = manager.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Incoming publication:\n"
                        + json.dumps(query_view, ensure_ascii=False, sort_keys=True),
                    }
                ]
            },
            config={"recursion_limit": config.agent.max_steps},
        )
        response = result.get("structured_response")
        if not isinstance(response, MatchDecision):
            raise ValueError("Manager returned no structured MatchDecision")
        if (
            response.decision == "match_existing"
            and response.matched_study_id not in trace.discovered_study_ids
        ):
            raise ValueError("Manager selected a study that was not discovered by a tool")
        visible_publications = trace.discovered_publication_ids | {
            str(query_profile["publication_id"])
        }
        if any(value not in visible_publications for value in response.evidence_publication_ids):
            raise ValueError("Manager cited an undiscovered publication")
        status = "completed"
        error = None
        decision = response.model_dump(mode="json")
        messages = result.get("messages") or []
        trace.record(
            actor="manager",
            event_type="final_decision",
            details={"decision": decision},
        )
    except (GraphRecursionError, ValueError) as exc:
        status = "run_failed"
        error = f"{exc.__class__.__name__}: {exc}"
        decision = None
        messages = []
        trace.record(
            actor="manager",
            event_type="run_failed",
            details={"error": error},
        )
    return {
        "status": status,
        "decision": decision,
        "error": error,
        "latency_seconds": round(time.monotonic() - started, 6),
        "tool_usage": {
            "search_calls": trace.search_calls,
            "candidate_detail_calls": trace.candidate_detail_calls,
            "comparison_agent_calls": trace.comparison_agent_calls,
            "terminated_without_search": trace.search_calls == 0,
        },
        "token_usage": _combine_usage(
            _usage_from_messages(messages),
            trace.subagent_token_usage,
        ),
        "search_results": trace.search_results,
        "provenance": {
            "trace_schema_version": TRACE_SCHEMA_VERSION,
            "events": trace.events,
            "manager_observable_model_steps": _observable_model_steps(messages),
            "scope_note": (
                "Records observable inputs, tool calls/results, structured evidence, "
                "and decisions; hidden chain-of-thought is not recorded."
            ),
        },
    }
