from __future__ import annotations

import json
import os
import re
import time
from copy import deepcopy
from difflib import get_close_matches
from dataclasses import dataclass, field
from typing import Annotated, Any

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call, wrap_tool_call
from langchain.agents.structured_output import ToolStrategy
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from openai import APIError
from httpx import TimeoutException
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from .config import MatcherConfig
from .decision_guidelines import append_decision_guidelines, create_guideline_reader
from .evidence import (
    evidence_coverage_report,
    read_full_text_evidence as extract_full_text_evidence,
)
from .models import CandidateComparison, MatchDecision, StudyVerification
from .pairwise_contract import PAIRWISE_PROMPT, PAIRWISE_MANAGER_PROMPT, packet_studies
from .full_text_contract import (MANAGER_FULL_TEXT_GUIDANCE, VERIFIER_FULL_TEXT_GUIDANCE, append_guidance,
    comparison_reads_full_text,
    COMPARISON_READER_SEED, without_legacy_pdf_guidance)
from .io import is_request_timeout, sha256_text
from .vector_store import StudyVectorStore


MANAGER_PROMPT = """BACKGROUND
A biomedical study can produce multiple publications. An incoming publication may belong to an existing study,
or it may be the first publication observed for a study that is not represented yet.

GOAL
Return match_existing with one existing study ID when the incoming publication belongs to that study. Otherwise,
return create_new. Include concise reason codes and the visible publication IDs that support the decision.

TOOLS
You have access to the tools supplied with this request. Their tool and parameter descriptions define the
available evidence and constraints.
"""

MANAGER_ONLY_CONTRACT = """DIRECT STUDY COMPARISON
The comparison subagent is disabled. You are responsible for both finding candidates and verifying study identity.
Use get_candidate_study to inspect the full available evidence for plausible candidates. When several studies
are plausible, inspect and compare several of them before selecting one or creating a new study; do not stop
at the first thematically similar result. Choose search routes and depth according to the evidence.
Compare population, interventions/comparators, design, recruitment context, sample size, dates, authors,
and trial identifiers across the incoming publication and candidate publications. Distinguish positive evidence,
contradictions, and missing information. A possible explanation for a discrepancy is not proof of shared identity.
Shared topic, research group, or research program alone does not establish the same underlying study.
For inconclusive candidates, consider other candidates or further search within the available budget.
Return match_existing/create_new with concise reason codes and visible evidence publication IDs.
"""


def effective_manager_prompt(config: MatcherConfig, prompt: str) -> str:
    if config.agent.comparison_enabled and config.agent.comparison_mode == "pairwise" and prompt == MANAGER_PROMPT:
        prompt = PAIRWISE_MANAGER_PROMPT
    if not config.agent.comparison_enabled and " ".join(MANAGER_ONLY_CONTRACT.split()) not in " ".join(prompt.split()):
        prompt = prompt.rstrip() + "\n\n" + MANAGER_ONLY_CONTRACT
    if getattr(config.evidence, 'full_text_owner', 'manager') == 'comparison':
        prompt = without_legacy_pdf_guidance(prompt)
    elif config.evidence.full_text_enabled:
        prompt = append_guidance(prompt, MANAGER_FULL_TEXT_GUIDANCE)
    return prompt


def effective_comparison_prompt(config: MatcherConfig, prompt: str) -> str:
    if getattr(config.evidence, 'full_text_owner', 'manager') == 'comparison':
        if prompt in {PAIRWISE_PROMPT, COMPARISON_PROMPT}:
            prompt = COMPARISON_READER_SEED
        prompt = without_legacy_pdf_guidance(prompt)
        if "No search, PDF-opening, or OCR tools are available" in prompt:
            raise ValueError("Legacy comparison prompt denies PDF tools; use the comparison-reader seed")
        return prompt
    if config.evidence.full_text_enabled:
        prompt = append_guidance(prompt, VERIFIER_FULL_TEXT_GUIDANCE)
    return prompt


COMPARISON_PROMPT = """Act as a biomedical study-identity evidence verifier. Compare one incoming publication
with candidate studies represented by their other publications and any targeted full-text excerpts. For every
candidate and every dimension supported by available content, return a structured dimension assessment for
population, intervention, comparator, outcomes, design, sample size, authors, dates, trial identifiers, or
full text. Classify each as support, conflict, or unknown and cite visible publication IDs. Missing information
is unknown, not conflict. Year, language, location, publication type, outcome differences, and changing trial
status are not contradictions by themselves. Treat an ambiguous identifier as retrieval evidence, not proof.
Return an overall best candidate only when the combined evidence supports it; do not force a match.
"""

TRACE_SCHEMA_VERSION = "3.7"
MANAGER_PROMPT_VERSION = "7"
COMPARISON_PROMPT_VERSION = "3"
LANGGRAPH_RECURSION_SAFETY_LIMIT = 1000

_CLEARED_TOOL_RESULT = json.dumps(
    {
        "context_compacted": True,
        "message": "Earlier tool result omitted from model context; full result remains in provenance.",
    },
    separators=(",", ":"),
)


class ManagerStepLimitError(RuntimeError):
    pass


class ComparisonAttemptLimitError(RuntimeError):
    pass


class ComparisonStepLimitError(ComparisonAttemptLimitError):
    pass


def _comparison_object_without_schema_metadata(value: Any, schema) -> tuple[Any, list[str]]:
    """Remove only exact copied schema annotations, never task fields or unknown extras.

    Some compatible models copy schema headers alongside a genuine decision.
    Keep validation strict after this transport-only cleanup. A schema without
    decision values, invented fields, and altered annotations must still fail.
    """
    if not isinstance(value, dict):
        return value, []
    definition = schema.model_json_schema()
    removable = [key for key in ('additionalProperties', 'description', 'title', 'type')
                 if key not in schema.model_fields and key in value and key in definition
                 and type(value[key]) is type(definition[key]) and value[key] == definition[key]]
    return {key: item for key, item in value.items() if key not in removable}, removable


def _candidate_comparison_from_content(
    content: Any, schema=CandidateComparison,
) -> tuple[Any | None, str | None]:
    """Validate a JSON object emitted as text by an OpenAI-compatible model."""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "\n".join(
            str(block.get("text") or "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    else:
        return None, "model content was not text"

    decoder = json.JSONDecoder()
    validation_errors: list[tuple[int, str]] = []
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if not isinstance(value, dict):
            continue
        try:
            cleaned, _ = _comparison_object_without_schema_metadata(value, schema)
            return schema.model_validate(cleaned), None
        except ValueError as exc:
            # Prefer the complete decision's error to an incidental nested
            # object, which otherwise hides useful citation/type feedback.
            validation_errors.append((len(set(value) & set(schema.model_fields)), str(exc)))
    if validation_errors:
        return None, max(validation_errors, key=lambda item: item[0])[1]
    return None, "no parseable JSON object was found in model content"


def _compact_json_value(
    value: Any,
    *,
    max_string_chars: int,
    max_list_items: int,
) -> Any:
    if isinstance(value, str):
        if len(value) <= max_string_chars:
            return value
        omitted = len(value) - max_string_chars
        return f"{value[:max_string_chars]} [truncated {omitted} characters]"
    if isinstance(value, list):
        compacted = [
            _compact_json_value(
                item,
                max_string_chars=max_string_chars,
                max_list_items=max_list_items,
            )
            for item in value[:max_list_items]
        ]
        if len(value) > max_list_items:
            compacted.append({"_omitted_items": len(value) - max_list_items})
        return compacted
    if isinstance(value, dict):
        return {
            str(key): _compact_json_value(
                item,
                max_string_chars=max_string_chars,
                max_list_items=max_list_items,
            )
            for key, item in value.items()
        }
    return value


def _compact_tool_content(
    content: Any,
    *,
    max_string_chars: int,
    max_list_items: int,
) -> str:
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False, sort_keys=True)
    try:
        value = json.loads(content)
    except (TypeError, ValueError):
        value = content
    compacted = _compact_json_value(
        value,
        max_string_chars=max_string_chars,
        max_list_items=max_list_items,
    )
    if isinstance(compacted, str):
        return compacted
    return json.dumps(compacted, ensure_ascii=False, sort_keys=True)


def _bounded_model_messages(
    messages: list[Any],
    *,
    trigger_tokens: int,
    keep_tool_results: int,
) -> tuple[list[Any], dict[str, int] | None]:
    before = count_tokens_approximately(messages)
    if before <= trigger_tokens:
        return messages, None

    edited = deepcopy(messages)
    tool_indices = [
        index for index, message in enumerate(edited) if isinstance(message, ToolMessage)
    ]
    compacted_count = 0
    for index in tool_indices:
        message = edited[index]
        edited[index] = message.model_copy(
            update={
                "artifact": None,
                "content": _compact_tool_content(
                    message.content,
                    max_string_chars=800,
                    max_list_items=50,
                ),
            }
        )
        compacted_count += 1

    cleared_count = 0
    after = count_tokens_approximately(edited)
    if after > trigger_tokens and len(tool_indices) > keep_tool_results:
        for index in tool_indices[:-keep_tool_results]:
            message = edited[index]
            edited[index] = message.model_copy(
                update={"artifact": None, "content": _CLEARED_TOOL_RESULT}
            )
            cleared_count += 1
        after = count_tokens_approximately(edited)

    if after > trigger_tokens:
        recent_indices = tool_indices[-keep_tool_results:]
        for index in recent_indices:
            original = messages[index]
            edited[index] = original.model_copy(
                update={
                    "artifact": None,
                    "content": _compact_tool_content(
                        original.content,
                        max_string_chars=300,
                        max_list_items=20,
                    ),
                }
            )
        after = count_tokens_approximately(edited)

    if after > trigger_tokens and tool_indices:
        for index in tool_indices[:-1]:
            message = edited[index]
            if message.content != _CLEARED_TOOL_RESULT:
                cleared_count += 1
            edited[index] = message.model_copy(
                update={"artifact": None, "content": _CLEARED_TOOL_RESULT}
            )
        latest_index = tool_indices[-1]
        latest = messages[latest_index]
        edited[latest_index] = latest.model_copy(
            update={
                "artifact": None,
                "content": _compact_tool_content(
                    latest.content,
                    max_string_chars=160,
                    max_list_items=10,
                ),
            }
        )
        after = count_tokens_approximately(edited)

    return edited, {
        "estimated_tokens_before": before,
        "estimated_tokens_after": after,
        "tool_results_compacted": compacted_count,
        "tool_results_cleared": cleared_count,
    }


class _SequentialToolCallChatOpenAI(ChatOpenAI):
    """OpenAI transport constrained to one tool call per manager turn."""

    strict_tool_calls: bool = False

    def bind_tools(
        self,
        tools: Any,
        *,
        tool_choice: Any = None,
        strict: bool | None = None,
        parallel_tool_calls: bool | None = None,
        response_format: Any = None,
        **kwargs: Any,
    ) -> Any:
        if self.strict_tool_calls:
            tools = [convert_to_openai_tool(deepcopy(item), strict=True) for item in tools]

            def remove_defaults(schema: dict[str, Any]) -> None:
                schema.pop("default", None)
                for child in schema.get("properties", {}).values():
                    remove_defaults(child)
                if isinstance(schema.get("items"), dict):
                    remove_defaults(schema["items"])
                for keyword in ("anyOf", "allOf", "oneOf"):
                    for child in schema.get(keyword, []):
                        remove_defaults(child)

            for item in tools:
                remove_defaults(item["function"]["parameters"])
            strict = True
        return super().bind_tools(
            tools,
            tool_choice=tool_choice,
            strict=strict,
            parallel_tool_calls=False,
            response_format=response_format,
            **kwargs,
        )


def create_chat_model(config: MatcherConfig) -> BaseChatModel:
    from .execution_capture import CapturingHttpClient
    if not config.agent.provider or not config.agent.model:
        raise ValueError("MATCHER_LLM_PROVIDER and MATCHER_LLM_MODEL must be configured")
    provider = config.agent.provider.casefold()
    if provider == "openai_compatible":
        api_key = os.environ.get(config.agent.api_key_env, "").strip()
        if not api_key:
            raise ValueError(
                f"{config.agent.api_key_env} must be configured for the "
                "OpenAI-compatible matcher agent"
            )
        options: dict[str, Any] = {
            "model": config.agent.model,
            "api_key": api_key,
            "base_url": config.agent.base_url,
            "timeout": config.agent.timeout_seconds,
            "max_retries": config.agent.max_retries,
            "use_responses_api": config.agent.use_responses_api,
            "http_client": CapturingHttpClient(),
        }
        if config.agent.max_output_tokens > 0:
            options["max_tokens"] = config.agent.max_output_tokens
        if config.agent.reasoning_effort:
            options["reasoning_effort"] = config.agent.reasoning_effort
        if config.agent.temperature is not None:
            options["temperature"] = config.agent.temperature
        return _SequentialToolCallChatOpenAI(**options)

    if provider == "openai":
        from .paid_endpoint import OPENROUTER_BASE_URL, openrouter_key, openrouter_model
        # Current OpenAI reasoning models require the Responses API when used
        # with function tools. Use the same sequential tool-call policy as the
        # OpenAI-compatible endpoint so model comparisons share orchestration.
        provider_options: dict[str, Any] = {
            "model": openrouter_model(config.agent.model),
            "api_key": openrouter_key(),
            "base_url": OPENROUTER_BASE_URL,
            "timeout": config.agent.timeout_seconds,
            "max_retries": config.agent.max_retries,
            "use_responses_api": True,
            "http_client": CapturingHttpClient(),
        }
        if config.agent.reasoning_effort:
            provider_options["reasoning_effort"] = config.agent.reasoning_effort
        if config.agent.max_output_tokens > 0:
            provider_options["max_tokens"] = config.agent.max_output_tokens
        return _SequentialToolCallChatOpenAI(**provider_options)

    return init_chat_model(
        config.agent.model,
        model_provider=config.agent.provider,
        timeout=config.agent.timeout_seconds,
        max_retries=config.agent.max_retries,
    )


def agent_publication(profile: dict[str, Any], *, full_text_enabled: bool = False, full_text_owner: str = "manager") -> dict[str, Any]:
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
    result = {key: profile.get(key) for key in allowed if profile.get(key) is not None}
    if full_text_enabled and full_text_owner != "comparison":
        result["full_text_access"] = {
            "tool": "read_full_text_evidence",
            "local_pdf_linked": bool(profile.get("local_pdf")),
            "extraction": "on-demand native text; no OCR",
            "note": "A file link is not article content or identity proof; use the tool for excerpts.",
        }
    return result


def agent_study(profile: dict[str, Any]) -> dict[str, Any]:
    """Expose descriptive study data without benchmark or cluster-audit fields."""
    allowed = (
        "study_id",
        "study_names",
        "trial_registration_ids",
        "source_reviews",
        "characteristics",
        "study_profile_schema_version",
    )
    return {key: profile.get(key) for key in allowed if profile.get(key) is not None}


@dataclass
class QueryTrace:
    comparison_enabled: bool = True
    required_search_routes: set[str] = field(default_factory=set)
    discovered_study_ids: set[str] = field(default_factory=set)
    discovered_publication_ids: set[str] = field(default_factory=set)
    search_calls: int = 0
    candidate_detail_calls: int = 0
    comparison_agent_calls: int = 0
    comparison_model_attempts: int = 0
    comparison_agent_failures: int = 0
    comparison_retry_exhaustions: int = 0
    search_results: list[dict[str, Any]] = field(default_factory=list)
    search_depths: list[int] = field(default_factory=list)
    search_routes_attempted: set[str] = field(default_factory=set)
    search_route_calls: dict[str, int] = field(default_factory=dict)
    search_route_pages: dict[str, set[int]] = field(default_factory=dict)
    search_route_page_sizes: dict[str, int] = field(default_factory=dict)
    search_route_exhausted_at_page: dict[str, int] = field(default_factory=dict)
    inspected_study_ids: set[str] = field(default_factory=set)
    compared_study_ids: set[str] = field(default_factory=set)
    full_text_evidence: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    full_text_calls: int = 0
    evidence_coverage_calls: int = 0
    subagent_token_usage: dict[str, int] = field(default_factory=dict)
    manager_model_steps: int = 0
    manager_step_log: list[dict[str, Any]] = field(default_factory=list)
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
        from .execution_capture import current
        capture=current()
        if capture is not None:
            capture.emit('matcher_event',actor=actor,event_type=event_type,details=capture.blob(details))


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
                    "content": getattr(message, "content", None),
                    "usage": _usage_from_messages([message]),
                    "tool_calls": [
                        {
                            "name": call.get("name"),
                            "arguments": call.get("args") or {},
                            "tool_call_id": call.get("id"),
                        }
                        for call in (getattr(message, "tool_calls", None) or [])
                    ],
                    "raw_tool_calls": deepcopy(
                        (getattr(message, "additional_kwargs", None) or {}).get(
                            "tool_calls", []
                        )
                    ),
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


def execute_comparison(
    config: MatcherConfig, payload: dict[str, Any], *, prompt: str,
    model: Any = None, trace: QueryTrace | None = None,
) -> str:
    """Run the same comparison and optional scoped PDF tool in both evaluation paths.

    The model sees only the task prompt, schema and evidence packet. Trace actor
    names are audit metadata and are not included in its input.
    """
    trace = trace if trace is not None else QueryTrace()
    chat_model = model if model is not None else create_chat_model(config)
    pairwise = "candidate_study" in payload
    schema = StudyVerification if pairwise else CandidateComparison
    tool_name = "verify_candidate_study" if pairwise else "compare_candidate_studies"
    if pairwise and "candidate_studies" in payload:
        raise ValueError("Ambiguous comparison packet")
    if pairwise and prompt == COMPARISON_PROMPT:
        prompt = PAIRWISE_PROMPT
    prompt = effective_comparison_prompt(config, prompt)
    if config.agent.decision_guidelines_enabled:
        prompt = append_decision_guidelines(prompt, role="comparison_subagent")
    reader_enabled = comparison_reads_full_text(config)
    if reader_enabled and not pairwise:
        raise ValueError("Comparison-owned full text requires one candidate study")
    pdf_tool, pdf_state = None, None
    if reader_enabled:
        from .comparison_fulltext import scoped_pdf_reader
        pdf_tool, pdf_state = scoped_pdf_reader(config, payload, trace)
    # Guideline reads are ordinary tool turns, even when PDF reading is unavailable.
    # Keep the structured-output retry cap distinct from the overall model-step cap.
    maximum_steps = config.evidence.comparison_max_steps
    guideline_reader = (create_guideline_reader(role="comparison_subagent", trace=trace)
                        if config.agent.decision_guidelines_enabled else None)
    unique_ids = [str(study["study_id"]) for study in packet_studies(payload)]
    if not 1 <= len(unique_ids) <= 5 or len(set(unique_ids)) != len(unique_ids):
        raise ValueError("Comparison requires one to five distinct candidates")
    model_payload = payload
    payload_text = json.dumps(model_payload, ensure_ascii=False)
    payload_tokens_before = count_tokens_approximately(
        [HumanMessage(content=payload_text)]
    )
    payload_compaction: dict[str, int] | None = None
    if (
        config.agent.provider.casefold() == "openai_compatible"
        and config.agent.context_compaction_enabled
        and payload_tokens_before > config.agent.context_trigger_tokens
    ):
        model_payload = _compact_json_value(
            payload,
            max_string_chars=600,
            max_list_items=50,
        )
        payload_text = json.dumps(model_payload, ensure_ascii=False)
        payload_tokens_after = count_tokens_approximately(
            [HumanMessage(content=payload_text)]
        )
        if payload_tokens_after > config.agent.context_trigger_tokens:
            model_payload = _compact_json_value(
                payload,
                max_string_chars=200,
                max_list_items=20,
            )
            payload_text = json.dumps(model_payload, ensure_ascii=False)
            payload_tokens_after = count_tokens_approximately(
                [HumanMessage(content=payload_text)]
            )
        payload_compaction = {
            "estimated_tokens_before": payload_tokens_before,
            "estimated_tokens_after": payload_tokens_after,
        }

    arguments = {
        "study_ids": unique_ids,
        "rationale": payload.get("identity_question") or None,
    }
    if pairwise:
        arguments = {"study_id": unique_ids[0]}
    trace.record(
        actor="comparison_subagent",
        event_type="comparison_started",
        details={
            "tool": tool_name,
            "arguments": arguments,
            "input": payload,
            "effective_prompt_sha256": sha256_text(prompt),
            "effective_prompt": prompt,
            "model_input_compaction": payload_compaction,
            "maximum_model_attempts": config.agent.comparison_max_attempts,
            **({"full_text_owner": "comparison", "maximum_model_steps": maximum_steps,
                "maximum_pdf_calls": config.evidence.comparison_full_text_max_calls} if reader_enabled else {}),
        },
    )

    attempt_events: list[dict[str, Any]] = []
    seen_feedback_messages: set[str] = set()

    @wrap_model_call
    def record_comparison_attempt(request: Any, handler: Any) -> Any:
        validation_feedback = []
        for message in request.messages:
            if not isinstance(message, ToolMessage):
                continue
            if getattr(message, "name", None) != schema.__name__:
                continue
            content = str(getattr(message, "content", "") or "")
            message_key = str(getattr(message, "id", None) or content)
            if message_key in seen_feedback_messages:
                continue
            seen_feedback_messages.add(message_key)
            validation_feedback.append(content)
        if validation_feedback and attempt_events:
            previous = attempt_events[-1]["details"]
            previous["status"] = "schema_rejected"
            previous["validation_error"] = validation_feedback[-1]

        next_attempt = len(attempt_events) + 1
        rejected = sum(e['details'].get('status') == 'schema_rejected' or bool(e['details'].get('content_normalization_error')) for e in attempt_events)
        if next_attempt > maximum_steps:
            raise ComparisonStepLimitError(f"Comparison model-step limit of {maximum_steps} reached")
        if rejected >= config.agent.comparison_max_attempts:
            raise ComparisonAttemptLimitError(
                "Comparison structured-output retry budget of "
                f"{maximum_steps} model steps / {config.agent.comparison_max_attempts} rejected outputs exhausted"
            )

        trace.comparison_model_attempts += 1
        trace.record(
            actor="comparison_subagent",
            event_type="model_attempt",
            details={
                "attempt": next_attempt,
                "maximum_attempts": maximum_steps,
                "status": "started",
            },
        )
        attempt_event = trace.events[-1]
        attempt_events.append(attempt_event)
        try:
            from .execution_capture import model_call
            if next_attempt == maximum_steps:
                request = request.override(tools=[])
            elif reader_enabled and pdf_state['calls'] >= config.evidence.comparison_full_text_max_calls:
                # Exhausting the PDF budget must not hide the guideline reader.
                request = request.override(tools=[guideline_reader] if guideline_reader else [])
            model_response = model_call('comparison_subagent',request,handler)
        except Exception as exc:
            attempt_event["details"].update(
                {
                    "status": "transport_error",
                    "error": f"{exc.__class__.__name__}: {exc}",
                }
            )
            raise

        response_messages = getattr(model_response, "result", None) or [
            model_response
        ]
        content_normalization_error: str | None = None
        if (
            config.agent.provider.casefold() == "openai_compatible"
            and getattr(model_response, "structured_response", None) is None
        ):
            for message in reversed(response_messages):
                message_type = str(
                    getattr(message, "type", message.__class__.__name__)
                ).casefold()
                if message_type != "ai":
                    continue
                calls = getattr(message, 'tool_calls', None) or []
                removed_metadata = []
                normalized = None
                source = 'validated_json_in_model_content'
                if calls:
                    # Never choose arbitrarily among multiple/foreign tool calls.
                    if len(calls) == 1 and calls[0].get('name') == schema.__name__:
                        cleaned, removed_metadata = _comparison_object_without_schema_metadata(calls[0].get('args'), schema)
                        if removed_metadata:
                            try:
                                normalized = schema.model_validate(cleaned)
                                source = 'validated_tool_args_without_schema_annotations'
                            except ValueError as exc:
                                content_normalization_error = str(exc)
                else:
                    normalized, content_normalization_error = _candidate_comparison_from_content(
                        getattr(message, "content", None), schema=schema)
                if normalized is not None:
                    model_response.structured_response = normalized
                    content_normalization_error = None
                    trace.record(
                        actor="model_transport",
                        event_type="structured_output_normalization",
                        details={
                            "target_schema": schema.__name__,
                            "source": source,
                            "removed_schema_annotations": removed_metadata,
                            "attempt": next_attempt,
                        },
                    )
                elif not calls and content_normalization_error:
                    # ToolStrategy supplies validation feedback for tool calls,
                    # but plain-text JSON failures otherwise retry without a
                    # concrete repair instruction. Never synthesize a decision
                    # or fill missing citations; ask the model to repair them.
                    repair = (
                        f'Your response did not validate as {schema.__name__}: '
                        f'{content_normalization_error}\n'
                        'Return one decision instance with the required field values, not a JSON Schema definition. '
                        'Do not include schema annotation keys. Use only the supplied publication evidence and IDs. '
                        'Do not invent evidence or citations to satisfy validation.'
                    )
                    model_response.result = [*response_messages, HumanMessage(content=repair)]
                    trace.record(actor='model_transport', event_type='structured_output_retry',
                                 details={'target_schema': schema.__name__, 'attempt': next_attempt,
                                          'validation_error': content_normalization_error,
                                          'repair_instruction': repair})
                break
        observable_steps = _observable_model_steps(response_messages)
        usage = _usage_from_messages(response_messages)
        trace.subagent_token_usage = _combine_usage(
            trace.subagent_token_usage,
            usage,
        )
        model_steps = [
            step
            for step in observable_steps
            if step.get("message_type") == "model_response"
        ]
        latest_model_step = model_steps[-1] if model_steps else {}
        attempt_event["details"].update(
            {
                "status": "response_received",
                "finish_reason": latest_model_step.get("finish_reason"),
                "token_usage": usage,
                "observable_model_steps": observable_steps,
                "structured_output_calls": latest_model_step.get("tool_calls") or [],
                "raw_tool_calls": latest_model_step.get("raw_tool_calls") or [],
                "content_json_normalized": bool(
                    getattr(model_response, "structured_response", None)
                )
                and not bool(latest_model_step.get("tool_calls")),
                "content_normalization_error": content_normalization_error,
            }
        )
        return model_response

    comparison_middleware = [record_comparison_attempt]
    @wrap_tool_call
    def capture_comparison_tool(request: Any, handler: Any) -> Any:
        from .execution_capture import tool_call
        return tool_call(request, handler, actor='comparison_subagent')
    comparison_middleware.append(capture_comparison_tool)
    comparison_agent = create_agent(
        chat_model,
        tools=[*([guideline_reader] if guideline_reader else []), *([pdf_tool] if reader_enabled else [])],
        system_prompt=prompt,
        middleware=comparison_middleware,
        response_format=ToolStrategy(schema),
        name="candidate_comparison_specialist",
    )
    try:
        result = comparison_agent.invoke(
            {"messages": [{"role": "user", "content": payload_text}]},
            config={"recursion_limit": LANGGRAPH_RECURSION_SAFETY_LIMIT},
        )
        # With ordinary tools registered, plain invalid JSON can end a graph turn
        # without entering ToolStrategy's schema-repair loop. Continue with the
        # recorded repair message, preserving both evidence and retry accounting.
        while (not isinstance(result.get("structured_response"), schema)
               and attempt_events
               and attempt_events[-1]["details"].get("content_normalization_error")):
            result = comparison_agent.invoke(
                {"messages": result["messages"]},
                config={"recursion_limit": LANGGRAPH_RECURSION_SAFETY_LIMIT},
            )
    except (ComparisonAttemptLimitError, GraphRecursionError) as exc:
        trace.comparison_agent_failures += 1
        trace.comparison_retry_exhaustions += 1
        error_result = {
            "error": "comparison unavailable",
            "error_type": "comparison_model_step_limit" if isinstance(exc, ComparisonStepLimitError) else "comparison_structured_output_retry_exhausted",
            "attempt_count": len(attempt_events),
            "maximum_attempts": config.agent.comparison_max_attempts,
            "detail": f"{exc.__class__.__name__}: {exc}",
        }
        trace.record(
            actor="comparison_subagent",
            event_type="tool_execution",
            details={
                "tool": tool_name,
                "arguments": arguments,
                "input": payload,
                "model_input_compaction": payload_compaction,
                "result": error_result,
            },
        )
        return json.dumps(error_result, ensure_ascii=False, sort_keys=True)

    response = result.get("structured_response")
    if not isinstance(response, schema):
        trace.comparison_agent_failures += 1
        error_result = {
            "error": "comparison unavailable",
            "error_type": "comparison_structured_output_missing",
            "attempt_count": len(attempt_events),
            "maximum_attempts": config.agent.comparison_max_attempts,
        }
        trace.record(
            actor="comparison_subagent",
            event_type="tool_execution",
            details={
                "tool": tool_name,
                "arguments": arguments,
                "input": payload,
                "model_input_compaction": payload_compaction,
                "result": error_result,
            },
        )
        return json.dumps(error_result, ensure_ascii=False, sort_keys=True)
    if attempt_events:
        attempt_events[-1]["details"]["status"] = "structured_output_accepted"
    comparison_result = response.model_dump(mode="json")
    if pairwise:
        visible = {str(payload["query_publication"]["publication_id"])} | {
            str(p["publication_id"]) for p in payload["candidate_study"].get("publications", [])}
        outside = sorted(set(response.evidence_publication_ids) - visible)
        if outside:
            trace.comparison_agent_failures += 1
            comparison_result = {"error": "verification cited undisclosed evidence",
                                 "error_type": "comparison_undisclosed_evidence", "publication_ids": outside}
        else:
            trace.compared_study_ids.update(unique_ids)
        trace.record(actor="comparison_subagent", event_type="tool_execution", details={
            "tool": tool_name, "arguments": arguments, "input": payload,
            "model_input_compaction": payload_compaction, "result": comparison_result,
            **({"rejected_output": response.model_dump(mode="json")} if outside else {})})
        return json.dumps(comparison_result, ensure_ascii=False)

    claimed_study_ids = {
        *response.compatible_study_ids,
        *response.contradictory_study_ids,
        *(assessment.study_id for assessment in response.dimension_assessments),
    }
    if response.best_study_id:
        claimed_study_ids.add(response.best_study_id)
    invalid_study_ids = sorted(claimed_study_ids - set(unique_ids))
    visible_comparison_publications = {str(payload["query_publication"]["publication_id"])} | {
        str(pub["publication_id"]) for study in payload["candidate_studies"] for pub in study.get("publications", [])
    }
    invalid_publication_ids = sorted(
        {
            publication_id
            for assessment in response.dimension_assessments
            for publication_id in assessment.evidence_publication_ids
            if publication_id not in visible_comparison_publications
        }
    )
    if invalid_study_ids or invalid_publication_ids:
        trace.comparison_agent_failures += 1
        error_result = {
            "error": "comparison agent cited undisclosed evidence",
            "error_type": "comparison_undisclosed_evidence",
            "study_ids": invalid_study_ids,
            "publication_ids": invalid_publication_ids,
        }
        trace.record(
            actor="comparison_subagent",
            event_type="tool_execution",
            details={
                "tool": tool_name,
                "arguments": arguments,
                "input": payload,
                "model_input_compaction": payload_compaction,
                "result": error_result,
            },
        )
        return json.dumps(error_result)
    trace.compared_study_ids.update(unique_ids)
    trace.record(
        actor="comparison_subagent",
        event_type="tool_execution",
        details={
            "tool": tool_name,
            "arguments": arguments,
            "input": payload,
            "model_input_compaction": payload_compaction,
            "result": comparison_result,
        },
    )
    return response.model_dump_json()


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
    fixed_candidate_ids: tuple[str, ...] | None = None,
    recover_invalid_manager_call: bool = False,
) -> dict[str, Any]:
    chat_model = model or create_chat_model(config)
    required_search_routes = set(config.retrieval.enabled_routes())
    trace = QueryTrace(required_search_routes=required_search_routes, comparison_enabled=config.agent.comparison_enabled)
    manager_prompt = effective_manager_prompt(config, manager_prompt)
    if config.agent.decision_guidelines_enabled:
        manager_prompt = append_decision_guidelines(manager_prompt, role="main_agent")
    fixed_list_instruction = ""
    if fixed_candidate_ids is not None:
        if required_search_routes:
            raise ValueError("Fixed-candidate verification requires all search routes disabled")
        missing = [sid for sid in fixed_candidate_ids if sid not in study_by_id]
        if missing:
            raise ValueError(f"Fixed ranking contains unknown studies: {missing}")
        trace.discovered_study_ids.update(fixed_candidate_ids)
        fixed_list_instruction = (
            "The ranked candidate list is supplied with the publication. Inspect and verify "
            "plausible studies from this list using the available evidence tools. If the "
            "evidence supports no exact link, return create_new."
        )
        manager_prompt += "\n\n" + fixed_list_instruction
    query_view = agent_publication(query_profile, full_text_enabled=config.evidence.full_text_enabled,
        full_text_owner=config.evidence.full_text_owner)
    configure_profiles = getattr(vector_store, "configure_profiles", None)
    if callable(configure_profiles):
        configure_profiles(publication_by_id, study_by_id)
    trace.record(
        actor="manager",
        event_type="input_received",
        details={
            "publication": query_view,
            "maximum_agent_steps": config.agent.max_steps,
            "maximum_comparison_model_attempts": config.agent.comparison_max_attempts,
            "comparison_enabled": config.agent.comparison_enabled,
            "maximum_search_depth_per_route": config.agent.max_search_depth,
            "effective_prompt_sha256": sha256_text(manager_prompt),
        },
    )

    def candidate_payload(study_id: str) -> dict[str, Any]:
        study = study_by_id[study_id]
        publications = []
        missing_publication_ids = []
        for publication_id in study.get("publication_ids") or []:
            if publication_id == query_profile["publication_id"]:
                continue
            profile = publication_by_id.get(str(publication_id))
            if profile:
                publications.append(agent_publication(profile, full_text_enabled=config.evidence.full_text_enabled,
                    full_text_owner=config.evidence.full_text_owner))
                trace.discovered_publication_ids.add(str(publication_id))
            else:
                missing_publication_ids.append(str(publication_id))
        return {
            **agent_study(study),
            "study_id": study_id,
            "publication_count_available": len(publications),
            "publications": publications,
            "missing_publication_ids": missing_publication_ids,
            "evidence_note": "All available linked publication metadata is returned without tool-level truncation; missing fields are unknown. The incoming publication is excluded.",
        }

    def execute_search(
        *,
        route: str,
        tool_name: str,
        top_k: int,
        page: int,
        rationale: str,
        search: Any,
    ) -> str:
        bounded_top_k = max(1, min(int(top_k), config.agent.max_top_k))
        requested_page = int(page)
        trace.search_calls += 1
        trace.search_route_calls[route] = trace.search_route_calls.get(route, 0) + 1
        prior_page_size = trace.search_route_page_sizes.get(route)
        seen_pages = trace.search_route_pages.setdefault(route, set())
        exhausted_at_page = trace.search_route_exhausted_at_page.get(route)
        effective_page_size = prior_page_size or bounded_top_k
        max_page = max(
            1,
            (
                config.agent.max_search_depth
                + effective_page_size
                - 1
            )
            // effective_page_size,
        )

        error: str | None = None
        already_returned = False
        if requested_page < 1:
            error = "page must be at least 1"
        elif prior_page_size is not None and prior_page_size != bounded_top_k:
            error = (
                f"top_k must remain {prior_page_size} for route {route} "
                "during this query"
            )
        elif requested_page > max_page:
            error = (
                f"page {requested_page} exceeds the configured maximum search "
                f"depth of {config.agent.max_search_depth}"
            )
        elif requested_page in seen_pages:
            already_returned = True
            error = f"page {requested_page} was already returned for route {route}"
        elif exhausted_at_page is not None and requested_page > exhausted_at_page:
            error = (
                f"route {route} was exhausted at page {exhausted_at_page}; "
                f"page {requested_page} has no new candidates"
            )

        if error is not None:
            available_max_page = min(exhausted_at_page or max_page, max_page)
            next_unseen_page = next(
                (
                    value
                    for value in range(1, available_max_page + 1)
                    if value not in seen_pages
                ),
                None,
            )
            envelope = {
                "route": route,
                "page": requested_page,
                "page_size": prior_page_size or bounded_top_k,
                "rank_start": None,
                "rank_end": None,
                "has_more": next_unseen_page is not None,
                "next_page": next_unseen_page,
                "already_returned": already_returned,
                "error": error,
                "candidates": [],
            }
            trace.record(
                actor="manager",
                event_type="tool_execution",
                details={
                    "tool": tool_name,
                    "arguments": {
                        "top_k": bounded_top_k,
                        "page": requested_page,
                        "rationale": rationale or None,
                    },
                    "result": [],
                    "diagnostics": envelope | {"returned_study_count": 0},
                },
            )
            return json.dumps(envelope, ensure_ascii=False, sort_keys=True)

        trace.search_route_page_sizes[route] = bounded_top_k
        seen_pages.add(requested_page)
        offset = (requested_page - 1) * bounded_top_k
        requested_end = min(
            requested_page * bounded_top_k,
            config.agent.max_search_depth,
        )
        fetch_limit = min(requested_end + 1, config.agent.max_search_depth)
        candidates = search(fetch_limit)
        page_candidates = candidates[offset:requested_end]
        routed_candidates = []
        for candidate in page_candidates:
            publication_hits = []
            for hit in candidate.get("publication_hits") or []:
                publication_id = str(hit["publication_id"])
                publication = publication_by_id.get(publication_id) or {}
                publication_hits.append(
                    {
                        **hit,
                        "title": publication.get("title"),
                        "abstract": publication.get("abstract"),
                    }
                )
            routed_candidates.append(
                {
                    **candidate,
                    "publication_hits": publication_hits,
                    "retrieval_route": route,
                }
            )
        trace.search_results.extend(routed_candidates)
        trace.search_depths.append(requested_end)
        trace.search_routes_attempted.add(route)
        for candidate in routed_candidates:
            trace.discovered_study_ids.add(str(candidate["study_id"]))
            for hit in candidate.get("publication_hits") or []:
                trace.discovered_publication_ids.add(str(hit["publication_id"]))
        has_more = len(candidates) > requested_end and requested_end < (
            config.agent.max_search_depth
        )
        if not has_more:
            prior_exhaustion = trace.search_route_exhausted_at_page.get(route)
            trace.search_route_exhausted_at_page[route] = min(
                requested_page,
                prior_exhaustion or requested_page,
            )
        rank_end = (
            int(routed_candidates[-1]["rank"])
            if routed_candidates
            else None
        )
        envelope = {
            "route": route,
            "page": requested_page,
            "page_size": bounded_top_k,
            "rank_start": (
                int(routed_candidates[0]["rank"])
                if routed_candidates
                else None
            ),
            "rank_end": rank_end,
            "has_more": has_more,
            "next_page": requested_page + 1 if has_more else None,
            "already_returned": False,
            "error": None,
            "candidates": routed_candidates,
        }
        trace.record(
            actor="manager",
            event_type="tool_execution",
            details={
                "tool": tool_name,
                "arguments": {
                    "top_k": bounded_top_k,
                    "page": requested_page,
                    "rationale": rationale or None,
                },
                "result": routed_candidates,
                "diagnostics": {
                    **{key: value for key, value in envelope.items() if key != "candidates"},
                    "returned_study_count": len(routed_candidates),
                },
            },
        )
        return json.dumps(envelope, ensure_ascii=False, sort_keys=True)

    @tool
    def search_semantic_candidates(
        rationale: Annotated[
            str,
            "One sentence explaining why semantic candidates are useful for the current decision; recorded in the audit trace.",
        ],
        top_k: Annotated[
            int,
            "Study groups per page, bounded by the configured per-page limit; keep this value fixed across pages for this route.",
        ] = config.agent.default_top_k,
        page: Annotated[
            int,
            "One-based result page. Increase this value to inspect the next distinct rank window without repeating earlier candidates.",
        ] = 1,
    ) -> str:
        """Find semantically similar candidate studies using Qdrant cosine search.

        The query is the incoming publication's stored embedding. The query
        publication itself is excluded, publication hits are grouped by study,
        and each result contains study rank, similarity score, and up to three
        contributing publication hits with publication ID, type, score, title,
        and abstract. Semantic similarity retrieves related wording and concepts
        but does not by itself establish study identity.
        """
        return execute_search(
            route="dense",
            tool_name="search_semantic_candidates",
            top_k=top_k,
            page=page,
            rationale=rationale,
            search=lambda limit: vector_store.search(query_profile, top_k=limit),
        )

    @tool
    def search_lexical_candidates(
        rationale: Annotated[
            str,
            "One sentence explaining which exact words or names should improve candidate retrieval; recorded in the audit trace.",
        ],
        top_k: Annotated[
            int,
            "Study groups per page, bounded by the configured per-page limit; keep this value fixed across pages for this route.",
        ] = config.agent.default_top_k,
        page: Annotated[
            int,
            "One-based result page. Increase this value to inspect the next distinct rank window without repeating earlier candidates.",
        ] = 1,
    ) -> str:
        """Find candidate studies using deterministic BM25 lexical retrieval.

        The index covers publication titles, abstracts, authors, MeSH terms,
        parsed WHO registry fields, and normalized identifiers. The query
        publication is excluded and hits are grouped by study. Results contain
        study rank, BM25 score, and contributing publication hits with title and
        abstract. This route is useful for exact biomedical terminology,
        acronyms, and names; a high lexical score is retrieval evidence rather
        than proof of identity.
        """
        return execute_search(
            route="lexical",
            tool_name="search_lexical_candidates",
            top_k=top_k,
            page=page,
            rationale=rationale,
            search=lambda limit: vector_store.search_lexical(
                query_profile, top_k=limit
            ),
        )

    @tool
    def search_identifier_candidates(
        rationale: Annotated[
            str,
            "One sentence explaining which identifier evidence should be checked; recorded in the audit trace.",
        ],
        top_k: Annotated[
            int,
            "Study groups per page, bounded by the configured per-page limit; keep this value fixed across pages for this route.",
        ] = config.agent.default_top_k,
        page: Annotated[
            int,
            "One-based result page. Increase this value to inspect the next distinct rank window without repeating earlier candidates.",
        ] = 1,
    ) -> str:
        """Find candidate studies sharing normalized DOI, registration ID, or URL values.

        Formatting variants are normalized before exact lookup. Every match
        reports its identifier type and value plus whether it maps to one study
        (`unique_within_index`) or several (`ambiguous_within_index`) in the
        active index. Publication hits include title and abstract. Ambiguous
        matches retrieve candidates but cannot establish identity by themselves.
        The query publication itself is excluded.
        """
        return execute_search(
            route="identifier",
            tool_name="search_identifier_candidates",
            top_k=top_k,
            page=page,
            rationale=rationale,
            search=lambda limit: vector_store.search_identifiers(
                query_profile, top_k=limit
            ),
        )

    @tool
    def search_participant_candidates(
        rationale: Annotated[
            str,
            "One sentence explaining which population evidence should guide retrieval; recorded in the audit trace.",
        ],
        top_k: Annotated[
            int,
            "Study groups per page, bounded by the configured per-page limit; keep this value fixed across pages for this route.",
        ] = config.agent.default_top_k,
        page: Annotated[
            int,
            "One-based result page. Increase this value to inspect the next distinct rank window without repeating earlier candidates.",
        ] = 1,
    ) -> str:
        """Find studies similar specifically in their participant populations.

        Qdrant searches the participants named-vector representation of each
        publication, conditioned on age, sex, diagnosis, eligibility, setting,
        sample size, and recruitment context. The query publication is excluded
        and publication hits, including title and abstract, are grouped by study.
        Similar populations are useful evidence but do not establish that two
        publications describe one study.
        """
        return execute_search(
            route="aspect_participants",
            tool_name="search_participant_candidates",
            top_k=top_k,
            page=page,
            rationale=rationale,
            search=lambda limit: vector_store.search_aspect(
                query_profile, aspect="participants", top_k=limit
            ),
        )

    @tool
    def search_intervention_candidates(
        rationale: Annotated[
            str,
            "One sentence explaining which intervention or comparator evidence should guide retrieval; recorded in the audit trace.",
        ],
        top_k: Annotated[
            int,
            "Study groups per page, bounded by the configured per-page limit; keep this value fixed across pages for this route.",
        ] = config.agent.default_top_k,
        page: Annotated[
            int,
            "One-based result page. Increase this value to inspect the next distinct rank window without repeating earlier candidates.",
        ] = 1,
    ) -> str:
        """Find studies similar specifically in interventions and comparators.

        Qdrant searches an intervention-conditioned named vector covering
        treatment, comparator, exposure, dose, delivery, and schedule. The query
        publication is excluded and publication hits, including title and
        abstract, are grouped by study. This route can separate studies about
        the same condition but different care.
        """
        return execute_search(
            route="aspect_intervention",
            tool_name="search_intervention_candidates",
            top_k=top_k,
            page=page,
            rationale=rationale,
            search=lambda limit: vector_store.search_aspect(
                query_profile, aspect="intervention", top_k=limit
            ),
        )

    @tool
    def search_condition_candidates(
        rationale: Annotated[
            str,
            "One sentence explaining which disease or diagnostic evidence should guide retrieval; recorded in the audit trace.",
        ],
        top_k: Annotated[
            int,
            "Study groups per page, bounded by the configured per-page limit; keep this value fixed across pages for this route.",
        ] = config.agent.default_top_k,
        page: Annotated[
            int,
            "One-based result page. Increase this value to inspect the next distinct rank window without repeating earlier candidates.",
        ] = 1,
    ) -> str:
        """Find studies similar specifically in disease and diagnostic context.

        Qdrant searches a condition-conditioned named vector covering diseases,
        disorders, symptoms, and diagnoses. The query publication is excluded
        and publication hits, including title and abstract, are grouped by study.
        Shared condition is broad retrieval evidence and is not sufficient proof
        of study identity.
        """
        return execute_search(
            route="aspect_condition",
            tool_name="search_condition_candidates",
            top_k=top_k,
            page=page,
            rationale=rationale,
            search=lambda limit: vector_store.search_aspect(
                query_profile, aspect="condition", top_k=limit
            ),
        )

    @tool
    def search_outcome_candidates(
        rationale: Annotated[
            str,
            "One sentence explaining which outcome or endpoint evidence should guide retrieval; recorded in the audit trace.",
        ],
        top_k: Annotated[
            int,
            "Study groups per page, bounded by the configured per-page limit; keep this value fixed across pages for this route.",
        ] = config.agent.default_top_k,
        page: Annotated[
            int,
            "One-based result page. Increase this value to inspect the next distinct rank window without repeating earlier candidates.",
        ] = 1,
    ) -> str:
        """Find studies similar specifically in outcomes and endpoints.

        Qdrant searches an outcome-conditioned named vector covering measured
        endpoints, instruments, follow-up, and reported effects. The query
        publication is excluded and publication hits, including title and
        abstract, are grouped by study. Outcome similarity is supporting evidence
        rather than identity proof.
        """
        return execute_search(
            route="aspect_outcome",
            tool_name="search_outcome_candidates",
            top_k=top_k,
            page=page,
            rationale=rationale,
            search=lambda limit: vector_store.search_aspect(
                query_profile, aspect="outcome", top_k=limit
            ),
        )

    @tool
    def get_candidate_study(
        study_id: Annotated[
            str,
            "A study ID previously returned by one of the candidate-search tools.",
        ],
        rationale: Annotated[
            str,
            "One sentence explaining why this candidate needs inspection; recorded in the audit trace.",
        ],
    ) -> str:
        """Read one previously discovered candidate study and its visible publications.

        The result includes the study's normalized names, registration IDs,
        source-review context, and available study-level
        methods, participants, interventions, comparisons, outcomes, duration,
        sample size, status, countries, and notes. It also returns metadata for
        the study's linked publications, excluding the incoming query
        publication. Undiscovered study IDs are rejected.
        Titles, complete available abstracts, authors, dates and identifiers for
        ALL available linked publications are returned, without a top-k cap.
        Missing metadata is unknown. When several candidates are plausible,
        inspect their details and compare study-specific evidence across them.
        """
        if study_id not in trace.discovered_study_ids:
            result = {
                "error": "study_id was not discovered by a prior tool call",
                "instruction": "Copy an exact study_id from a search result. Do not abbreviate or reconstruct it, and do not repeat this invalid ID.",
                "similar_discovered_study_ids": get_close_matches(
                    study_id, sorted(trace.discovered_study_ids), n=3, cutoff=0.6
                ),
            }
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
        trace.inspected_study_ids.add(study_id)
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

    @tool
    def read_full_text_evidence(
        publication_id: Annotated[
            str,
            "The incoming publication ID or a publication ID disclosed by a candidate-search or study-inspection result.",
        ],
        question: Annotated[
            str,
            "A focused evidence question whose important terms can be searched in the PDF.",
        ],
        rationale: Annotated[
            str,
            "One sentence explaining why metadata is insufficient and full text may resolve the question; recorded in the audit trace.",
        ],
        max_snippets: Annotated[
            int,
            "Maximum number of bounded, page-referenced excerpts to return.",
        ] = config.evidence.full_text_max_snippets,
    ) -> str:
        """Search a visible, locally verified PDF for focused full-text evidence.

        The tool returns short excerpts with page numbers, matched terms,
        extraction method, relative file path, and PDF hash. Access is limited
        to the incoming publication and publications already disclosed to the
        manager. Missing, unreadable, or non-matching full text is reported as
        unavailable or unknown evidence, never as evidence of a contradiction.
        Read before verification when possible. After materially new excerpts,
        verify the affected candidate again so the verifier receives that evidence.
        No OCR is performed. Avoid repeating unchanged questions.
        """
        visible_ids = trace.discovered_publication_ids | {
            str(query_profile["publication_id"])
        }
        if publication_id not in visible_ids:
            result = {
                "error": "publication_id was not visible in the input or prior tool results"
            }
        else:
            profile = publication_by_id.get(publication_id)
            if profile is None:
                result = {"error": "publication profile is unavailable"}
            else:
                result = extract_full_text_evidence(
                    config,
                    profile,
                    question=question,
                    max_snippets=max_snippets,
                )
                trace.full_text_evidence.setdefault(publication_id, []).append(result)
        trace.full_text_calls += 1
        trace.record(
            actor="manager",
            event_type="tool_execution",
            details={
                "tool": "read_full_text_evidence",
                "arguments": {
                    "publication_id": publication_id,
                    "question": question,
                    "max_snippets": max_snippets,
                    "rationale": rationale or None,
                },
                "result": result,
            },
        )
        return json.dumps(result, ensure_ascii=False, sort_keys=True)

    @tool
    def check_evidence_coverage(
        rationale: Annotated[
            str,
            "One sentence explaining why an audit of the evidence gathered so far is useful; recorded in the audit trace.",
        ],
    ) -> str:
        """Inspect the current run's evidence coverage without making a match decision.

        This deterministic, read-only audit reports enabled and attempted search
        routes, maximum requested search depth, candidate studies disclosed,
        inspected, and compared, and unmet configured coverage checks. It adds
        no new biomedical evidence and does not determine whether the final
        decision should be match_existing or create_new.
        """
        trace.evidence_coverage_calls += 1
        result = evidence_coverage_report(trace, config.evidence)
        trace.record(
            actor="manager",
            event_type="tool_execution",
            details={
                "tool": "check_evidence_coverage",
                "arguments": {"rationale": rationale or None},
                "result": result,
            },
        )
        return json.dumps(result, ensure_ascii=False, sort_keys=True)

    @tool
    def compare_candidate_studies(
        study_ids: Annotated[
            list[str],
            "One to five study IDs previously returned by candidate-search tools.",
        ],
        rationale: Annotated[
            str,
            "One sentence identifying the candidate identity question to verify; recorded in the audit trace.",
        ],
    ) -> str:
        """Ask a stateless biomedical verifier to compare discovered candidate studies.

        The verifier receives the incoming publication, each requested study's
        study-level profile and visible publications, and any targeted full-text
        evidence already gathered. It returns a best candidate when supported,
        compatible and contradictory study IDs, overall evidence, and structured
        support/conflict/unknown judgments across population, intervention,
        comparator, outcomes, design, sample size, authors, dates, identifiers,
        and full text. It cannot inspect or cite undisclosed records.
        """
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
        trace.inspected_study_ids.update(unique_ids)
        payload = {
            "identity_question": rationale,
            "query_publication": query_view,
            "candidate_studies": [candidate_payload(value) for value in unique_ids],
            "targeted_full_text_evidence": {
                publication_id: evidence
                for publication_id, evidence in sorted(trace.full_text_evidence.items())
                if publication_id == str(query_profile["publication_id"])
                or publication_id in trace.discovered_publication_ids
            },
        }
        return execute_comparison(config, payload, prompt=comparison_prompt, model=chat_model, trace=trace)

    @tool
    def verify_candidate_study(
        study_id: Annotated[str, "Exactly one study ID returned by a search tool."],
        rationale: Annotated[str, "Why this candidate needs verification; audit only."],
    ) -> str:
        """Verify whether the incoming publication belongs to one candidate study.

        Returns same_study (yes/no), insufficient_evidence, rationale, supporting and
        conflicting evidence, and publication citations. No with insufficient_evidence
        means uncertainty. Errors mean unavailable evidence, not no. Call separately
        for other plausible candidates; resolve multiple yes results before assignment.
        The verifier sees the query and all available linked evidence for only this study.
        It also receives PDF excerpts already collected for these publications, not
        unread PDF contents. Gather useful excerpts before this call; call again if
        materially new evidence was read after the previous verification.
        """
        if study_id not in trace.discovered_study_ids:
            result = {"error": "undiscovered study ID", "study_id": study_id}
            trace.record(actor="manager", event_type="tool_execution", details={
                "tool": "verify_candidate_study", "arguments": {"study_id": study_id}, "result": result})
            return json.dumps(result)
        trace.comparison_agent_calls += 1
        trace.inspected_study_ids.add(study_id)
        candidate = candidate_payload(study_id)
        allowed = {str(query_profile["publication_id"])} | {str(p["publication_id"]) for p in candidate["publications"]}
        payload = {"identity_question": "Does the incoming publication belong to this candidate study?",
                   "query_publication": query_view, "candidate_study": candidate,
                   "targeted_full_text_evidence": {p: e for p, e in trace.full_text_evidence.items() if p in allowed}}
        return execute_comparison(config, payload,
            prompt=PAIRWISE_PROMPT if comparison_prompt == COMPARISON_PROMPT else comparison_prompt,
            model=chat_model, trace=trace)

    if comparison_reads_full_text(config):
        verify_candidate_study.description = (
            "Verify one discovered study_id against the incoming publication. The verifier receives all available "
            "linked metadata for this candidate and can call its scoped read_full_text_evidence tool for these "
            "publications and the query. It chooses focused PDF questions; no prepared snippets or whole PDFs "
            "are required from the main agent. Returns same_study, insufficient_evidence, rationale, supporting "
            "and conflicting evidence and citations. An uncertain no is not proof of different studies; errors "
            "are unavailable evidence. Verify other plausible candidates separately and resolve multiple yes responses."
        )

    candidate_search_tools = []
    if config.retrieval.dense_enabled:
        candidate_search_tools.append(search_semantic_candidates)
    if config.retrieval.lexical_enabled:
        candidate_search_tools.append(search_lexical_candidates)
    if config.retrieval.identifier_enabled:
        candidate_search_tools.append(search_identifier_candidates)
    if config.retrieval.participants_enabled:
        candidate_search_tools.append(search_participant_candidates)
    if config.retrieval.intervention_enabled:
        candidate_search_tools.append(search_intervention_candidates)
    if config.retrieval.condition_enabled:
        candidate_search_tools.append(search_condition_candidates)
    if config.retrieval.outcome_enabled:
        candidate_search_tools.append(search_outcome_candidates)

    manager_middleware = []
    repair_used = False

    @wrap_model_call
    def enforce_manager_step_budget(request: Any, handler: Any) -> Any:
        next_step = trace.manager_model_steps + 1
        if next_step > config.agent.max_steps:
            raise ManagerStepLimitError(
                f"Manager model-step limit of {config.agent.max_steps} reached"
            )
        trace.manager_model_steps = next_step
        final_decision_only = next_step == config.agent.max_steps
        trace.manager_step_log.append(
            {
                "step": next_step,
                "maximum_steps": config.agent.max_steps,
                "final_decision_only": final_decision_only,
            }
        )
        active_request = request
        if final_decision_only:
            active_request = request.override(tools=[])
        from .execution_capture import model_call
        return model_call('manager',active_request,handler)

    if config.agent.provider.casefold() == "openai_compatible":
        route_tools = {
            "dense": "search_semantic_candidates",
            "lexical": "search_lexical_candidates",
            "identifier": "search_identifier_candidates",
            "aspect_participants": "search_participant_candidates",
            "aspect_intervention": "search_intervention_candidates",
            "aspect_condition": "search_condition_candidates",
            "aspect_outcome": "search_outcome_candidates",
        }

        @wrap_model_call
        def bound_gemma_context(request: Any, handler: Any) -> Any:
            messages, compaction = _bounded_model_messages(
                list(request.messages),
                trigger_tokens=config.agent.context_trigger_tokens,
                keep_tool_results=config.agent.context_keep_tool_results,
            )
            if compaction is None:
                return handler(request)
            trace.record(
                actor="model_transport",
                event_type="context_compaction",
                details=compaction,
            )
            return handler(request.override(messages=messages))

        if config.agent.context_compaction_enabled:
            manager_middleware.append(bound_gemma_context)

        @wrap_model_call
        def suppress_exhausted_search_routes(request: Any, handler: Any) -> Any:
            nonlocal repair_used
            unavailable = {
                route_tools[route]
                for route in trace.search_route_exhausted_at_page
                if route in route_tools
            }
            for event in trace.events:
                details = event.get("details") or {}
                diagnostics = details.get("diagnostics") or {}
                if diagnostics.get("already_returned"):
                    unavailable.add(str(details.get("tool")))
            active_request = request
            if unavailable:
                available_tools = [
                    candidate_tool
                    for candidate_tool in request.tools
                    if getattr(candidate_tool, "name", None) not in unavailable
                ]
                active_request = request.override(tools=available_tools)
            response = handler(active_request)
            response_messages = getattr(response, "result", None) or [response]
            normalized_fields: list[str] = []
            for message in response_messages:
                for call in getattr(message, "tool_calls", None) or []:
                    if call.get("name") != "MatchExistingDecision":
                        continue
                    arguments = call.get("args") or {}
                    call_normalized = False
                    if (
                        not arguments.get("matched_study_id")
                        and len(trace.discovered_study_ids) == 1
                    ):
                        arguments["matched_study_id"] = next(
                            iter(trace.discovered_study_ids)
                        )
                        call["args"] = arguments
                        call_normalized = True
                        normalized_fields.append("matched_study_id")
                    if call_normalized:
                        raw_tool_calls = [
                            dict(raw_call)
                            for raw_call in (
                                getattr(message, "additional_kwargs", {}).get(
                                    "tool_calls", []
                                )
                            )
                        ]
                        for raw_call in raw_tool_calls:
                            if raw_call.get("id") != call.get("id"):
                                continue
                            function = dict(raw_call.get("function") or {})
                            function["arguments"] = json.dumps(
                                arguments,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )
                            raw_call["function"] = function
                        if raw_tool_calls:
                            message.additional_kwargs = {
                                **message.additional_kwargs,
                                "tool_calls": raw_tool_calls,
                            }
            if normalized_fields:
                trace.record(
                    actor="model_transport",
                    event_type="structured_output_normalization",
                    details={
                        "fields": sorted(set(normalized_fields)),
                        "source": "visible_query_and_discovered_candidates",
                    },
                )
            if getattr(response, "structured_response", None) is not None or any(
                getattr(message, "tool_calls", None)
                for message in response_messages
            ):
                return response
            if recover_invalid_manager_call:
                if repair_used or trace.manager_model_steps >= config.agent.max_steps - 1:
                    raise ValueError("Manager returned no usable tool call within the repair budget")
                repair_used = True
                available_names = {candidate.name for candidate in active_request.tools}
                failed_names = sorted({
                    call["name"] for message in response_messages
                    for call in getattr(message, "invalid_tool_calls", [])
                    if call.get("name") in available_names
                })
                notice = (
                    f"The tool call failed because its arguments were invalid JSON. "
                    f"These tools did not run: {', '.join(failed_names)}."
                    if failed_names else "The previous response contained no usable tool call. No tool ran."
                )
                trace.record(actor="model_transport", event_type="manager_tool_repair",
                             details={"failed_tools": failed_names})
                retried = handler(active_request.override(
                    messages=[*active_request.messages, HumanMessage(content=notice)]
                ))
                repaired_messages = getattr(retried, "result", None) or [retried]
                if getattr(retried, "structured_response", None) is None and not any(
                    getattr(message, "tool_calls", None) for message in repaired_messages
                ):
                    raise ValueError("Manager returned no usable tool call after one repair")
                return retried
            trace.record(
                actor="model_transport",
                event_type="structured_output_retry",
                details={
                    "reason": "required_tool_call_missing",
                    "discarded_response_content": [
                        getattr(message, "content", None)
                        for message in response_messages
                    ],
                },
            )
            return handler(active_request.override(tools=[]))

        manager_middleware.append(suppress_exhausted_search_routes)

    # Keep the counter innermost so transport-level retries are counted too.
    manager_middleware.append(enforce_manager_step_budget)

    @wrap_tool_call
    def capture_tool_execution(request: Any, handler: Any) -> Any:
        from .execution_capture import tool_call
        return tool_call(request,handler)

    manager_middleware.append(capture_tool_execution)

    manager = create_agent(
        chat_model,
        tools=[
            *([create_guideline_reader(role="main_agent", trace=trace,
                main_agent_reads_pdf=config.evidence.full_text_enabled and not comparison_reads_full_text(config))]
              if config.agent.decision_guidelines_enabled else []),
            *candidate_search_tools,
            get_candidate_study,
            *([verify_candidate_study if config.agent.comparison_mode == "pairwise" else compare_candidate_studies]
              if config.agent.comparison_enabled else []),
            check_evidence_coverage,
            *([read_full_text_evidence] if config.evidence.full_text_enabled and not comparison_reads_full_text(config) else []),
        ],
        system_prompt=manager_prompt,
        middleware=manager_middleware,
        response_format=ToolStrategy(MatchDecision),
        name="study_matching_manager",
    )
    started = time.monotonic()
    messages: list[Any] = []
    try:
        result = manager.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Maximum manager model turns: {config.agent.max_steps}. "
                            "Return a terminal structured decision before this budget is exhausted.\n\n"
                            "Incoming publication:\n"
                            + json.dumps(
                                query_view, ensure_ascii=False, sort_keys=True
                            )
                            + ("\n\nRanked candidate study IDs: " + json.dumps(fixed_candidate_ids)
                               if fixed_candidate_ids is not None else "")
                        ),
                    }
                ]
            },
            config={"recursion_limit": LANGGRAPH_RECURSION_SAFETY_LIMIT},
        )
        messages = result.get("messages") or []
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
        final_coverage = evidence_coverage_report(trace, config.evidence)
        trace.record(
            actor="manager",
            event_type="final_decision",
            details={"decision": decision, "evidence_coverage": final_coverage},
        )
    except (APIError, GraphRecursionError, ManagerStepLimitError, ValueError,
            ResponseHandlingException, UnexpectedResponse, TimeoutException, TimeoutError) as exc:
        timed_out = is_request_timeout(exc)
        if isinstance(exc, (ResponseHandlingException, UnexpectedResponse)) and not timed_out:
            raise
        status = "run_failed"
        error = f"{exc.__class__.__name__}: {exc}"
        if timed_out:
            error = f"RequestTimeout: {error}"
        decision = None
        final_coverage = evidence_coverage_report(trace, config.evidence)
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
            "comparison_enabled": config.agent.comparison_enabled,
            "search_calls": trace.search_calls,
            "search_route_calls": dict(sorted(trace.search_route_calls.items())),
            "search_route_pages": {
                route: sorted(pages)
                for route, pages in sorted(trace.search_route_pages.items())
            },
            "maximum_search_depth_per_route": config.agent.max_search_depth,
            "candidate_detail_calls": trace.candidate_detail_calls,
            "comparison_agent_calls": trace.comparison_agent_calls,
            "comparison_model_attempts": trace.comparison_model_attempts,
            "comparison_agent_failures": trace.comparison_agent_failures,
            "comparison_retry_exhaustions": trace.comparison_retry_exhaustions,
            "evidence_coverage_calls": trace.evidence_coverage_calls,
            "full_text_calls": trace.full_text_calls,
            "manager_model_steps": trace.manager_model_steps,
            "terminated_without_search": trace.search_calls == 0,
        },
        "token_usage": _combine_usage(
            _usage_from_messages(messages),
            trace.subagent_token_usage,
        ),
        "search_results": trace.search_results,
        "provenance": {
            "trace_schema_version": TRACE_SCHEMA_VERSION,
            "state": {
                "message_history_scope": "single_query_invocation",
                "persistent_cross_query_memory": False,
                "comparison_subagent_state_isolated": True,
            },
            "events": trace.events,
            "manager_step_count": trace.manager_model_steps,
            "manager_step_log": trace.manager_step_log,
            "manager_observable_model_steps": _observable_model_steps(messages),
            "final_evidence_coverage": final_coverage,
            "scope_note": (
                "Records observable inputs, tool calls/results, structured evidence, "
                "and decisions; hidden chain-of-thought is not recorded."
            ),
        },
    }
