from __future__ import annotations

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .agent import (
    COMPARISON_PROMPT,
    COMPARISON_PROMPT_VERSION,
    LANGGRAPH_RECURSION_SAFETY_LIMIT,
    MANAGER_PROMPT,
    MANAGER_PROMPT_VERSION,
    TRACE_SCHEMA_VERSION,
    create_chat_model,
    effective_manager_prompt,
    effective_comparison_prompt,
    run_query,
)
from .config import MatcherConfig
from .failure_analysis import diagnose_run
from .io import canonical_json, read_json, read_jsonl, sha256_file, sha256_text, write_json
from .retrieval import (
    IDENTIFIER_NORMALIZATION_VERSION,
    LEXICAL_TOKENIZER_VERSION,
    RETRIEVAL_SCHEMA_VERSION,
)
from .reports import write_rationale_reports
from .vector_store import StudyVectorStore, collection_name, retrieval_audit


def _run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _load_profiles(
    config: MatcherConfig,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    publications = {
        str(row["publication_id"]): row
        for row in read_jsonl(config.sample_dir / "publication_profiles.jsonl")
    }
    studies = {
        str(row["study_id"]): row
        for row in read_jsonl(config.sample_dir / "study_profiles.jsonl")
    }
    queries = list(read_jsonl(config.sample_dir / "benchmark_queries.jsonl"))
    return publications, studies, queries


def _dependency_versions() -> dict[str, str]:
    packages = (
        "langchain",
        "langchain-openai",
        "langgraph",
        "openai",
        "qdrant-client",
        "pydantic",
    )
    result: dict[str, str] = {}
    for package in packages:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "not-installed"
    return result


def _git_state(root: Path) -> dict[str, Any]:
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"revision": revision, "worktree_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"revision": None, "worktree_dirty": None}


def _hashed_files(paths: list[Path], root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root) if path.is_relative_to(root) else path): sha256_file(path)
        for path in paths
        if path.is_file()
    }


def _run_provenance_manifest(
    config: MatcherConfig,
    *,
    run_id: str,
    manager_prompt: str,
    comparison_prompt: str,
    capture_raw: bool = False,
) -> dict[str, Any]:
    root = config.config_path.parent
    manager_prompt = effective_manager_prompt(config, manager_prompt)
    comparison_prompt = effective_comparison_prompt(config, comparison_prompt)
    sample_inputs = [
        config.sample_dir / name
        for name in (
            "manifest.json",
            "study_profiles.jsonl",
            "publication_profiles.jsonl",
            "benchmark_queries.jsonl",
            "index_manifest.json",
        )
    ]
    source_files = [
        root / "matcher.py",
        config.config_path,
        *sorted(Path(__file__).resolve().parent.glob("*.py")),
    ]
    return {
        "run_id": run_id,
        "dataset": {
            "name": config.dataset.name,
            "source": config.dataset.source,
        },
        "trace_schema_version": TRACE_SCHEMA_VERSION,
        "measurement_format": "matcher-raw-capture-v1" if capture_raw else "legacy-observable-trace",
        "config_hash": config.config_hash,
        "git": _git_state(root),
        "dependencies": _dependency_versions(),
        "models": {
            "manager": {
                "provider": config.agent.provider,
                "model": config.agent.model,
                "base_url": config.agent.base_url or None,
                "transport": "responses_api"
                if config.agent.use_responses_api
                else "chat_completions",
                "parallel_tool_calls": False
                if config.agent.provider.casefold() in {"openai", "openai_compatible"}
                else None,
                "exhausted_search_route_suppression": bool(
                    config.agent.provider.casefold() == "openai_compatible"
                ),
                "missing_required_tool_retry": bool(
                    config.agent.provider.casefold() == "openai_compatible"
                ),
                "required_decision_field_normalization": bool(
                    config.agent.provider.casefold() == "openai_compatible"
                ),
                "context_compaction_enabled": (
                    config.agent.provider.casefold() == "openai_compatible"
                    and config.agent.context_compaction_enabled
                ),
                "context_window_tokens": config.agent.context_window_tokens or None,
                "context_trigger_tokens": config.agent.context_trigger_tokens or None,
                "context_keep_tool_results": config.agent.context_keep_tool_results,
                "max_output_tokens": config.agent.max_output_tokens or None,
                "reasoning_effort": config.agent.reasoning_effort or None,
            },
            "embedding": {
                "provider": config.embedding.provider,
                "model": config.embedding.model,
                "dimensions": config.embedding.dimensions,
            },
        },
        "qdrant_collection": collection_name(config),
        "retrieval": {
            "schema_version": RETRIEVAL_SCHEMA_VERSION,
            "lexical_tokenizer_version": LEXICAL_TOKENIZER_VERSION,
            "identifier_normalization_version": IDENTIFIER_NORMALIZATION_VERSION,
            "manager_interface": "independent_search_tools",
            "enabled_tools": list(config.retrieval.enabled_routes()),
            "audit_combination": "best_rank_across_enabled_routes",
        },
        "execution": {
            "comparison_enabled": config.agent.comparison_enabled,
            "evaluation_workers": config.agent.evaluation_workers,
            "deterministic_output_order": True,
            "message_history_scope": "single_query_invocation",
            "persistent_cross_query_memory": False,
            "comparison_subagent_state_isolated": True,
            "comparison_max_attempts": config.agent.comparison_max_attempts,
            "comparison_mode": config.agent.comparison_mode,
            "comparison_retry_control": "manual_model_attempt_budget",
            "langgraph_recursion_limit": LANGGRAPH_RECURSION_SAFETY_LIMIT,
        },
        "prompts": {
            "manager": {
                "version": MANAGER_PROMPT_VERSION
                if manager_prompt == MANAGER_PROMPT
                else "custom",
                "sha256": sha256_text(manager_prompt),
                "text": manager_prompt,
            },
            "comparison_subagent": {
                "enabled": config.agent.comparison_enabled,
                "version": COMPARISON_PROMPT_VERSION
                if comparison_prompt == COMPARISON_PROMPT
                else "custom",
                "sha256": sha256_text(comparison_prompt),
                "text": comparison_prompt,
            },
        },
        "input_sha256": _hashed_files(sample_inputs, root),
        "source_sha256": _hashed_files(source_files, root),
        "scope_note": (
            "The event ledger records observable model actions and evidence, "
            "not hidden chain-of-thought."
        ),
    }


def _initialize_run_provenance(
    config: MatcherConfig,
    run_dir: Path,
    run_id: str,
    *,
    manager_prompt: str,
    comparison_prompt: str,
    capture_raw: bool = False,
) -> None:
    path = run_dir / "provenance_manifest.json"
    current = _run_provenance_manifest(
        config,
        run_id=run_id,
        manager_prompt=manager_prompt,
        comparison_prompt=comparison_prompt,
        capture_raw=capture_raw,
    )
    if path.is_file():
        existing = read_json(path)
        if existing.get("config_hash") != current["config_hash"]:
            raise ValueError("Cannot resume matcher run with a different configuration")
        if existing.get("models") != current["models"]:
            raise ValueError("Cannot resume matcher run with different models or endpoints")
        if existing.get("source_sha256") != current["source_sha256"]:
            raise ValueError("Cannot resume matcher run after matcher source code changed")
        if existing.get("prompts") != current["prompts"]:
            raise ValueError("Cannot resume matcher run with different prompts")
        if existing.get('measurement_format','legacy-observable-trace')!=current['measurement_format']:
            raise ValueError('Cannot mix raw-capture formats in one matcher run')
        if capture_raw and existing.get('dependencies')!=current['dependencies']:
            raise ValueError('Cannot resume raw-capture run after dependency versions changed')
        return
    write_json(path, current)


def run_sample(
    config: MatcherConfig,
    *,
    run_id: str | None = None,
    resume: bool = True,
    vector_store: StudyVectorStore | None = None,
    model: Any = None,
    query_ids: set[str] | None = None,
    manager_prompt: str = MANAGER_PROMPT,
    comparison_prompt: str = COMPARISON_PROMPT,
    capture_raw: bool = False,
) -> dict[str, Any]:
    if config.agent.comparison_mode == "pairwise":
        from .pairwise_contract import PAIRWISE_PROMPT, PAIRWISE_MANAGER_PROMPT
        if manager_prompt == MANAGER_PROMPT:
            manager_prompt = PAIRWISE_MANAGER_PROMPT
        if comparison_prompt == COMPARISON_PROMPT:
            comparison_prompt = PAIRWISE_PROMPT
    manager_prompt = effective_manager_prompt(config, manager_prompt)
    comparison_prompt = effective_comparison_prompt(config, comparison_prompt)
    publications, studies, all_queries = _load_profiles(config)
    available_query_ids = {str(query["query_id"]) for query in all_queries}
    requested_query_ids = set(query_ids or available_query_ids)
    unknown_query_ids = requested_query_ids - available_query_ids
    if unknown_query_ids:
        raise ValueError(
            "Unknown benchmark query IDs: " + ", ".join(sorted(unknown_query_ids))
        )
    queries = [
        query
        for query in all_queries
        if str(query["query_id"]) in requested_query_ids
    ]
    active_run_id = run_id or _run_id()
    run_dir = config.runs_dir / active_run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    _initialize_run_provenance(
        config,
        run_dir,
        active_run_id,
        manager_prompt=manager_prompt,
        comparison_prompt=comparison_prompt,
        capture_raw=capture_raw,
    )
    predictions_path = run_dir / "predictions.jsonl"
    traces_path = run_dir / "traces.jsonl"
    if not resume:
        predictions_path.unlink(missing_ok=True)
        traces_path.unlink(missing_ok=True)
    completed: set[str] = set()
    if resume and predictions_path.exists():
        completed = {str(row["query_id"]) for row in read_jsonl(predictions_path)}
    store = vector_store or StudyVectorStore(config)
    configure_profiles = getattr(store, "configure_profiles", None)
    if callable(configure_profiles):
        configure_profiles(publications, studies)
    chat_model = model or create_chat_model(config)
    pending = [
        (index, query)
        for index, query in enumerate(queries, start=1)
        if str(query["query_id"]) not in completed
    ]

    def evaluate_query(
        task: tuple[int, dict[str, Any]],
    ) -> tuple[int, dict[str, Any], dict[str, Any]]:
        index, query = task
        publication = publications[str(query["query_publication_id"])]
        def invoke():
            return run_query(config,publication,studies,publications,store,model=chat_model,
                manager_prompt=manager_prompt,comparison_prompt=comparison_prompt)
        if capture_raw:
            from .execution_capture import recording_case,replay_completed_case,finish_case
            identity={'run_id':active_run_id,'query_id':query['query_id'],'query_publication_id':query['query_publication_id'],
                'config_hash':config.config_hash,'manager_sha256':sha256_text(manager_prompt),
                'comparison_sha256':sha256_text(comparison_prompt)}
            result=replay_completed_case(run_dir,identity)
            if result is None:
                with recording_case(run_dir,identity) as capture:
                    result=finish_case(capture,invoke())
        else:
            result=invoke()
        return index, query, result

    executor: ThreadPoolExecutor | None = None
    try:
        if config.agent.evaluation_workers > 1 and len(pending) > 1:
            executor = ThreadPoolExecutor(
                max_workers=min(config.agent.evaluation_workers, len(pending)),
                thread_name_prefix="matcher-evaluation",
            )
            evaluated = executor.map(evaluate_query, pending)
        else:
            evaluated = map(evaluate_query, pending)
        with (
            predictions_path.open("a", encoding="utf-8", newline="\n") as handle,
            traces_path.open("a", encoding="utf-8", newline="\n") as trace_handle,
        ):
            for finished, (index, query, result) in enumerate(evaluated, start=1):
                query_id = str(query["query_id"])
                row = {
                    "query_id": query_id,
                    "query_publication_id": query["query_publication_id"],
                    **result,
                }
                handle.write(canonical_json(row) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                trace_handle.write(
                    canonical_json(
                        {
                            "query_id": query_id,
                            "query_publication_id": query["query_publication_id"],
                            "status": result["status"],
                            "decision": result["decision"],
                            "error": result["error"],
                            "latency_seconds": result["latency_seconds"],
                            "tool_usage": result["tool_usage"],
                            "token_usage": result["token_usage"],
                            "search_results": result["search_results"],
                            "provenance": result["provenance"],
                        }
                    )
                    + "\n"
                )
                trace_handle.flush()
                os.fsync(trace_handle.fileno())
                print(
                    f"Matcher progress: {len(completed) + finished}/{len(queries)} "
                    f"benchmark_position={index} status={row['status']} "
                    f"search_calls={row['tool_usage']['search_calls']} "
                    f"subagent_calls={row['tool_usage']['comparison_agent_calls']}",
                    flush=True,
                )
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    retrieval = retrieval_audit(config, store, queries=queries)
    write_json(run_dir / "retrieval_metrics.json", retrieval)
    manifest = {
        "run_id": active_run_id,
        "sample_name": config.sample.name,
        "config_hash": config.config_hash,
        "llm_provider": config.agent.provider,
        "llm_model": config.agent.model,
        "query_count": len(queries),
        "query_ids": [str(query["query_id"]) for query in queries],
        "manager_prompt_sha256": sha256_text(manager_prompt),
        "comparison_prompt_sha256": sha256_text(comparison_prompt),
        "evaluation_workers": config.agent.evaluation_workers,
        "prediction_count": sum(1 for _ in read_jsonl(predictions_path)),
        "retrieval_metrics": retrieval,
    }
    write_json(run_dir / "run_manifest.json", manifest)
    diagnosis = diagnose_run(config, run_dir, vector_store=store)
    rationale_paths = write_rationale_reports(
        run_dir,
        queries=queries,
        predictions=list(read_jsonl(predictions_path)),
        traces=list(read_jsonl(traces_path)),
        publications=publications,
    )
    manifest["failure_analysis"] = {
        "schema_version": diagnosis["schema_version"],
        "failure_count": diagnosis["failure_count"],
        "manual_review_required_count": diagnosis["manual_review_required_count"],
    }
    manifest["rationale_report_count"] = len(rationale_paths)
    manifest["rationale_report_directory"] = "rationales"
    write_json(run_dir / "run_manifest.json", manifest)
    write_json(config.runs_dir / "latest_run.json", {"run_id": active_run_id})
    return manifest


def inspect_query_trace(
    config: MatcherConfig, *, run: str, query_id: str
) -> dict[str, Any]:
    run_dir = resolve_run_dir(config, run)

    def find(path: Path) -> dict[str, Any]:
        row = next(
            (item for item in read_jsonl(path) if str(item.get("query_id")) == query_id),
            None,
        )
        if row is None:
            raise ValueError(f"Query {query_id!r} not found in {path}")
        return row

    query = find(config.sample_dir / "benchmark_queries.jsonl")
    prediction = find(run_dir / "predictions.jsonl")
    trace = find(run_dir / "traces.jsonl")
    publication_id = str(query["query_publication_id"])
    publication = next(
        (
            row
            for row in read_jsonl(config.sample_dir / "publication_profiles.jsonl")
            if str(row.get("publication_id")) == publication_id
        ),
        None,
    )
    full = bool((trace.get("provenance") or {}).get("events"))
    manifest_path = run_dir / "provenance_manifest.json"
    return {
        "run_id": run_dir.name,
        "query_id": query_id,
        "provenance_coverage": {
            "level": "full_observable_event_ledger" if full else "partial_legacy_trace",
            "available": [
                "query publication",
                "ranked retrieval results",
                "tool call counts",
                "final structured decision and evidence",
                "token usage and latency",
            ],
            "unavailable_for_legacy_trace": []
            if full
            else [
                "ordered tool invocations",
                "candidate-detail payloads",
                "comparison-subagent structured evidence",
                "provider response identifiers",
            ],
            "hidden_chain_of_thought_recorded": False,
        },
        "query_publication": publication,
        "evaluation_ground_truth_not_seen_by_agent": query,
        "prediction": prediction,
        "trace": trace,
        "run_provenance_manifest": read_json(manifest_path)
        if manifest_path.is_file()
        else None,
    }


def resolve_run_dir(config: MatcherConfig, run: str) -> Path:
    if run == "latest":
        run = str(read_json(config.runs_dir / "latest_run.json")["run_id"])
    path = config.runs_dir / run
    if not path.is_dir():
        raise FileNotFoundError(f"Matcher run not found: {path}")
    return path
