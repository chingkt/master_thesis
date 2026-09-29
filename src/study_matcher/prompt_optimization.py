from __future__ import annotations

import json
import os
import re
import threading
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable, Sequence

from .agent import COMPARISON_PROMPT, MANAGER_PROMPT, create_chat_model, run_query
from .config import MatcherConfig
from .cost import aggregate_token_usage, estimate_cost
from .dataset import (
    load_dataset_candidates,
    proportional_stratified_sample,
    write_sample_dataset,
)
from .failure_analysis import audit_index, audit_retrieval, classify_case
from .io import (
    canonical_json,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    write_json,
    write_jsonl,
    write_text,
)
from .runner import run_sample
from .vector_store import (
    StudyVectorStore,
    build_index,
    collection_name,
    create_embedding_client,
    create_qdrant_client,
)


OPTIMIZATION_SCHEMA_VERSION = "study-matcher-prompt-optimization-v1"
SPLITS = ("train", "validation")


def _run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _split_dir(config: MatcherConfig, split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"Unknown prompt-optimization split: {split}")
    return config.optimization_dataset_dir / split


def _namespace(config: MatcherConfig, split: str) -> str:
    return f"prompt-optimization:{config.prompt_optimization.name}:{split}"


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def prepare_prompt_optimization(config: MatcherConfig) -> dict[str, Any]:
    mvp_manifest_path = config.sample_dir / "manifest.json"
    if not mvp_manifest_path.is_file():
        raise FileNotFoundError(
            "Prepare the fixed MVP test sample before prompt-optimization splits"
        )
    mvp_manifest = read_json(mvp_manifest_path)
    held_out_test_ids = {
        str(value) for value in mvp_manifest.get("selected_study_ids") or []
    }
    candidates, publication_by_id, input_paths = load_dataset_candidates(config)
    available = [
        row for row in candidates if str(row["study_id"]) not in held_out_test_ids
    ]
    settings = config.prompt_optimization
    train = proportional_stratified_sample(
        available,
        settings.train_studies,
        f"{settings.seed}:train",
    )
    train_ids = {str(row["study_id"]) for row in train}
    remaining = [
        row for row in available if str(row["study_id"]) not in train_ids
    ]
    validation = proportional_stratified_sample(
        remaining,
        settings.validation_studies,
        f"{settings.seed}:validation",
    )
    selections = {
        "train": train,
        "validation": validation,
    }
    split_summaries: dict[str, Any] = {}
    for split, selected in selections.items():
        split_summaries[split] = write_sample_dataset(
            config,
            selected=selected,
            publication_by_id=publication_by_id,
            output_dir=_split_dir(config, split),
            sample_name=f"{settings.name}:{split}",
            seed=f"{settings.seed}:{split}",
            input_paths=input_paths,
            extra_manifest={
                "split": split,
                "held_out_test_manifest_sha256": sha256_file(mvp_manifest_path),
            },
        )

    split_ids = {
        split: {
            str(value)
            for value in read_json(_split_dir(config, split) / "manifest.json").get(
                "selected_study_ids"
            )
            or []
        }
        for split in SPLITS
    }
    if split_ids["train"] & split_ids["validation"]:
        raise ValueError("Prompt-optimization train and validation studies overlap")
    if held_out_test_ids & (split_ids["train"] | split_ids["validation"]):
        raise ValueError("Prompt-optimization studies overlap the held-out MVP test set")
    manifest = {
        "schema_version": OPTIMIZATION_SCHEMA_VERSION,
        "name": settings.name,
        "seed": settings.seed,
        "config_hash": config.config_hash,
        "held_out_test_sample": config.sample.name,
        "held_out_test_study_count": len(held_out_test_ids),
        "held_out_test_manifest_sha256": sha256_file(mvp_manifest_path),
        "study_disjoint": True,
        "split_study_ids": {
            split: sorted(values) for split, values in split_ids.items()
        },
        "split_summaries": split_summaries,
        "input_sha256": {
            name: sha256_file(path) for name, path in sorted(input_paths.items())
        },
    }
    write_json(config.optimization_dataset_dir / "manifest.json", manifest)
    return manifest


def index_prompt_optimization(
    config: MatcherConfig,
    *,
    embedding_client: Any = None,
    qdrant_client: Any = None,
) -> dict[str, Any]:
    dataset_manifest = config.optimization_dataset_dir / "manifest.json"
    if not dataset_manifest.is_file():
        raise FileNotFoundError("Run optimize-prepare before optimize-index")
    embedder = embedding_client or create_embedding_client(config)
    client = qdrant_client or create_qdrant_client(config)
    results: dict[str, Any] = {}
    for split in SPLITS:
        split_dir = _split_dir(config, split)
        namespace = _namespace(config, split)
        index_summary = build_index(
            config,
            embedding_client=embedder,
            qdrant_client=client,
            sample_dir=split_dir,
            collection_namespace=namespace,
        )
        publications = {
            str(row["publication_id"]): row
            for row in read_jsonl(split_dir / "publication_profiles.jsonl")
        }
        studies = {
            str(row["study_id"]): row
            for row in read_jsonl(split_dir / "study_profiles.jsonl")
        }
        queries = list(read_jsonl(split_dir / "benchmark_queries.jsonl"))
        store = StudyVectorStore(
            config,
            qdrant_client=client,
            embedding_client=embedder,
            collection_namespace=namespace,
        )
        store.configure_profiles(publications, studies)
        index_records = audit_index(queries, studies, publications, store)
        audit_depth = min(config.failure_analysis.audit_top_k, len(studies))
        retrieval_records = audit_retrieval(
            queries,
            publications,
            store,
            audit_top_k=audit_depth,
        )
        index_by_id = {str(row["query_id"]): row for row in index_records}
        retrieval_by_id = {
            str(row["query_id"]): row for row in retrieval_records
        }
        examples: list[dict[str, Any]] = []
        for query in queries:
            query_id = str(query["query_id"])
            index_record = index_by_id[query_id]
            retrieval_record = retrieval_by_id[query_id]
            expected_existing = query["expected_decision"] == "match_existing"
            eligible = bool(index_record["benchmark_valid_for_automatic_analysis"])
            if expected_existing:
                rank = retrieval_record.get("target_rank")
                eligible = eligible and rank is not None and int(rank) <= config.agent.max_top_k
            examples.append(
                {
                    "example_id": f"{split}:{query_id}",
                    "query_id": query_id,
                    "split": split,
                    "optimization_eligible": eligible,
                    "exclusion_reason": None
                    if eligible
                    else "invalid_benchmark_or_target_outside_agent_search_limit",
                }
            )
        write_jsonl(split_dir / "index_audit.jsonl", index_records)
        write_jsonl(split_dir / "retrieval_audit.jsonl", retrieval_records)
        write_jsonl(split_dir / "optimization_examples.jsonl", examples)
        results[split] = {
            **index_summary,
            "audit_top_k": audit_depth,
            "optimization_eligible_query_count": sum(
                bool(row["optimization_eligible"]) for row in examples
            ),
            "optimization_excluded_query_count": sum(
                not bool(row["optimization_eligible"]) for row in examples
            ),
        }
    summary = {
        "schema_version": OPTIMIZATION_SCHEMA_VERSION,
        "config_hash": config.config_hash,
        "splits": results,
    }
    write_json(config.optimization_dataset_dir / "index_summary.json", summary)
    return summary


def validate_manager_prompt(
    prompt: str,
    *,
    max_chars: int,
    forbidden_identifiers: Sequence[str] = (),
) -> list[str]:
    errors: list[str] = []
    if not isinstance(prompt, str) or not prompt.strip():
        return ["candidate prompt is empty"]
    if len(prompt) > max_chars:
        errors.append(f"candidate prompt exceeds {max_chars} characters")
    folded = prompt.casefold()
    leaked = [value for value in forbidden_identifiers if value.casefold() in folded]
    if leaked:
        errors.append("candidate prompt contains dataset-specific identifiers")
    if re.search(r"\b(return|provide|output|assign)\b.{0,30}\bconfidence\b", folded):
        errors.append("candidate prompt requests a confidence value")
    return errors


class PromptOptimizationEvaluator:
    def __init__(
        self,
        config: MatcherConfig,
        run_dir: Path,
        *,
        model: Any = None,
        qdrant_client: Any = None,
        query_runner: Callable[..., dict[str, Any]] = run_query,
    ) -> None:
        self.config = config
        self.run_dir = run_dir
        self.model = model or create_chat_model(config)
        self.qdrant_client = qdrant_client or create_qdrant_client(config)
        self.query_runner = query_runner
        self.lock = threading.Lock()
        self.records_path = run_dir / "metric_evaluations.jsonl"
        self.contexts: dict[str, dict[str, Any]] = {}
        forbidden: set[str] = set()
        for split in SPLITS:
            split_dir = _split_dir(config, split)
            publications = {
                str(row["publication_id"]): row
                for row in read_jsonl(split_dir / "publication_profiles.jsonl")
            }
            studies = {
                str(row["study_id"]): row
                for row in read_jsonl(split_dir / "study_profiles.jsonl")
            }
            queries = {
                str(row["query_id"]): row
                for row in read_jsonl(split_dir / "benchmark_queries.jsonl")
            }
            index_records = {
                str(row["query_id"]): row
                for row in read_jsonl(split_dir / "index_audit.jsonl")
            }
            retrieval_records = {
                str(row["query_id"]): row
                for row in read_jsonl(split_dir / "retrieval_audit.jsonl")
            }
            store = StudyVectorStore(
                config,
                qdrant_client=self.qdrant_client,
                collection_namespace=_namespace(config, split),
            )
            store.configure_profiles(publications, studies)
            self.contexts[split] = {
                "publications": publications,
                "studies": studies,
                "queries": queries,
                "index": index_records,
                "retrieval": retrieval_records,
                "store": store,
            }
            forbidden.update(publications)
            forbidden.update(studies)
            for profile in publications.values():
                forbidden.update(
                    str(value)
                    for value in profile.get("registration_ids") or []
                    if value
                )
                if profile.get("trial_registration_id"):
                    forbidden.add(str(profile["trial_registration_id"]))
        self.forbidden_identifiers = tuple(sorted(forbidden, key=len, reverse=True))

    def _append_record(self, record: dict[str, Any]) -> None:
        with self.lock:
            self.records_path.parent.mkdir(parents=True, exist_ok=True)
            with self.records_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(canonical_json(record) + "\n")
                handle.flush()
                os.fsync(handle.fileno())

    def __call__(
        self, candidate: str, example: dict[str, Any]
    ) -> tuple[float, dict[str, Any]]:
        errors = validate_manager_prompt(
            candidate,
            max_chars=self.config.prompt_optimization.max_prompt_chars,
            forbidden_identifiers=self.forbidden_identifiers,
        )
        if errors:
            self._append_record(
                {
                    "candidate_sha256": sha256_text(candidate),
                    "example_id": example.get("example_id"),
                    "split": example.get("split"),
                    "query_id": example.get("query_id"),
                    "score": -1.0,
                    "status": "invalid_prompt",
                    "guardrail_errors": errors,
                    "tool_usage": {},
                    "token_usage": {},
                    "latency_seconds": 0.0,
                }
            )
            return -1.0, {
                "outcome": "invalid_prompt",
                "errors": errors,
                "guidance": "Keep the prompt general and preserve the configured output schema.",
            }
        split = str(example["split"])
        query_id = str(example["query_id"])
        context = self.contexts[split]
        query = context["queries"][query_id]
        publication = context["publications"][str(query["query_publication_id"])]
        result = self.query_runner(
            self.config,
            publication,
            context["studies"],
            context["publications"],
            context["store"],
            model=self.model,
            manager_prompt=candidate,
            comparison_prompt=COMPARISON_PROMPT,
        )
        prediction = {
            "query_id": query_id,
            "query_publication_id": query["query_publication_id"],
            **result,
        }
        case = classify_case(
            query,
            prediction,
            prediction,
            context["index"][query_id],
            context["retrieval"][query_id],
            agent_max_search_depth=self.config.agent.max_search_depth,
            manual_review_all_failures=False,
        )
        if case["outcome"] == "correct":
            score = 1.0
        elif case["outcome"] == "missed_existing_study":
            score = 0.0
        else:
            score = -1.0
        evidence = case.get("evidence") or {}
        side_info = {
            "expected_decision_type": query["expected_decision"],
            "outcome": case["outcome"],
            "failure_cause": case.get("primary_cause"),
            "failure_subtype": case.get("subtype"),
            "target_retrieval_rank": evidence.get("target_rank"),
            "target_disclosed": evidence.get("target_disclosed"),
            "target_inspected": evidence.get("target_inspected"),
            "target_compared": evidence.get("target_compared"),
            "search_calls": int((result.get("tool_usage") or {}).get("search_calls") or 0),
            "comparison_calls": int(
                (result.get("tool_usage") or {}).get("comparison_agent_calls") or 0
            ),
            "latency_seconds": result.get("latency_seconds"),
            "total_tokens": int(
                (result.get("token_usage") or {}).get("total_tokens")
                or (
                    int((result.get("token_usage") or {}).get("input_tokens") or 0)
                    + int((result.get("token_usage") or {}).get("output_tokens") or 0)
                )
            ),
            "guidance": (
                "Improve general decision and tool-use instructions for this failure mode; "
                "do not encode study, publication, or registry identifiers."
                if score < 1
                else "Preserve the general behavior that produced this correct decision."
            ),
        }
        local_record = {
            "candidate_sha256": sha256_text(candidate),
            "example_id": example["example_id"],
            "split": split,
            "query_id": query_id,
            "score": score,
            "diagnosis": case,
            "tool_usage": result.get("tool_usage") or {},
            "token_usage": result.get("token_usage") or {},
            "latency_seconds": result.get("latency_seconds"),
            "status": result.get("status"),
        }
        self._append_record(local_record)
        return score, side_info


def _eligible_examples(config: MatcherConfig, split: str) -> list[dict[str, Any]]:
    path = _split_dir(config, split) / "optimization_examples.jsonl"
    if not path.is_file():
        raise FileNotFoundError("Run optimize-index before optimize-prompt")
    return [row for row in read_jsonl(path) if row.get("optimization_eligible")]


def run_prompt_optimization(
    config: MatcherConfig,
    *,
    run_id: str | None = None,
    max_metric_calls: int | None = None,
    optimizer: Callable[..., Any] | None = None,
    model: Any = None,
    qdrant_client: Any = None,
    query_runner: Callable[..., dict[str, Any]] = run_query,
) -> dict[str, Any]:
    settings = config.prompt_optimization
    if optimizer is None and not settings.reflection_model:
        raise ValueError(
            "GEPA_REFLECTION_MODEL must be configured, for example openai/<model>"
        )
    active_run_id = run_id or _run_id()
    run_dir = config.optimization_runs_dir / active_run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError(f"Prompt-optimization run already exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    train = _eligible_examples(config, "train")
    validation = _eligible_examples(config, "validation")
    budget = int(max_metric_calls or settings.max_metric_calls)
    if budget <= 0:
        raise ValueError("Prompt-optimization metric-call budget must be positive")
    if optimizer is None and budget <= len(validation):
        raise ValueError(
            "Prompt-optimization budget must exceed the initial full validation "
            f"evaluation ({len(validation)} metric calls)"
        )
    provenance = {
        "schema_version": OPTIMIZATION_SCHEMA_VERSION,
        "run_id": active_run_id,
        "config_hash": config.config_hash,
        "gepa_version": _package_version("gepa"),
        "litellm_version": _package_version("litellm"),
        "task_model": {
            "provider": config.agent.provider,
            "model": config.agent.model,
        },
        "reflection_model": settings.reflection_model or "injected-test-optimizer",
        "manager_seed_prompt_sha256": sha256_text(MANAGER_PROMPT),
        "comparison_prompt_sha256": sha256_text(COMPARISON_PROMPT),
        "train_example_ids": [row["example_id"] for row in train],
        "validation_example_ids": [row["example_id"] for row in validation],
        "held_out_test_study_ids": read_json(
            config.sample_dir / "manifest.json"
        ).get("selected_study_ids")
        or [],
        "max_metric_calls": budget,
        "engine": {
            "max_workers": settings.max_workers,
            "max_candidate_proposals": settings.max_candidate_proposals,
            "cache_evaluation": settings.cache_evaluation,
            "reflection_minibatch_size": settings.reflection_minibatch_size,
            "skip_perfect_score": settings.skip_perfect_score,
            "max_prompt_chars": settings.max_prompt_chars,
        },
        "input_sha256": {
            f"{split}/{name}": sha256_file(_split_dir(config, split) / name)
            for split in SPLITS
            for name in (
                "manifest.json",
                "optimization_examples.jsonl",
                "index_audit.jsonl",
                "retrieval_audit.jsonl",
            )
        },
    }
    write_json(run_dir / "provenance_manifest.json", provenance)
    write_text(run_dir / "seed_prompt.txt", MANAGER_PROMPT)
    evaluator = PromptOptimizationEvaluator(
        config,
        run_dir,
        model=model,
        qdrant_client=qdrant_client,
        query_runner=query_runner,
    )
    gepa_config: Any = None
    if optimizer is None:
        try:
            from gepa.optimize_anything import (
                EngineConfig,
                GEPAConfig,
                ReflectionConfig,
                optimize_anything,
            )
        except ImportError as exc:
            raise ValueError(
                "Install prompt-optimization dependencies from requirements-optimizer.txt"
            ) from exc
        optimizer = optimize_anything
        gepa_config = GEPAConfig(
            engine=EngineConfig(
                run_dir=str(run_dir / "gepa"),
                seed=int(sha256_text(settings.seed)[:8], 16),
                max_metric_calls=budget,
                max_candidate_proposals=settings.max_candidate_proposals,
                parallel=settings.max_workers > 1,
                max_workers=settings.max_workers,
                cache_evaluation=settings.cache_evaluation,
                capture_stdio=False,
            ),
            reflection=ReflectionConfig(
                reflection_lm=settings.reflection_model,
                reflection_minibatch_size=settings.reflection_minibatch_size,
                skip_perfect_score=settings.skip_perfect_score,
                perfect_score=1.0 if settings.skip_perfect_score else None,
            ),
        )
        result = optimizer(
            seed_candidate=MANAGER_PROMPT,
            evaluator=evaluator,
            dataset=train,
            valset=validation,
            objective=(
                "Maximize exact publication-to-study assignment accuracy while avoiding "
                "false matches and preserving autonomous, evidence-based tool use."
            ),
            background=(
                "The manager receives one biomedical publication and may search publication "
                "embeddings grouped by study, inspect candidates, and invoke a fixed comparison "
                "subagent. The 100-study MVP benchmark is held out from optimization."
            ),
            config=gepa_config,
        )
    else:
        result = optimizer(
            seed_candidate=MANAGER_PROMPT,
            evaluator=evaluator,
            dataset=train,
            valset=validation,
            objective="exact study matching",
            background="study-disjoint prompt optimization",
            config=None,
        )
    best_prompt = result.best_candidate
    if not isinstance(best_prompt, str):
        raise ValueError("GEPA returned a non-string manager prompt")
    prompt_errors = validate_manager_prompt(
        best_prompt,
        max_chars=settings.max_prompt_chars,
        forbidden_identifiers=evaluator.forbidden_identifiers,
    )
    if prompt_errors:
        raise ValueError("GEPA best prompt failed guardrails: " + "; ".join(prompt_errors))
    write_text(run_dir / "best_prompt.txt", best_prompt)
    raw_result = result.to_dict() if hasattr(result, "to_dict") else {}
    write_json(run_dir / "gepa_result.json", raw_result)
    records = (
        list(read_jsonl(run_dir / "metric_evaluations.jsonl"))
        if (run_dir / "metric_evaluations.jsonl").is_file()
        else []
    )
    token_usage = aggregate_token_usage(records)
    task_cost = estimate_cost(config, token_usage=token_usage)
    reflection_lm = (
        getattr(getattr(gepa_config, "reflection", None), "reflection_lm", None)
        if gepa_config is not None
        else None
    )
    reflection_cost = {
        "model": settings.reflection_model or "injected-test-optimizer",
        "input_tokens": int(getattr(reflection_lm, "total_tokens_in", 0) or 0),
        "output_tokens": int(getattr(reflection_lm, "total_tokens_out", 0) or 0),
        "provider_reported_cost_usd": round(
            float(getattr(reflection_lm, "total_cost", 0.0) or 0.0), 8
        ),
        "cost_available": reflection_lm is not None
        and hasattr(reflection_lm, "total_cost"),
    }
    cost = {
        "task_model": task_cost,
        "reflection_model": reflection_cost,
        "estimated_total_cost_usd": round(
            float(task_cost["estimated_total_cost_usd"])
            + float(reflection_cost["provider_reported_cost_usd"]),
            8,
        ),
        "estimate_not_invoice": True,
    }
    write_json(run_dir / "cost_estimate.json", cost)
    summary = {
        "schema_version": OPTIMIZATION_SCHEMA_VERSION,
        "run_id": active_run_id,
        "seed_prompt_sha256": sha256_text(MANAGER_PROMPT),
        "best_prompt_sha256": sha256_text(best_prompt),
        "best_validation_score": (
            float(result.val_aggregate_scores[result.best_idx])
            if getattr(result, "val_aggregate_scores", None)
            else None
        ),
        "candidate_count": int(getattr(result, "num_candidates", 0)),
        "total_metric_calls": getattr(result, "total_metric_calls", len(records)),
        "recorded_metric_evaluation_count": len(records),
        "recorded_outcomes": dict(
            sorted(
                Counter(
                    str((row.get("diagnosis") or {}).get("outcome"))
                    for row in records
                ).items()
            )
        ),
        "estimated_cost": cost,
        "held_out_test_evaluated": False,
    }
    write_json(run_dir / "optimization_summary.json", summary)
    write_json(config.optimization_runs_dir / "latest_run.json", {"run_id": active_run_id})
    return summary


def resolve_optimization_run(config: MatcherConfig, run: str) -> Path:
    if run == "latest":
        pointer = config.optimization_runs_dir / "latest_run.json"
        if not pointer.is_file():
            raise FileNotFoundError("No latest prompt-optimization run is recorded")
        run = str(read_json(pointer)["run_id"])
    run_dir = config.optimization_runs_dir / run
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Prompt-optimization run not found: {run_dir}")
    return run_dir


def evaluate_optimized_prompt(
    config: MatcherConfig,
    *,
    optimization_run: str = "latest",
    run_id: str | None = None,
    model: Any = None,
    vector_store: StudyVectorStore | None = None,
) -> dict[str, Any]:
    optimization_dir = resolve_optimization_run(config, optimization_run)
    best_prompt_path = optimization_dir / "best_prompt.txt"
    if not best_prompt_path.is_file():
        raise FileNotFoundError(f"Optimized prompt not found: {best_prompt_path}")
    best_prompt = best_prompt_path.read_text(encoding="utf-8")
    active_run_id = run_id or f"optimized-{optimization_dir.name}-{_run_id()}"
    manifest = run_sample(
        config,
        run_id=active_run_id,
        resume=False,
        vector_store=vector_store,
        model=model,
        manager_prompt=best_prompt,
        comparison_prompt=COMPARISON_PROMPT,
    )
    manifest["prompt_optimization_run"] = optimization_dir.name
    manifest["prompt_optimization_summary_sha256"] = sha256_file(
        optimization_dir / "optimization_summary.json"
    )
    write_json(config.runs_dir / active_run_id / "run_manifest.json", manifest)
    return manifest
