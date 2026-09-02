from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from .config import MatcherConfig, load_config
from .cost import estimate_run_cost
from .dataset import prepare_mvp_dataset
from .failure_analysis import diagnose_run
from .io import read_json, read_jsonl, write_json
from .metrics import evaluate_predictions
from .runner import inspect_query_trace, resolve_run_dir, run_sample
from .prompt_optimization import (
    evaluate_optimized_prompt,
    index_prompt_optimization,
    prepare_prompt_optimization,
    run_prompt_optimization,
)
from .vector_store import build_index, collection_name, create_qdrant_client
from .visualize import generate_run_visualizations


def verify(config: MatcherConfig) -> tuple[dict[str, Any], bool]:
    checks: dict[str, Any] = {}
    required_files = (
        config.paths.final_dir / "selected_evaluation_dataset.jsonl",
        config.paths.final_dir / "publications.jsonl",
    )
    checks["stage_07_inputs"] = {
        "ok": all(path.is_file() for path in required_files),
        "paths": [str(path) for path in required_files],
    }
    checks["openai_embedding_credentials"] = {
        "ok": bool(os.environ.get("OPENAI_API_KEY")),
        "message": "OPENAI_API_KEY is configured"
        if os.environ.get("OPENAI_API_KEY")
        else "OPENAI_API_KEY is missing; prepare remains available offline",
    }
    checks["llm_configuration"] = {
        "ok": bool(config.agent.provider and config.agent.model),
        "provider": config.agent.provider or None,
        "model": config.agent.model or None,
        "message": "LLM provider and model are configured"
        if config.agent.provider and config.agent.model
        else "Set MATCHER_LLM_PROVIDER and MATCHER_LLM_MODEL before running the agent",
    }
    try:
        client = create_qdrant_client(config)
        collections = client.get_collections()
        checks["qdrant"] = {
            "ok": True,
            "url": config.qdrant.url,
            "collection_count": len(collections.collections),
            "mvp_collection": collection_name(config),
        }
    except Exception as exc:
        checks["qdrant"] = {
            "ok": False,
            "url": config.qdrant.url,
            "message": f"{exc.__class__.__name__}: {exc}",
        }
    sample_manifest = config.sample_dir / "manifest.json"
    checks["prepared_sample"] = {
        "ok": sample_manifest.is_file(),
        "path": str(sample_manifest),
    }
    checks["prompt_optimization"] = {
        "gepa_installed": importlib.util.find_spec("gepa") is not None,
        "litellm_installed": importlib.util.find_spec("litellm") is not None,
        "reflection_model": config.prompt_optimization.reflection_model or None,
        "reflection_model_configured": bool(
            config.prompt_optimization.reflection_model
        ),
        "message": (
            "Prompt optimization is configured"
            if config.prompt_optimization.reflection_model
            else "Set GEPA_REFLECTION_MODEL before optimize-prompt"
        ),
    }
    required_ok = checks["stage_07_inputs"]["ok"]
    ready_for_live = all(
        checks[name]["ok"]
        for name in ("stage_07_inputs", "openai_embedding_credentials", "llm_configuration", "qdrant")
    )
    prompt_check = checks["prompt_optimization"]
    prompt_optimization_ready = bool(
        ready_for_live
        and prompt_check["gepa_installed"]
        and prompt_check["litellm_installed"]
        and prompt_check["reflection_model_configured"]
    )
    return {
        "checks": checks,
        "offline_prepare_ready": required_ok,
        "live_run_ready": ready_for_live,
        "prompt_optimization_ready": prompt_optimization_ready,
    }, required_ok


def evaluate_run(config: MatcherConfig, run: str) -> dict[str, Any]:
    run_dir = resolve_run_dir(config, run)
    queries = list(read_jsonl(config.sample_dir / "benchmark_queries.jsonl"))
    run_manifest_path = run_dir / "run_manifest.json"
    if run_manifest_path.is_file():
        run_query_ids = {
            str(value) for value in read_json(run_manifest_path).get("query_ids") or []
        }
        if run_query_ids:
            queries = [
                query
                for query in queries
                if str(query["query_id"]) in run_query_ids
            ]
    predictions = list(read_jsonl(run_dir / "predictions.jsonl"))
    metrics = evaluate_predictions(queries, predictions)
    tool_counts = Counter()
    token_counts = Counter()
    latencies: list[float] = []
    for row in predictions:
        usage = row.get("tool_usage") or {}
        tool_counts["search_calls"] += int(usage.get("search_calls") or 0)
        tool_counts["candidate_detail_calls"] += int(usage.get("candidate_detail_calls") or 0)
        tool_counts["comparison_agent_calls"] += int(usage.get("comparison_agent_calls") or 0)
        tool_counts["terminated_without_search"] += bool(usage.get("terminated_without_search"))
        tool_counts["reached_step_limit"] += "GraphRecursionError" in str(row.get("error") or "")
        for key, value in (row.get("token_usage") or {}).items():
            token_counts[key] += int(value or 0)
        if row.get("latency_seconds") is not None:
            latencies.append(float(row["latency_seconds"]))
    sorted_latencies = sorted(latencies)
    p95_index = max(0, (95 * len(sorted_latencies) + 99) // 100 - 1)
    latency_summary = {
        "count": len(sorted_latencies),
        "total_seconds": round(sum(sorted_latencies), 6),
        "mean_seconds": round(statistics.fmean(sorted_latencies), 6)
        if sorted_latencies
        else 0.0,
        "median_seconds": round(statistics.median(sorted_latencies), 6)
        if sorted_latencies
        else 0.0,
        "p95_seconds": round(sorted_latencies[p95_index], 6)
        if sorted_latencies
        else 0.0,
        "min_seconds": round(sorted_latencies[0], 6) if sorted_latencies else 0.0,
        "max_seconds": round(sorted_latencies[-1], 6) if sorted_latencies else 0.0,
    }
    retrieval_path = run_dir / "retrieval_metrics.json"
    cost_estimate = estimate_run_cost(config, run_dir.name)
    report = {
        "run_id": run_dir.name,
        "matching_metrics": metrics,
        "retrieval_metrics": read_json(retrieval_path) if retrieval_path.is_file() else None,
        "tool_usage": dict(sorted(tool_counts.items())),
        "token_usage": dict(sorted(token_counts.items())),
        "latency": latency_summary,
        "estimated_cost": cost_estimate,
    }
    failure_summary_path = run_dir / "failure_summary.json"
    if failure_summary_path.is_file():
        report["failure_analysis"] = read_json(failure_summary_path)
    write_json(run_dir / "metrics.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Agentic Cochrane publication-to-study matcher")
    subparsers = parser.add_subparsers(dest="command", required=True)
    def command(name: str, help_text: str) -> argparse.ArgumentParser:
        child = subparsers.add_parser(name, help=help_text)
        child.add_argument("--config", default="matcher.toml")
        return child

    command("verify", "Validate inputs, credentials, and Qdrant availability")
    command("prepare", "Build the deterministic offline MVP sample")
    command("index", "Embed and index the prepared sample in Qdrant")
    run_parser = command("run", "Run the LangChain manager over the sample")
    run_parser.add_argument("--sample", default="mvp")
    run_parser.add_argument("--run-id")
    run_parser.add_argument("--no-resume", action="store_true")
    run_parser.add_argument(
        "--query-id",
        action="append",
        help="Run only this benchmark query ID; repeat to select multiple queries",
    )
    run_parser.add_argument(
        "--manager-prompt",
        type=Path,
        help="Use a manager system prompt from this UTF-8 text file",
    )
    evaluate_parser = command("evaluate", "Evaluate a completed matcher run")
    evaluate_parser.add_argument("--run", default="latest")
    diagnose_parser = command(
        "diagnose", "Audit retrieval and classify matcher failures without model calls"
    )
    diagnose_parser.add_argument("--run", default="latest")
    diagnose_parser.add_argument("--audit-depth", type=int)
    cost_parser = command("cost", "Estimate token-based API cost for a matcher run")
    cost_parser.add_argument("--run", default="latest")
    trace_parser = command("trace", "Inspect one query's observable provenance")
    trace_parser.add_argument("--run", default="latest")
    trace_parser.add_argument("--query-id", required=True)
    visualize_parser = command("visualize", "Generate metrics and case-study SVGs")
    visualize_parser.add_argument("--run", default="latest")
    command(
        "optimize-prepare",
        "Build study-disjoint prompt-optimization train and validation samples",
    )
    command(
        "optimize-index",
        "Embed and audit prompt-optimization train and validation samples",
    )
    optimize_parser = command(
        "optimize-prompt", "Optimize the manager prompt with direct GEPA"
    )
    optimize_parser.add_argument("--run-id")
    optimize_parser.add_argument("--budget", type=int)
    optimized_evaluation_parser = command(
        "optimize-evaluate", "Evaluate an optimized prompt on the held-out MVP test set"
    )
    optimized_evaluation_parser.add_argument(
        "--optimization-run", default="latest"
    )
    optimized_evaluation_parser.add_argument("--run-id")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "verify":
            result, ok = verify(config)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if ok else 1
        if args.command == "prepare":
            print(json.dumps(prepare_mvp_dataset(config), indent=2, sort_keys=True))
            return 0
        if args.command == "index":
            if not os.environ.get("OPENAI_API_KEY"):
                raise ValueError("OPENAI_API_KEY is required for indexing")
            print(json.dumps(build_index(config), indent=2, sort_keys=True))
            return 0
        if args.command == "run":
            if args.sample != config.sample.name:
                raise ValueError(
                    f"Configured sample is {config.sample.name!r}, not {args.sample!r}"
                )
            manager_prompt = (
                args.manager_prompt.read_text(encoding="utf-8")
                if args.manager_prompt
                else None
            )
            run_arguments: dict[str, Any] = {}
            if manager_prompt is not None:
                run_arguments["manager_prompt"] = manager_prompt
            print(
                json.dumps(
                    run_sample(
                        config,
                        run_id=args.run_id,
                        resume=not args.no_resume,
                        query_ids=set(args.query_id) if args.query_id else None,
                        **run_arguments,
                    ),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "optimize-prepare":
            print(
                json.dumps(
                    prepare_prompt_optimization(config), indent=2, sort_keys=True
                )
            )
            return 0
        if args.command == "optimize-index":
            if not os.environ.get("OPENAI_API_KEY"):
                raise ValueError("OPENAI_API_KEY is required for optimization indexing")
            print(
                json.dumps(
                    index_prompt_optimization(config), indent=2, sort_keys=True
                )
            )
            return 0
        if args.command == "optimize-prompt":
            if not os.environ.get("OPENAI_API_KEY"):
                raise ValueError("OPENAI_API_KEY is required for prompt optimization")
            print(
                json.dumps(
                    run_prompt_optimization(
                        config,
                        run_id=args.run_id,
                        max_metric_calls=args.budget,
                    ),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "optimize-evaluate":
            manifest = evaluate_optimized_prompt(
                config,
                optimization_run=args.optimization_run,
                run_id=args.run_id,
            )
            report = evaluate_run(config, manifest["run_id"])
            visualizations = generate_run_visualizations(
                config, run=manifest["run_id"]
            )
            report["visualizations"] = visualizations
            write_json(config.runs_dir / manifest["run_id"] / "metrics.json", report)
            print(
                json.dumps(
                    {"run": manifest, "evaluation": report},
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "evaluate":
            run_dir = resolve_run_dir(config, args.run)
            if not (run_dir / "failure_summary.json").is_file():
                diagnose_run(config, run_dir)
            report = evaluate_run(config, args.run)
            visualizations = generate_run_visualizations(config, run=args.run)
            report["visualizations"] = visualizations
            write_json(run_dir / "metrics.json", report)
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0
        if args.command == "diagnose":
            run_dir = resolve_run_dir(config, args.run)
            print(
                json.dumps(
                    diagnose_run(
                        config,
                        run_dir,
                        audit_top_k=args.audit_depth,
                    ),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "cost":
            print(json.dumps(estimate_run_cost(config, args.run), indent=2, sort_keys=True))
            return 0
        if args.command == "trace":
            print(
                json.dumps(
                    inspect_query_trace(
                        config,
                        run=args.run,
                        query_id=args.query_id,
                    ),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "visualize":
            print(
                json.dumps(
                    generate_run_visualizations(config, run=args.run),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        raise AssertionError(f"Unhandled command: {args.command}")
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
