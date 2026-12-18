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
from .dataset import dataset_input_paths, prepare_mvp_dataset
from .failure_analysis import diagnose_run, reclassify_saved_audits
from .io import read_json, read_jsonl, sha256_file, write_json
from .metrics import evaluate_predictions
from .runner import inspect_query_trace, resolve_run_dir, run_sample
from .statistical_comparison import compare_runs
from .prompt_optimization import (
    evaluate_optimized_prompt,
    index_prompt_optimization,
    prepare_prompt_optimization,
    run_prompt_optimization,
)
from .reports import write_rationale_reports
from .vector_store import build_index, collection_name, create_qdrant_client
from .visualize import generate_run_visualizations


def _read_query_id_file(path: Path) -> set[str]:
    payload = read_json(path)
    values = payload.get("query_ids") if isinstance(payload, dict) else payload
    if not isinstance(values, list) or not values:
        raise ValueError(
            f"Query ID file must contain a non-empty JSON array or query_ids array: {path}"
        )
    query_ids = {str(value).strip() for value in values if str(value).strip()}
    if len(query_ids) != len(values):
        raise ValueError(f"Query ID file contains empty or duplicate values: {path}")
    return query_ids


def verify(config: MatcherConfig) -> tuple[dict[str, Any], bool]:
    checks: dict[str, Any] = {}
    required_files = dataset_input_paths(config)
    checks["dataset_input"] = {
        "ok": all(path.is_file() for path in required_files.values()),
        "dataset_name": config.dataset.name,
        "dataset_source": config.dataset.source,
        "paths": {name: str(path) for name, path in required_files.items()},
    }
    checks["openai_embedding_credentials"] = {
        "ok": bool(os.environ.get("OPENROUTER_API_KEY")),
        "message": "OPENROUTER_API_KEY is configured (OpenAI models via OpenRouter)"
        if os.environ.get("OPENROUTER_API_KEY")
        else "OPENROUTER_API_KEY is missing; uncached embeddings and paid reflection need it",
    }
    llm_credential_ok = True
    if config.agent.provider.casefold() == "openai_compatible":
        llm_credential_ok = bool(os.environ.get(config.agent.api_key_env))
    checks["llm_configuration"] = {
        "ok": bool(
            config.agent.provider
            and config.agent.model
            and llm_credential_ok
        ),
        "provider": config.agent.provider or None,
        "model": config.agent.model or None,
        "base_url": config.agent.base_url or None,
        "api_key_env": config.agent.api_key_env
        if config.agent.provider.casefold() == "openai_compatible"
        else None,
        "message": (
            "LLM transport, credentials, provider, and model are configured"
            if config.agent.provider and config.agent.model and llm_credential_ok
            else "Configure the matcher LLM provider, model, endpoint, and credentials"
        ),
    }
    try:
        client = create_qdrant_client(config)
        collections = client.get_collections()
        active_collection = collection_name(config)
        collection_names = {item.name for item in collections.collections}
        checks["qdrant"] = {
            "ok": True,
            "url": config.qdrant.url,
            "collection_count": len(collections.collections),
            "sample_collection": active_collection,
            "sample_collection_exists": active_collection in collection_names,
        }
    except Exception as exc:
        checks["qdrant"] = {
            "ok": False,
            "url": config.qdrant.url,
            "message": f"{exc.__class__.__name__}: {exc}",
        }
    sample_manifest = config.sample_dir / "manifest.json"
    sample_outputs_valid = False
    sample_manifest_error = None
    if sample_manifest.is_file():
        try:
            manifest = read_json(sample_manifest)
            expected_outputs = manifest.get("outputs") or {}
            sample_outputs_valid = bool(expected_outputs) and all(
                (config.sample_dir / name).is_file()
                and sha256_file(config.sample_dir / name) == expected_hash
                for name, expected_hash in expected_outputs.items()
            ) and manifest.get("dataset_source", "cochrane_stage07") == config.dataset.source
        except (OSError, ValueError) as exc:
            sample_manifest_error = f"{exc.__class__.__name__}: {exc}"
    checks["prepared_sample"] = {
        "ok": sample_manifest.is_file() and sample_outputs_valid,
        "path": str(sample_manifest),
        "output_hashes_valid": sample_outputs_valid,
        "message": sample_manifest_error,
    }
    checks["candidate_search_tools"] = {
        "ok": True,
        "enabled": list(config.retrieval.enabled_routes()),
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
    required_ok = checks["dataset_input"]["ok"]
    ready_for_live = all(
        checks[name]["ok"]
        for name in (
            "dataset_input",
            "prepared_sample",
            "llm_configuration",
            "qdrant",
        )
    ) and bool(checks["qdrant"].get("sample_collection_exists"))
    prompt_check = checks["prompt_optimization"]
    prompt_optimization_ready = bool(
        ready_for_live
        and prompt_check["gepa_installed"]
        and prompt_check["litellm_installed"]
        and prompt_check["reflection_model_configured"]
        and (
            not config.prompt_optimization.reflection_model.startswith("openai/")
            or checks["openai_embedding_credentials"]["ok"]
        )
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
    traces_path = run_dir / "traces.jsonl"
    publication_profiles_path = config.sample_dir / "publication_profiles.jsonl"
    rationale_paths: list[Path] = []
    if traces_path.is_file() and publication_profiles_path.is_file():
        traces = list(read_jsonl(traces_path))
        publications = {
            str(row["publication_id"]): row
            for row in read_jsonl(publication_profiles_path)
        }
        rationale_paths = write_rationale_reports(
            run_dir,
            queries=queries,
            predictions=predictions,
            traces=traces,
            publications=publications,
        )
    metrics = evaluate_predictions(queries, predictions)
    tool_counts = Counter()
    token_counts = Counter()
    latencies: list[float] = []
    for row in predictions:
        usage = row.get("tool_usage") or {}
        tool_counts["search_calls"] += int(usage.get("search_calls") or 0)
        for route, count in (usage.get("search_route_calls") or {}).items():
            tool_counts[f"{route}_search_calls"] += int(count or 0)
        tool_counts["candidate_detail_calls"] += int(usage.get("candidate_detail_calls") or 0)
        tool_counts["comparison_agent_calls"] += int(usage.get("comparison_agent_calls") or 0)
        tool_counts["comparison_model_attempts"] += int(
            usage.get("comparison_model_attempts") or 0
        )
        tool_counts["comparison_agent_failures"] += int(
            usage.get("comparison_agent_failures") or 0
        )
        tool_counts["comparison_retry_exhaustions"] += int(
            usage.get("comparison_retry_exhaustions") or 0
        )
        tool_counts["evidence_coverage_calls"] += int(
            usage.get("evidence_coverage_calls") or 0
        )
        tool_counts["full_text_calls"] += int(usage.get("full_text_calls") or 0)
        tool_counts["terminated_without_search"] += bool(usage.get("terminated_without_search"))
        error_text = str(row.get("error") or "")
        if "ManagerStepLimitError" in error_text:
            tool_counts["manager_step_limit_failures"] += 1
        elif (
            "GraphRecursionError" in error_text
            and int(usage.get("comparison_agent_calls") or 0) > 0
        ):
            # Compatibility for traces created before comparison retries were bounded.
            tool_counts["comparison_retry_exhaustions"] += 1
        elif "GraphRecursionError" in error_text:
            tool_counts["graph_recursion_failures"] += 1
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
        "rationale_reports": {
            "count": len(rationale_paths),
            "directory": "rationales",
        },
    }
    failure_summary_path = run_dir / "failure_summary.json"
    if failure_summary_path.is_file():
        report["failure_analysis"] = read_json(failure_summary_path)
    write_json(run_dir / "metrics.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Agentic publication-to-study matcher")
    subparsers = parser.add_subparsers(dest="command", required=True)
    def command(name: str, help_text: str) -> argparse.ArgumentParser:
        child = subparsers.add_parser(name, help=help_text)
        child.add_argument("--config", default="matcher.toml")
        return child

    command("verify", "Validate inputs, credentials, and Qdrant availability")
    command("prepare", "Normalize the configured dataset and build its deterministic sample")
    command("index", "Embed and index the prepared sample in Qdrant")
    comparison_parser = command("compare-runs", "Compare two saved matcher runs on identical cases")
    comparison_parser.add_argument("--baseline", required=True)
    comparison_parser.add_argument("--challenger", required=True)
    comparison_parser.add_argument("--comparison-id", required=True)
    comparison_parser.add_argument("--version-summary-file", type=Path, required=True)
    comparison_parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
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
        "--query-id-file",
        type=Path,
        help="Run query IDs from a JSON array or an object containing query_ids",
    )
    run_parser.add_argument(
        "--manager-prompt",
        type=Path,
        help="Use a manager system prompt from this UTF-8 text file",
    )
    run_parser.add_argument("--comparison-prompt", type=Path,
                            help="Use a frozen comparison task prompt; requires comparison_enabled=true")
    evaluate_parser = command("evaluate", "Evaluate a completed matcher run")
    evaluate_parser.add_argument("--run", default="latest")
    diagnose_parser = command(
        "diagnose", "Audit retrieval and classify matcher failures without model calls"
    )
    diagnose_parser.add_argument("--run", default="latest")
    diagnose_parser.add_argument("--audit-depth", type=int)
    diagnose_parser.add_argument(
        "--reuse-audits", action="store_true",
        help="Reclassify saved index and retrieval audits without Qdrant",
    )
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
        "optimize-prompt", "Optimize matcher prompts with direct GEPA"
    )
    optimize_parser.add_argument("--run-id")
    optimize_parser.add_argument("--budget", type=int)
    optimize_parser.add_argument("--comparison-prompt", type=Path, help="Freeze this comparison prompt while optimizing only the manager")
    optimize_parser.add_argument("--seed-prompt", type=Path, help="Start from a saved manager prompt, for example a previous GEPA winner")
    optimize_parser.add_argument("--analyze-failures", action=argparse.BooleanOptionalAction, default=None,
                                 help="Run a separate training-artifact analysis before each GEPA proposal")
    optimize_parser.add_argument("--reflection-minibatch-size", type=int)
    optimize_parser.add_argument("--components", nargs="+", choices=("manager", "comparison"),
                                 default=["manager"], help="Use manager comparison for GEPA round-robin optimization")
    optimize_parser.add_argument("--regression-replay-size", type=int,
                                 help="Training cases to replay per promising proposal, including fresh controls; overrides config")
    optimized_evaluation_parser = command(
        "optimize-evaluate", "Evaluate an optimized prompt on the held-out MVP test set"
    )
    optimized_evaluation_parser.add_argument(
        "--optimization-run", default="latest"
    )
    optimized_evaluation_parser.add_argument(
        "--prompt", choices=("seed", "best"), default="best"
    )
    optimized_evaluation_parser.add_argument("--run-id")
    comparison_prepare = command("comparison-prepare", "Prepare fixed comparison evidence packets offline")
    comparison_prepare.add_argument("--source-dataset", required=True, type=Path)
    comparison_prepare.add_argument("--output-dir", required=True, type=Path)
    comparison_prepare.add_argument("--diagnostics", type=Path)
    comparison_prepare.add_argument("--candidates", type=int, default=5)
    comparison_prepare.add_argument("--seed", default="comparison-packets-v1")
    comparison_withhold = command("comparison-prepare-withheld", "Replace comparison-failure studies and exclude their candidate evidence")
    comparison_withhold.add_argument("--source-dataset", required=True, type=Path)
    comparison_withhold.add_argument("--sweep-sample", required=True, type=Path)
    comparison_withhold.add_argument("--sweep-run", required=True, type=Path)
    comparison_withhold.add_argument("--output-dir", required=True, type=Path)
    comparison_optimize = command("comparison-optimize", "Optimize a standalone study comparison prompt with GEPA")
    comparison_optimize.add_argument("--dataset", required=True, type=Path)
    comparison_optimize.add_argument("--run-id", required=True)
    comparison_optimize.add_argument("--seed-prompt", type=Path, default=Path("prompts/study_matcher/comparison_seed.txt"))
    comparison_optimize.add_argument("--budget", type=int, default=10000)
    comparison_optimize.add_argument("--minibatch-size", type=int, default=32)
    comparison_optimize.add_argument("--iterations", type=int, default=50)
    comparison_optimize.add_argument("--replay-size", type=int, default=32)
    comparison_optimize.add_argument("--analyze-failures", action=argparse.BooleanOptionalAction, default=True)
    comparison_evaluate = command("comparison-evaluate", "Fresh paired seed/selected comparison on frozen validation packets")
    comparison_evaluate.add_argument("--dataset", required=True, type=Path)
    comparison_evaluate.add_argument("--optimization-run", required=True, type=Path)
    comparison_evaluate.add_argument("--run-id", required=True)
    comparison_evaluate.add_argument("--repeats", type=int, default=3)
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
            print(json.dumps(build_index(config), indent=2, sort_keys=True))
            return 0
        if args.command == "compare-runs":
            result = compare_runs(
                config,
                baseline_run=args.baseline,
                challenger_run=args.challenger,
                comparison_id=args.comparison_id,
                version_summary_file=args.version_summary_file,
                bootstrap_resamples=args.bootstrap_resamples,
            )
            print(json.dumps(result, indent=2, sort_keys=True))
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
            if args.comparison_prompt:
                if not config.agent.comparison_enabled:
                    raise ValueError("Enable comparison before supplying --comparison-prompt")
                run_arguments["comparison_prompt"] = args.comparison_prompt.read_text(encoding="utf-8")
            query_ids = set(args.query_id or [])
            if args.query_id_file:
                query_ids.update(_read_query_id_file(args.query_id_file))
            print(
                json.dumps(
                    run_sample(
                        config,
                        run_id=args.run_id,
                        resume=not args.no_resume,
                        query_ids=query_ids or None,
                        **run_arguments,
                    ),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "comparison-prepare-withheld":
            from .comparison_dataset import prepare_withheld_comparison_dataset
            print(json.dumps(prepare_withheld_comparison_dataset(args.source_dataset, args.sweep_sample,
                             args.sweep_run, args.output_dir), indent=2))
            return 0
        if args.command == "comparison-prepare":
            from .comparison_dataset import prepare_comparison_dataset
            print(json.dumps(prepare_comparison_dataset(args.source_dataset, args.output_dir,
                             seed=args.seed, candidates=args.candidates, diagnostic_path=args.diagnostics), indent=2))
            return 0
        if args.command == "comparison-optimize":
            from .comparison_optimization import optimize_comparison
            print(json.dumps(optimize_comparison(config, dataset=args.dataset, run_id=args.run_id,
                             seed_prompt=args.seed_prompt, budget=args.budget, minibatch=args.minibatch_size,
                             iterations=args.iterations, replay_size=args.replay_size, analyze=args.analyze_failures), indent=2))
            return 0
        if args.command == "comparison-evaluate":
            from .comparison_optimization import evaluate_comparison
            print(json.dumps(evaluate_comparison(config, dataset=args.dataset, optimization_run=args.optimization_run,
                             run_id=args.run_id, repeats=args.repeats), indent=2))
            return 0
        if args.command == "optimize-prepare":
            print(
                json.dumps(
                    prepare_prompt_optimization(config), indent=2, sort_keys=True
                )
            )
            return 0
        if args.command == "optimize-index":
            print(
                json.dumps(
                    index_prompt_optimization(config), indent=2, sort_keys=True
                )
            )
            return 0
        if args.command == "optimize-prompt":
            print(
                json.dumps(
                    run_prompt_optimization(
                        config,
                        run_id=args.run_id,
                        max_metric_calls=args.budget,
                        seed_prompt_path=args.seed_prompt,
                        comparison_prompt_path=args.comparison_prompt,
                        failure_analysis_enabled=args.analyze_failures,
                        reflection_minibatch_size=args.reflection_minibatch_size,
                        components=args.components,
                        regression_replay_size=args.regression_replay_size,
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
                prompt_variant=args.prompt,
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
                    reclassify_saved_audits(config, run_dir)
                    if args.reuse_audits
                    else diagnose_run(config, run_dir, audit_top_k=args.audit_depth),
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
